from __future__ import annotations

"""Production-fähiges Preprocessing.
Das Preprocessing ist so gestaltet, dass es:
- im Analyse-Lauf "fit" auf Trainingsdaten gemacht werden kann,
- in Production ausschließlich "transform" nutzt (keine Leaks),
- Artefakte serialisieren kann (z. B. Feature-Liste, Column Order, Dtypes)."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, TYPE_CHECKING
import numpy as np
import pandas as pd

from rubin.utils.data_utils import object_like_selectors

if TYPE_CHECKING:
    from rubin.utils.schema_utils import Schema, SchemaValidationResult


@dataclass
class FittedPreprocessor:
    feature_columns: List[str]
    categorical_columns: List[str]
    encoding_maps: Dict[str, Dict[str, int]]
    fillna_values: Dict[str, float]
    dtypes_after: Dict[str, str]
    # Anreicherungs-Plan der Datenvorbereitung (Geo-Anspielung, Datetime-
    # Ableitung) — damit das Scoring dieselben Schritte wiederholen kann
    # (rubin/enrichment_replay.py). None = nichts anzureichern; ältere,
    # ohne dieses Feld gepickelte Preprocessor lesen den Klassen-Default.
    enrichment_plan: Optional[Dict[str, Any]] = None

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        # Sicherstellen, dass alle erwarteten Spalten existieren
        for col in self.feature_columns:
            if col not in X.columns:
                X[col] = np.nan
        X = X[self.feature_columns]

        # Kategoriale Kodierung mit Behandlung unbekannter Ausprägungen
        for col in self.categorical_columns:
            if col in X.columns:
                mp = self.encoding_maps.get(col, {})
                # fillna("nan") vor map: object-dtype NaN wird von astype(str) nicht zu "nan".
                # Ohne fillna würde NaN als -1 kodiert statt als gelernte "nan"-Kategorie.
                # WICHTIG: astype("object") VOR astype(str) — exakt symmetrisch zu
                # fit_preprocessor. Auf category-Dtype kastet astype(str) sonst das
                # KATEGORIEN-Array über numpy (<U…): bytes-Kategorien (SAS-Importe
                # mit UTF-8-Umlauten, z. B. b'M\xc3\xbcnchener') crashen dort mit
                # UnicodeDecodeError/"Cannot cast object dtype to <U0". Der
                # object-Pfad dekodiert bytes elementweise via UTF-8 — identisch
                # zu fit, daher matchen die Encoding-Map-Keys exakt.
                mapped = X[col].astype("object").astype(str).fillna("nan").map(mp)
                X[col] = mapped.fillna(-1).astype("int32").astype("category")

        # Fehlende numerische Werte auffüllen
        for col, val in self.fillna_values.items():
            if col in X.columns:
                X[col] = X[col].fillna(val)

        # Datentypen setzen
        for col, dtype_name in self.dtypes_after.items():
            if col in X.columns:
                try:
                    X[col] = X[col].astype(dtype_name)
                except Exception:
                    # Bei fehlgeschlagenem Cast (z. B. neue Kategorien) ursprüngliche Werte beibehalten
                    pass

        return X


def fit_preprocessor(
    X: pd.DataFrame,
    categorical_columns: List[str],
    fill_na_method: str | None = "median",
) -> FittedPreprocessor:
    """Erzeugt ein fitted Preprocessing-Artefakt aus Trainingsdaten.
Speichert u. a.:
- die finale Feature-Reihenfolge
- Encoding-Mappings für kategoriale Spalten
- Imputation/Fill-Strategie für Missing Values
Dieses Artefakt ist zentral für reproduzierbares Scoring in Production."""
    X = X.copy()
    encoding_maps: Dict[str, Dict[str, int]] = {}
    for col in categorical_columns:
        X[col] = X[col].astype("object")
        uniques = pd.Series(X[col].astype(str).fillna("nan")).unique().tolist()
        mp = {u: i for i, u in enumerate(uniques)}
        encoding_maps[col] = mp
        # fillna("nan") vor map(): object-dtype NaN wird von astype(str) NICHT zu "nan"
        # konvertiert — .map(dict) gibt dann NaN zurück → .astype("int32") crasht.
        # fillna(-1) nach map(): fängt unbekannte Werte ab (identisch mit transform()).
        X[col] = X[col].astype(str).fillna("nan").map(mp).fillna(-1).astype("int32").astype("category")

    num_cols = X.select_dtypes(exclude=["category"] + object_like_selectors()).columns.tolist()
    if fill_na_method == "median":
        fill_vals = X[num_cols].median(numeric_only=True).to_dict()
    elif fill_na_method == "mean":
        fill_vals = X[num_cols].mean(numeric_only=True).to_dict()
    elif fill_na_method == "zero":
        fill_vals = {c: 0.0 for c in num_cols}
    elif fill_na_method == "mode":
        modes = X[num_cols].mode()
        fill_vals = {c: float(modes[c].iloc[0]) for c in num_cols if not modes[c].empty} if not modes.empty else {}
    elif fill_na_method == "max":
        fill_vals = X[num_cols].max(numeric_only=True).to_dict()
    else:
        fill_vals = {}

    # Robustheit: Für Spalten, die in den Daten KOMPLETT leer sind, liefern
    # max/mean selbst NaN (und mode gar keinen Wert) — fillna(NaN) wäre ein
    # No-op und die Spalte bliebe voll NaN. Folge im Downstream: GRF-Modelle
    # (CausalForest/CausalForestDML) werden wegen "fehlender Werte"
    # übersprungen, obwohl eine Fill-Strategie konfiguriert war (realer
    # Vorfall). Deshalb: deterministischer 0.0-Fallback + klare Warnung.
    import logging as _logging
    _all_nan_cols = []
    if fill_na_method:  # nur bei AKTIVER Strategie — None heißt bewusst "NaN behalten"
        for c in num_cols:
            v = fill_vals.get(c)
            if v is None or (isinstance(v, float) and v != v):
                fill_vals[c] = 0.0
                _all_nan_cols.append(c)
    if _all_nan_cols:
        _logging.getLogger("rubin.preprocessing").warning(
            "Fill-Strategie '%s': %d Spalte(n) sind in den Daten KOMPLETT leer "
            "(kein Wert zum Ableiten) — Fallback auf 0.0: %s. Prüfen, ob diese "
            "Spalten ins Modell gehören (ggf. exclude_features).",
            fill_na_method, len(_all_nan_cols), _all_nan_cols[:15],
        )
    for c, v in fill_vals.items():
        X[c] = X[c].fillna(v)

    dtypes_after = X.dtypes.apply(lambda d: d.name).to_dict()
    return FittedPreprocessor(
        feature_columns=X.columns.tolist(),
        categorical_columns=categorical_columns,
        encoding_maps=encoding_maps,
        fillna_values={k: float(v) for k, v in fill_vals.items() if v is not None},
        dtypes_after=dtypes_after,
    )


def restrict_fitted_preprocessor(
    fp: FittedPreprocessor, keep_columns: Sequence[str]
) -> FittedPreprocessor:
    """Schränkt einen ``FittedPreprocessor`` auf eine Feature-Teilmenge ein.

    Nach der Feature-Selektion nutzt das Modell nur noch eine Teilmenge der
    ursprünglichen DataPrep-Features. Dieser Helper erzeugt einen
    FittedPreprocessor, der genau diese Spalten erwartet, aber die gelernten
    Encoding-Maps, Fill-Werte und Dtypes der behaltenen Spalten beibehält.
    Damit kann das Bundle Rohdaten korrekt enkodieren (string→int via Maps,
    NA-Fill) UND in einem Schritt auf die Modell-Features reduzieren —
    ``transform`` ergänzt fehlende Spalten als NaN und subsetted auf
    ``feature_columns``.

    Spalten in ``keep_columns``, die dem Preprocessor unbekannt sind, werden
    übersprungen (der Aufrufer sollte diesen Fall vorab prüfen/warnen).
    """
    known = set(fp.feature_columns)
    keep = [c for c in keep_columns if c in known]
    keep_set = set(keep)
    return FittedPreprocessor(
        feature_columns=keep,
        categorical_columns=[c for c in fp.categorical_columns if c in keep_set],
        encoding_maps={c: m for c, m in fp.encoding_maps.items() if c in keep_set},
        fillna_values={c: v for c, v in fp.fillna_values.items() if c in keep_set},
        dtypes_after={c: d for c, d in fp.dtypes_after.items() if c in keep_set},
        # Plan unverändert mitnehmen: das Scoring wertet ihn gegen die
        # (hier reduzierten) feature_columns aus und spielt nur an, was bleibt.
        enrichment_plan=getattr(fp, "enrichment_plan", None),
    )


@dataclass
class SimpleCSVPreprocessor:
    """Ein sehr leichtgewichtiges Preprocessing für CSV-basierte Workflows.
Dieses Preprocessing deckt zwei typische Anforderungen ab:
1) Spalten-Alignment: fehlende Spalten werden ergänzt, zusätzliche Spalten werden ignoriert.
2) Typ-Konvertierung: Dtypes werden soweit möglich wiederhergestellt (z. B. int/float/category).
Ergänzend wird ein "Schema" mitgeliefert, das in Production geprüft werden kann."""

    feature_columns: List[str]
    dtypes: Dict[str, str]
    categorical_columns: List[str] = field(default_factory=list)

    def infer_schema(self) -> "Schema":
        from rubin.utils.schema_utils import Schema
        return Schema(columns=list(self.feature_columns), dtypes=dict(self.dtypes), categorical_columns=list(self.categorical_columns))

    def validate(self, X: pd.DataFrame, strict: bool = False) -> "SchemaValidationResult":
        """Prüft X gegen das erwartete Schema.
strict=False:
- zusätzliche Spalten sind erlaubt (werden später ohnehin verworfen)
strict=True:
- zusätzliche Spalten führen zu ok=False"""
        from rubin.utils.schema_utils import validate_schema
        return validate_schema(X, self.infer_schema(), strict=strict)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        # 1) Fehlende Spalten ergänzen
        for col in self.feature_columns:
            if col not in X.columns:
                X[col] = np.nan

        # 2) Reproduzierbare Spaltenreihenfolge
        X = X[self.feature_columns]

        # 3) Dtypes wiederherstellen (best-effort)
        for col, dt in self.dtypes.items():
            if col in X.columns:
                try:
                    X[col] = X[col].astype(dt)
                except Exception:
                    # In Production lieber robust bleiben und notfalls das Original behalten.
                    pass
        return X


def build_simple_preprocessor_from_dataframe(X: pd.DataFrame) -> SimpleCSVPreprocessor:
    """Erzeugt ein leichtgewichtiges Preprocessing-Artefakt aus einer Feature-Matrix.
Zusätzlich zu den Dtypes werden kategoriale Spalten explizit markiert. Dadurch
bleibt das abgeleitete Schema im Bundle vollständiger und in der Dokumentation
nachvollziehbar."""
    dtypes = X.dtypes.apply(lambda d: d.name).to_dict()
    categorical_columns = X.select_dtypes(include=["category"] + object_like_selectors()).columns.tolist()
    return SimpleCSVPreprocessor(
        feature_columns=X.columns.tolist(),
        dtypes=dtypes,
        categorical_columns=categorical_columns,
    )
