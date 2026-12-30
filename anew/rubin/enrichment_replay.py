"""Anreicherungs-Plan: Geo-Anspielung und Datetime-Ableitung im Scoring wiederholen.

Die Datenvorbereitung erzeugt aus Rohspalten (KGS8, PLZ, Zeitstempel) neue
Modell-Features. Das Bundle kennt nur das Ergebnis — ohne diesen Baustein
müsste der Scoring-Input die abgeleiteten Spalten bereits fertig enthalten,
sonst würden sie als NaN ergänzt und still imputiert.

Dieses Modul schließt die Lücke:

- ``build_enrichment_plan`` hält am Ende der Datenvorbereitung fest, WAS
  getan wurde (Referenzpfade, Schlüsselspalten, angespielte Spalten,
  eingefrorene Kardinalitäten, Zeitspalten mit ihren Ableitungen). Der Plan
  hängt am ``FittedPreprocessor`` und reist mit ihm ins Bundle.
- ``apply_enrichment_plan`` wiederholt den Plan auf dem Scoring-Input und
  ruft dafür EXAKT die Methoden der ``DataPrepPipeline`` auf (kein zweiter
  Code-Pfad, keine Train/Serve-Abweichung).

Grundsätze:

- **Abbruch statt NaN:** Erwartet das Modell angereicherte Features und
  fehlen im Input Schlüssel- bzw. Zeitspalte (oder liefert die Referenz die
  Spalten nicht mehr), bricht das Scoring mit klarer Meldung ab.
- **Nur was das Modell nutzt:** Hat die Feature-Selektion alle
  angereicherten Spalten verworfen, wird nichts geladen und nichts verlangt.
- **Vorhandenes gewinnt:** Bringt der Input die abgeleiteten Spalten schon
  fertig mit, werden sie nicht überschrieben (gleiche Regel wie im Training).
- **Batch vs. API:** Bei ``datetime_scoring_mode: batch`` existiert das
  Ereignis beim Scoren noch nicht — Monat/Quartal kommen aus dem Laufdatum
  des Jobs (überschreibbar). Bei ``api`` muss der Zeitstempel im Input stehen.
"""
from __future__ import annotations

import logging
import os
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

PLAN_VERSION = 1
LOCAL_TZ = "Europe/Berlin"

_GEO_FIELDS = (
    "kgs8_enrich", "kgs8_file", "kgs8_column", "kgs8_ref_column", "kgs8_prefix",
    "plz_enrich", "plz_file", "plz_column", "plz_ref_column", "plz_prefix",
    "geo_source_mode", "geo_tie_source", "geo_mapping_file",
    "delimiter", "sas_encoding",
)
# Im Scoring überschreibbar (Scoring-Config `enrichment:`) — Pfade können sich
# zwischen Analyse- und Produktionsumgebung unterscheiden. Die PLZ↔KGS8-
# Zuordnungstabelle gehört bewusst NICHT dazu: ihre Kardinalitäten sind im
# Plan eingefroren, das Scoring liest die Tabelle gar nicht.
OVERRIDABLE = ("kgs8_file", "plz_file")
# Vergleich der Trefferquote mit dem Training: erst ab dieser Zeilenzahl (einzelne
# API-Anfragen sagen nichts aus) und erst ab dieser Abweichung (Anteil, absolut).
_MATCH_CHECK_MIN_ROWS = 200
_MATCH_CHECK_TOLERANCE = 0.10


# ─────────────────────────────────────────────────────────────────────────
# Plan bauen (Datenvorbereitung)
# ─────────────────────────────────────────────────────────────────────────
def build_enrichment_plan(pipeline: Any, dp: Any) -> Optional[Dict[str, Any]]:
    """Erzeugt den Plan aus dem Zustand der DataPrepPipeline nach dem Train-Lauf.

    Gibt ``None`` zurück, wenn weder Geo-Anreicherung noch Produktions-
    Zeitfeatures aktiv waren (dann bleibt das Bundle unverändert)."""
    plan: Dict[str, Any] = {"version": PLAN_VERSION, "geo": None, "datetime": None}

    dt_prod = list(getattr(pipeline, "_dt_prod_cols", []) or [])
    geo_on = bool(getattr(dp, "kgs8_enrich", False)) or bool(getattr(dp, "plz_enrich", False))
    # _kgs8_added_cols trägt historisch ALLE Geo-Anreicherungsspalten (KGS8, PLZ, kombiniert).
    geo_added = [c for c in (getattr(pipeline, "_kgs8_added_cols", []) or []) if c not in set(dt_prod)]
    if geo_on and geo_added:
        geo = {f: getattr(dp, f, None) for f in _GEO_FIELDS}
        for f in ("kgs8_file", "plz_file", "geo_mapping_file"):
            # Absolut festhalten: Ein relativer Pfad gilt nur im Arbeitsverzeichnis der
            # Datenvorbereitung — der Scoring-Job läuft meist aus einem anderen Ordner.
            if geo.get(f) is not None and str(geo[f]).strip() != "":
                geo[f] = os.path.abspath(str(geo[f]))
        geo["added_columns"] = list(dict.fromkeys(geo_added))
        # Kardinalitäten der finer-Entscheidung einfrieren: exakt die Werte des
        # Trainings, unabhängig davon, ob die Zuordnungstabelle später anders
        # aussieht oder der Train-Fallback (beobachtete Paare) gegriffen hat.
        card = getattr(pipeline, "_geo_card", None)
        geo["cardinalities"] = (
            {"plz": dict(card[0]), "kgs8": dict(card[1]), "source": str(card[2])} if card else None
        )
        # Trefferquote des Trainings als Vergleichswert fürs Scoring-Monitoring.
        both = bool(geo.get("kgs8_enrich")) and bool(geo.get("plz_enrich"))
        mode = str(geo.get("geo_source_mode") or "finer")
        info_attr = ("_geo_info" if both and mode not in ("kgs8", "plz")
                     else "_kgs8_info" if (mode == "kgs8" if both else bool(geo.get("kgs8_enrich")))
                     else "_plz_info")
        rate = (getattr(pipeline, info_attr, None) or {}).get("match_rate")
        geo["train_match_rate"] = None if rate is None else float(rate)
        plan["geo"] = geo

    dt_plan = getattr(pipeline, "_dt_plan", None) or {}
    cols: Dict[str, Any] = {}
    made = set(dt_prod)
    for col, spec in (dt_plan.get("columns") or {}).items():
        # Nur was die Datenvorbereitung WIRKLICH erzeugt hat: Stand eine Zielspalte
        # (z. B. BESUCH_TS_MONTH) schon in den Trainingsdaten, wurde sie nicht
        # abgeleitet — sie ist dann ein gewöhnliches Feature aus dem Input und darf
        # im Scoring nicht ersatzweise aus dem Zeitstempel errechnet werden.
        prod = [d for d in (spec.get("prod") or []) if f"{str(col).upper()}_{d}" in made]
        if prod:
            cols[str(col)] = {"prod": prod, "parse": bool(spec.get("parse", False))}
    if cols and dt_prod:
        plan["datetime"] = {
            "scoring_mode": str(getattr(dp, "datetime_scoring_mode", "") or ""),
            "local_tz": LOCAL_TZ,
            "columns": cols,
            "production_features": dt_prod,
        }

    if plan["geo"] is None and plan["datetime"] is None:
        return None
    return plan


# ─────────────────────────────────────────────────────────────────────────
# Plan auswerten (Scoring)
# ─────────────────────────────────────────────────────────────────────────
def _needed_geo(plan: Dict[str, Any], feature_columns: Sequence[str]) -> List[str]:
    geo = (plan or {}).get("geo") or {}
    fs = set(feature_columns)
    return [c for c in geo.get("added_columns", []) if c in fs]


def _needed_dt(plan: Dict[str, Any], feature_columns: Sequence[str]) -> Dict[str, List[str]]:
    """Je Zeitspalte die Ableitungen, die das Modell tatsächlich als Feature nutzt."""
    dt = (plan or {}).get("datetime") or {}
    fs = set(feature_columns)
    out: Dict[str, List[str]] = {}
    for col, spec in (dt.get("columns") or {}).items():
        keep = [d for d in spec.get("prod", []) if f"{str(col).upper()}_{d}" in fs]
        if keep:
            out[col] = keep
    return out


def _geo_key_columns(geo: Dict[str, Any]) -> List[str]:
    """Schlüsselspalten, die der Geo-Join im Input braucht (abhängig vom Modus)."""
    k_on, p_on = bool(geo.get("kgs8_enrich")), bool(geo.get("plz_enrich"))
    mode = str(geo.get("geo_source_mode") or "finer")
    kgs8 = str(geo.get("kgs8_column") or "KGS8").upper()
    plz = str(geo.get("plz_column") or "PLZ").upper()
    if k_on and p_on:
        return [kgs8] if mode == "kgs8" else [plz] if mode == "plz" else [kgs8, plz]
    return [kgs8] if k_on else [plz] if p_on else []


def _geo_files_needed(geo: Dict[str, Any]) -> List[str]:
    """Referenzdateien, die das Scoring tatsächlich liest (bei erzwungener
    Quelle nur diese eine)."""
    k_on, p_on = bool(geo.get("kgs8_enrich")), bool(geo.get("plz_enrich"))
    mode = str(geo.get("geo_source_mode") or "finer")
    both = k_on and p_on
    return [f for f, on in (
        ("kgs8_file", k_on and not (both and mode == "plz")),
        ("plz_file", p_on and not (both and mode == "kgs8")),
    ) if on]


def required_input_columns(plan: Optional[Dict[str, Any]], feature_columns: Sequence[str]) -> List[str]:
    """Rohspalten, die der Scoring-Input zusätzlich zu den Bundle-Features
    liefern muss (für das Spalten-Pruning beim Einlesen): Geo-Schlüssel und —
    nur im API-Modus — die Zeitstempel-Spalten."""
    if not plan:
        return []
    cols: List[str] = []
    if _needed_geo(plan, feature_columns):
        cols += _geo_key_columns(plan["geo"])
    dt = plan.get("datetime") or {}
    if str(dt.get("scoring_mode") or "") != "batch":
        cols += [str(c) for c in _needed_dt(plan, feature_columns)]
    return list(dict.fromkeys(cols))


def produced_columns(plan: Optional[Dict[str, Any]], feature_columns: Sequence[str]) -> List[str]:
    """Bundle-Features, die erst die Anreicherung erzeugt (angespielte Geo-
    Spalten, abgeleitete Zeit-Features) — stehen typischerweise NICHT in der
    Quelltabelle und dürfen deshalb nicht hart angefordert werden (SAS keep=)."""
    if not plan:
        return []
    cols = list(_needed_geo(plan, feature_columns))
    cols += [f"{str(c).upper()}_{d}" for c, ds in _needed_dt(plan, feature_columns).items() for d in ds]
    return list(dict.fromkeys(cols))


def describe_plan(plan: Optional[Dict[str, Any]], feature_columns: Sequence[str]) -> Optional[Dict[str, Any]]:
    """Lesbare Kurzfassung des Plans (für metadata.json des Bundles): was das
    Scoring selbst erzeugt, welche Rohspalten es dafür braucht und welche
    Referenzdateien das Bundle erwartet. ``None``, wenn das Modell keine
    angereicherten Features nutzt."""
    made = produced_columns(plan, feature_columns)
    if not made:
        return None
    geo = (plan.get("geo") or {}) if _needed_geo(plan, feature_columns) else {}
    dt = (plan.get("datetime") or {}) if _needed_dt(plan, feature_columns) else {}
    return {
        "input_columns_required": required_input_columns(plan, feature_columns),
        "features_created": made,
        "kgs8_file": geo.get("kgs8_file") if "kgs8_file" in _geo_files_needed(geo) else None,
        "plz_file": geo.get("plz_file") if "plz_file" in _geo_files_needed(geo) else None,
        "geo_source_mode": (str(geo.get("geo_source_mode") or "finer")
                            if geo.get("kgs8_enrich") and geo.get("plz_enrich") else None),
        "datetime_scoring_mode": dt.get("scoring_mode") or None,
        # Anteil der Trainingszeilen mit Geo-Treffer — Vergleichswert für
        # preprocessing.enrichment.geo.rows_without_match im Scoring-Monitoring.
        "geo_match_rate_training": geo.get("train_match_rate"),
    }


def enriched_features_from_dataprep_config(dp_cfg: Optional[Dict[str, Any]]) -> List[str]:
    """Features, die laut ``dataprep_config.yml`` durch Geo-Anspielung oder
    Datetime-Ableitung entstanden sind. Dient der Warnung beim Bundle-Export,
    wenn der Preprocessor (noch) keinen Plan trägt — also aus einem Lauf der
    Datenvorbereitung vor diesem Baustein stammt."""
    d = (dp_cfg or {}).get("data_prep") or {}
    cols: List[str] = []
    for k in ("kgs8_info", "plz_info", "geo_info"):
        cols += list((d.get(k) or {}).get("added_columns") or [])
    cols += list((d.get("datetime_info") or {}).get("production_features") or [])
    return list(dict.fromkeys(str(c) for c in cols))


def _resolve_case(df: pd.DataFrame, name: str) -> Optional[str]:
    """Spalte unabhängig von Groß-/Kleinschreibung finden (Bundle-Konvention:
    Großschreibung; der Scoring-Input darf abweichen)."""
    if name in df.columns:
        return name
    up = str(name).upper()
    for c in df.columns:
        if str(c).upper() == up:
            return c
    return None


def resolve_run_date(run_date: Any = None) -> pd.Timestamp:
    """Laufdatum des Jobs als lokales Kalenderdatum (Europe/Berlin).
    ``run_date`` (ISO-String/Datum) überschreibt — für Nachläufe und Tests."""
    if run_date is None or str(run_date).strip() == "":
        return pd.Timestamp.now(tz=LOCAL_TZ).normalize().tz_localize(None)
    try:
        ts = pd.Timestamp(run_date)
    except (ValueError, TypeError) as e:
        raise ValueError(
            f"enrichment.run_date '{run_date}' ist kein lesbares Datum — erwartet wird ISO-Format, "
            "z. B. 2027-01-15 (leer/null → heutiges Datum)."
        ) from e
    if ts is pd.NaT:
        raise ValueError(f"enrichment.run_date '{run_date}' ist kein lesbares Datum (ISO, z. B. 2027-01-15).")
    if ts.tzinfo is not None:
        ts = ts.tz_convert(LOCAL_TZ).tz_localize(None)
    return ts.normalize()


def _replayer(logger: logging.Logger):
    """DataPrepPipeline-Instanz ohne Config/IO — nur als Träger der
    Anreicherungs-Methoden (identischer Code wie im Training)."""
    from rubin.pipelines.data_prep_pipeline import DataPrepPipeline

    obj = DataPrepPipeline.__new__(DataPrepPipeline)
    obj._logger = logger
    return obj


def _file_stamp(path: Any) -> Tuple[str, Optional[float], Optional[int]]:
    """Kennung einer Referenzdatei für den Cache (Pfad, Änderungszeit, Größe)."""
    try:
        st = os.stat(str(path))
        return str(path), st.st_mtime, st.st_size
    except OSError:
        return str(path), None, None


def _limit_reference_to_needed(rp: Any, geo: Dict[str, Any], need_geo: Sequence[str],
                               cache: Optional[Dict[Any, pd.DataFrame]] = None) -> None:
    """Beschränkt die geladenen Referenzdatensätze auf Schlüssel + die vom
    Modell genutzten Spalten.

    Die Join-Methoden spielen sonst ALLE Feature-Spalten der Referenz an —
    im Training gewollt (sie werden Features), im Scoring unnötig: nach der
    Feature-Selektion nutzt das Modell oft nur wenige der mehreren hundert
    Regionalmerkmale, und auf einem Gesamtbestand würde der volle Join den
    Speicher sprengen. Am Join selbst (Schlüssel-Normalisierung, Kollisions-
    regel, finer-Entscheidung) ändert sich nichts — nur die Breite."""
    need = set(need_geo)
    prefixes = {"", str(geo.get("kgs8_prefix") or "").upper(), str(geo.get("plz_prefix") or "").upper()}
    keys = {str(geo.get(f) or d).upper() for f, d in (
        ("kgs8_column", "KGS8"), ("kgs8_ref_column", ""), ("plz_column", "PLZ"), ("plz_ref_column", ""))} - {""}

    def _trim(ref: pd.DataFrame) -> pd.DataFrame:
        keep = [c for c in ref.columns if c in keys or any(f"{p}{c}" in need for p in prefixes)]
        return ref[keep]

    _load_k, _load_g = rp._load_kgs8_reference, rp._load_geo_reference

    def _cached(loader, path, **kw):
        # Wiederholte Aufrufe (ein Pipeline-Objekt scort viele kleine Anfragen,
        # z. B. Echtzeit-Ausspielung) sollen die Referenz nicht jedes Mal neu
        # von der Platte lesen. Der Cache gehört dem Aufrufer; eine geänderte
        # Datei (Änderungszeit/Größe) wird neu gelesen. Kopie, weil die
        # Join-Methoden ihre Referenz bearbeiten.
        if cache is None:
            return _trim(loader(path, **kw))
        key = (_file_stamp(path), tuple(sorted(need)), tuple(sorted(keys)))
        if key not in cache:
            stale = [k for k in cache if k[0][0] == key[0][0]]
            for k in stale:
                del cache[k]
            cache[key] = _trim(loader(path, **kw))
        return cache[key].copy()

    rp._load_kgs8_reference = lambda path: _cached(_load_k, path)
    rp._load_geo_reference = lambda path, **kw: _cached(_load_g, path, **kw)


def apply_enrichment_plan(
    df: pd.DataFrame,
    plan: Optional[Dict[str, Any]],
    feature_columns: Sequence[str],
    *,
    overrides: Optional[Dict[str, Any]] = None,
    run_date: Any = None,
    default_run_date: Any = None,
    logger: Optional[logging.Logger] = None,
    cache: Optional[Dict[Any, pd.DataFrame]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Wiederholt den Anreicherungs-Plan auf dem Scoring-Input.

    Rückgabe: (angereicherter Frame, Report fürs Monitoring). Ohne Plan bzw.
    wenn das Modell keine angereicherten Features nutzt, bleibt der Frame
    unverändert und der Report meldet ``applied: False``. ``cache`` (optional,
    ein dict des Aufrufers) hält die geladenen Referenzdaten zwischen Aufrufen.

    Laufdatum (nur Batch): ``run_date`` bzw. ``overrides["run_date"]`` ist eine
    ausdrückliche Vorgabe (Nachlauf). ``default_run_date`` ist der Startzeitpunkt
    des Jobs — er gilt, wenn nichts vorgegeben ist, damit ein Lauf über
    Mitternacht (oder mehrere Scores in einem Job) EIN Datum verwendet; ohne
    beides zählt der Moment des Aufrufs."""
    log = logger or logging.getLogger("rubin.production")
    report: Dict[str, Any] = {"applied": False, "geo": None, "datetime": None}
    if not plan:
        return df, report
    if int(plan.get("version", 0)) > PLAN_VERSION:
        raise ValueError(
            f"Der Anreicherungs-Plan des Bundles hat Version {plan.get('version')}, diese rubin-Version "
            f"versteht nur bis {PLAN_VERSION}. Bitte rubin aktualisieren (Bundle stammt aus neuerer Version)."
        )
    # Der Frame des Aufrufers wird nirgends beschrieben (mehrere Scores gegen
    # dieselbe Ladung; wiederholte Aufrufe): neue Spalten entstehen auf schmalen
    # Hilfs-Frames und werden am Ende zu einem neuen Frame zusammengesetzt.
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None and str(v).strip() != ""}
    unknown = sorted(set(overrides) - set(OVERRIDABLE) - {"run_date"})
    if unknown:
        raise ValueError(
            f"Unbekannte enrichment-Angabe(n) in der Scoring-Config: {unknown}. "
            f"Erlaubt: {sorted(OVERRIDABLE) + ['run_date']}."
        )

    # Beide Schritte laufen auf einem SCHMALEN Hilfs-Frame (nur Schlüssel- bzw.
    # Zeitspalten). Die Methoden der Datenvorbereitung kopieren ihren Frame
    # mehrfach (dort unkritisch); auf dem breiten Scoring-Frame eines
    # Gesamtbestands würde das den Speicherbedarf vervielfachen. Die erzeugten
    # Spalten werden anschließend angehängt — vorhandene nie überschrieben.
    new_parts: List[pd.DataFrame] = []

    # ── Geo ────────────────────────────────────────────────────────────
    need_geo = _needed_geo(plan, feature_columns)
    if need_geo:
        geo = dict(plan["geo"])
        to_join = [c for c in need_geo if c not in df.columns]          # Vorhandenes gewinnt
        if not to_join:
            log.info(
                "Geo-Anreicherung (Scoring): alle %d vom Modell genutzten Geo-Spalten stehen bereits "
                "im Input — nichts angespielt (vorhandene Spalten werden nie überschrieben).", len(need_geo),
            )
            report["geo"] = {"status": "bereits_im_input", "columns": len(need_geo)}
        else:
            used = {f: geo.get(f) for f in OVERRIDABLE}
            for f in OVERRIDABLE:
                if f in overrides:
                    used[f] = str(overrides[f])
            geo.update(used)
            keys = _geo_key_columns(geo)
            actual = {k: _resolve_case(df, k) for k in keys}
            missing_keys = [k for k, a_ in actual.items() if a_ is None]
            if missing_keys:
                raise ValueError(
                    f"Geo-Anreicherung (Scoring): Schlüsselspalte(n) {missing_keys} fehlen im Input, das Modell "
                    f"nutzt aber {len(need_geo)} angespielte Geo-Feature(s) (z. B. {need_geo[:5]}). "
                    "Ohne Schlüssel würden diese Features als NaN ergänzt und still imputiert — Abbruch. "
                    "Abhilfe: Schlüsselspalte(n) in den Scoring-Input aufnehmen (bei abweichender Schreibweise "
                    "input.uppercase_columns: true) oder die Geo-Spalten fertig angespielt mitliefern."
                )
            # Referenzdateien vorab prüfen — mit Hinweis auf die Scoring-Stellschraube
            # (die Meldung der Join-Methode spricht von der DataPrep-Config).
            from pathlib import Path as _Path
            files_needed = _geo_files_needed(geo)
            for f in files_needed:
                if not used.get(f) or not _Path(str(used[f])).is_file():
                    raise ValueError(
                        f"Geo-Anreicherung (Scoring): Referenzdatei "
                        f"'{os.path.abspath(str(used[f])) if used.get(f) else used.get(f)}' ({f}) existiert nicht oder ist "
                        f"nicht lesbar. Der Pfad stammt {'aus der Scoring-Config' if f in overrides else 'aus dem Bundle (Stand Training)'}. "
                        f"Liegt die Datei in dieser Umgebung woanders, in der Scoring-Config enrichment.{f} setzen "
                        f"(run_production.py / run_explain.py: --{f.replace('_', '-')})."
                    )
            # Was aus der Referenz gebraucht wird: die anzuspielenden Spalten; das
            # Herkunfts-Flag GEO_SOURCE erzeugt die finer-Logik selbst. Nutzt das
            # Modell NUR das Flag, braucht der Join trotzdem eine Trägerspalte.
            src_col = f"{str(geo.get('kgs8_prefix') or '').upper()}GEO_SOURCE"
            from_ref = [c for c in to_join if c != src_col]
            if not from_ref:
                # (wird nur im schmalen Hilfs-Frame gebraucht und nicht übernommen)
                from_ref = [c for c in geo.get("added_columns", []) if c != src_col][:1]
            rp = _replayer(log)
            dp = SimpleNamespace(**{f: geo.get(f) for f in _GEO_FIELDS}, log_to_mlflow=False)
            rp.dp = dp
            _limit_reference_to_needed(rp, geo, from_ref, cache=cache)
            card = geo.get("cardinalities")
            rp._geo_card = (card["plz"], card["kgs8"], card["source"]) if card else None
            narrow = pd.DataFrame({k: df[a_] for k, a_ in actual.items()}, index=df.index)
            out = rp._apply_geo_enrichment(narrow, dp, label="Scoring")
            if len(out) != len(df):  # pragma: no cover - von den Join-Methoden bereits abgesichert
                raise RuntimeError("Geo-Anreicherung (Scoring) hat die Zeilenzahl verändert.")
            # Der Left-Join erhält Zeilenzahl und -reihenfolge, vergibt aber teils einen
            # neuen RangeIndex — auf den Index des Aufrufers zurücksetzen.
            out.index = df.index
            got = [c for c in to_join if c in out.columns]
            still_missing = [c for c in to_join if c not in out.columns]
            if still_missing:
                raise ValueError(
                    f"Geo-Anreicherung (Scoring): {len(still_missing)} vom Modell genutzte Geo-Spalte(n) liefert "
                    f"die Referenz nicht (mehr): {still_missing[:10]}{' …' if len(still_missing) > 10 else ''}. "
                    "Der Referenzdatensatz passt nicht zum Trainingsstand (anderer Jahrgang/andere Spalten?). "
                    f"Verwendet: kgs8_file={used.get('kgs8_file')}, plz_file={used.get('plz_file')}. "
                    "Pfad in der Scoring-Config unter enrichment: korrigieren."
                )
            new_parts.append(out[got])
            # Anteil ohne Treffer: exakt aus dem Join (Schlüssel nicht in der Referenz) —
            # nicht aus leeren Werten geschätzt, denn Referenzen tragen auch für
            # getroffene Schlüssel Lücken.
            rate = getattr(rp, "_geo_last_match_rate", None)
            unmatched: Optional[float] = None if (rate is None or len(df) == 0) else max(0.0, 1.0 - float(rate))
            train_rate = geo.get("train_match_rate")
            train_unmatched = None if train_rate is None else max(0.0, 1.0 - float(train_rate))
            if (unmatched is not None and train_unmatched is not None and len(df) >= _MATCH_CHECK_MIN_ROWS
                    and unmatched > train_unmatched + _MATCH_CHECK_TOLERANCE):
                log.warning(
                    "Geo-Anreicherung (Scoring): %.1f%% der Zeilen ohne Treffer in der Referenz — im Training "
                    "waren es %.1f%%. Für diese Zeilen greift die gelernte Imputation. Prüfen: Schlüsselformat "
                    "im Input, richtige Schlüsselspalte, passender Stand der Referenzdatei.",
                    100.0 * unmatched, 100.0 * train_unmatched,
                )
            report["geo"] = {
                "status": "angespielt", "columns": len(got),
                "already_in_input": len(need_geo) - len(to_join),
                "kgs8_file": used.get("kgs8_file") if "kgs8_file" in files_needed else None,
                "plz_file": used.get("plz_file") if "plz_file" in files_needed else None,
                "overridden": sorted(f for f in OVERRIDABLE if f in overrides),
                "rows_without_match": None if unmatched is None else round(unmatched, 6),
                "rows_without_match_training": None if train_unmatched is None else round(train_unmatched, 6),
            }
        report["applied"] = True

    # ── Datetime ───────────────────────────────────────────────────────
    need_dt = _needed_dt(plan, feature_columns)
    if need_dt:
        dt = plan["datetime"]
        mode = str(dt.get("scoring_mode") or "")
        given = overrides.get("run_date", run_date)
        is_given = given is not None and str(given).strip() != ""
        job_date = resolve_run_date(default_run_date) if mode == "batch" else None
        rdate = (resolve_run_date(given) if is_given else job_date) if mode == "batch" else None
        rdate_fixed = rdate is not None and is_given
        if rdate_fixed and rdate != job_date:
            # Ein in der Scoring-Config vergessenes Datum würde Monat/Quartal dauerhaft einfrieren.
            log.warning(
                "Datetime-Features (Scoring, batch): Laufdatum fest vorgegeben (%s), heute ist %s — Monat/Quartal "
                "folgen dem vorgegebenen Datum. Für einen Nachlauf gewollt; steht der Wert dauerhaft in der "
                "Scoring-Config (enrichment.run_date), nach dem Nachlauf wieder entfernen.",
                rdate.date(), job_date.date(),
            )
        replay_cols: Dict[str, Any] = {}
        sources: Dict[str, Any] = {}
        done_cols: List[str] = []
        for col, derivs in need_dt.items():
            cu = str(col).upper()
            todo = [d for d in derivs if f"{cu}_{d}" not in df.columns]   # Vorhandenes gewinnt
            if not todo:
                done_cols.append(col)
                continue
            if mode == "batch":
                # Vorberechneter Score: das Ereignis existiert noch nicht — die träge
                # Kalenderposition (Monat/Quartal) kommt aus dem Laufdatum des Jobs.
                # Eine (historische) Zeitspalte im Input bleibt bewusst unbeachtet.
                sources[col] = pd.Series(rdate, index=df.index)
                parse = False
            else:
                actual_c = _resolve_case(df, col)
                if actual_c is None:
                    raise ValueError(
                        f"Datetime-Features (Scoring, Ausspielungsart '{mode or 'api'}'): Zeitspalte '{col}' fehlt "
                        f"im Input, das Modell nutzt aber {[f'{cu}_{d}' for d in todo]}. Ohne sie würden diese "
                        "Features als NaN ergänzt und still imputiert — Abbruch. Abhilfe: Zeitspalte in den "
                        "Scoring-Input aufnehmen oder die abgeleiteten Spalten fertig mitliefern."
                    )
                src = df[actual_c]
                if (pd.api.types.is_numeric_dtype(src) and not pd.api.types.is_datetime64_any_dtype(src)
                        and bool(src.notna().any())):
                    raise ValueError(
                        f"Datetime-Features (Scoring): Zeitspalte '{col}' kommt als Zahl an (dtype {src.dtype}), "
                        f"das Modell nutzt daraus {[f'{cu}_{d}' for d in todo]}. Zahlen lassen sich nicht eindeutig "
                        "als Datum lesen (Epoch-Sekunden, SAS-Zahl ohne Datumsformat, JJJJMMTT?) und würden als "
                        "Nanosekunden seit 1970 gedeutet — jede Zeile bekäme Januar 1970. Abbruch. Abhilfe: die "
                        "Spalte als Datum bzw. Datums-Text liefern (SAS: Datumsformat an der Spalte vergeben, "
                        "ISO-Text wie 2027-01-15T14:30:00+01:00) oder die abgeleiteten Spalten fertig mitliefern."
                    )
                sources[col] = src
                parse = bool(dt["columns"][col].get("parse", False))
            replay_cols[col] = {"role": "production", "prod": list(todo), "ana": [], "parse": parse}
        made: List[str] = []
        if replay_cols:
            rp = _replayer(log)
            rp._dt_plan = {"columns": replay_cols, "skipped": []}
            dp = SimpleNamespace(datetime_scoring_mode=mode, log_to_mlflow=False)
            narrow = pd.DataFrame(sources, index=df.index)
            out = rp._engineer_datetime_features(narrow, dp, label="Scoring")
            made = [f"{str(c).upper()}_{d}" for c, s_ in replay_cols.items() for d in s_["prod"]]
            lost = [m for m in made if m not in out.columns]
            if lost:  # pragma: no cover - defensiv
                raise RuntimeError(f"Datetime-Features (Scoring): Ableitung(en) nicht erzeugt: {lost}")
            new_parts.append(out[made])
            if mode != "batch":
                na = {m: round(float(out[m].isna().mean()), 6) for m in made if float(out[m].isna().mean()) > 0}
                if na:
                    log.warning(
                        "Datetime-Features (Scoring): leere/nicht lesbare Zeitstempel → NaN in %s "
                        "(gelernte Imputation greift).", na,
                    )
        log.info(
            "Datetime-Features (Scoring, %s): %d Ableitung(en) erzeugt%s%s.",
            mode or "api", len(made),
            f" aus Laufdatum {rdate.date()}" if rdate is not None and made else "",
            f"; {len(done_cols)} Zeitspalte(n) bereits fertig im Input" if done_cols else "",
        )
        report["datetime"] = {
            "scoring_mode": mode or None,
            "features_created": made,
            "already_in_input": done_cols,
            "run_date": None if rdate is None else str(rdate.date()),
            "run_date_fixed": bool(rdate_fixed),
        }
        report["applied"] = True

    if new_parts:
        # Anhängen, ohne den breiten Frame zu kopieren: flache Kopie (teilt die
        # Daten, eigener Spaltensatz — der Frame des Aufrufers bleibt unberührt)
        # plus spaltenweises Einhängen. pd.concat/join würden die Blöcke
        # zusammenführen und damit alles kopieren. Die Fragmentierungs-Warnung
        # von pandas ist hier gewollt und folgenlos (der Preprocessor baut den
        # Modell-Frame anschließend ohnehin neu auf).
        import warnings
        df = df.copy(deep=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
            for part in new_parts:
                for c in part.columns:
                    df[c] = part[c]
    return df, report
