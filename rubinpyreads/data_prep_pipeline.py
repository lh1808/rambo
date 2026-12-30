from __future__ import annotations

"""DataPrepPipeline.
Dieses Modul implementiert die Datenaufbereitung als eigenständige, objektorientierte
Pipeline. Alle Parameter werden über die zentrale Projekt-Konfiguration (`config.yml`)
gesteuert (Sektion `data_prep`).
Ziel der DataPrepPipeline ist es, aus Rohdaten reproduzierbar die drei Kernobjekte
für kausale Verfahren zu erzeugen:
- **X**: Feature-Matrix
- **T**: Treatment (diskret: 0/1 bei Binary Treatment; 0, 1, …, K-1 bei Multi-Treatment)
- **Y**: Outcome (0/1)
Zusätzlich wird ein Preprocessing-Artefakt erzeugt, das in der Analyse- und später
in der Produktionspipeline wiederverwendet werden kann."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import json
import logging
import pickle
import warnings

import numpy as np
import pandas as pd
from rubin.preprocessing import FittedPreprocessor, fit_preprocessor
from rubin.settings import AnalysisConfig, DataPrepConfig, load_config
from rubin.utils.data_utils import reduce_mem_usage, is_object_like_dtype


@dataclass
class DataPrepOutputs:
    """Outputs der Datenaufbereitung."""

    X: pd.DataFrame
    T: np.ndarray
    Y: np.ndarray
    S: Optional[np.ndarray]
    preprocessor: FittedPreprocessor


class DataPrepPipeline:
    """Objektorientierte Datenaufbereitung."""

    _logger = logging.getLogger("rubin.dataprep")

    def __init__(self, cfg: AnalysisConfig, dataprep_cfg: DataPrepConfig) -> None:
        self.cfg = cfg
        self.dp = dataprep_cfg
        # Sanity-Checks früh (bei der Konstruktion), damit Fehler nicht erst
        # nach teuren I/O-Schritten auffallen. Hinweis: Diese Checks standen
        # historisch unerreichbar hinter dem return in _target_cols (toter Code).
        if not self.dp.data_path:
            raise ValueError("data_prep.data_path ist leer. Bitte mindestens eine Eingabedatei konfigurieren.")
        if not self.dp.target or not self.dp.treatment:
            raise ValueError("data_prep.target und data_prep.treatment müssen gesetzt sein.")

    def _target_cols(self) -> list:
        """Normalisiert dp.target zu einer Liste von Spaltennamen (uppercase)."""
        t = self.dp.target
        if isinstance(t, str):
            return [t.upper()]
        return [str(c).upper() for c in t]

    @classmethod
    def from_config_path(cls, config_path: str) -> "DataPrepPipeline":
        """Erstellt die Pipeline aus der zentralen Projekt-Konfiguration."""

        cfg = load_config(config_path)
        if cfg.data_prep is None:
            raise ValueError(
                "In der Konfiguration fehlt die Sektion 'data_prep'. "
                "Für DataPrep-Läufe muss diese Sektion vorhanden sein."
            )
        return cls(cfg, cfg.data_prep)

    @staticmethod
    def _expand_replacement_mapping(mapping: Optional[Dict[str, Any]]) -> Optional[Dict[Any, Any]]:
        """Erweitert Replacement-Keys um Typ-Varianten (str/int/float).

        Hintergrund: Die UI bzw. YAML-Config liefert Mapping-Keys IMMER als
        Strings (settings.py typisiert ``Dict[str, Any]``; Pydantic lehnt
        Int-Keys sogar ab). Die Treatment-/Target-Spalten aus SAS7bdat/CSV
        sind aber häufig numerisch (float64/int64). ``Series.replace()``
        matcht Dict-Keys typgenau — ``{"2": 1}`` greift auf einer
        float64-Spalte mit ``2.0`` daher NICHT (stiller No-op, siehe Bug
        „T bleibt [0 1 2] trotz Mapping").

        Deshalb wird hier für jeden numerisch interpretierbaren Key
        zusätzlich eine float- und int-Variante erzeugt:
        ``{"2": 1}`` → ``{"2": 1, 2.0: 1, 2: 1}``.
        Nicht-numerische Keys (z. B. ``"J"``/``"N"``) bleiben unverändert.
        """
        if not mapping:
            return None
        expanded: Dict[Any, Any] = {}
        for k, v in mapping.items():
            expanded[k] = v
            ks = str(k).strip()
            expanded.setdefault(ks, v)
            try:
                kf = float(ks)
            except (TypeError, ValueError):
                continue  # nicht-numerischer Key (z. B. "J") — keine Varianten nötig
            expanded.setdefault(kf, v)          # float-Variante (SAS liefert float64)
            if kf.is_integer():
                expanded.setdefault(int(kf), v)  # int-Variante (CSV/Parquet: int64)
        return expanded

    def _verify_replacement_applied(self, series: pd.Series, mapping: Dict[str, Any],
                                    col_name: str, file_path: str) -> None:
        """Prüft nach ``replace()``, ob die konfigurierten Rohwerte wirklich ersetzt wurden.

        Fail-fast-Schutz: Ein stilles Nicht-Greifen des Mappings (z. B. durch
        Typ-Mismatch) führte bisher erst spät in der Analyse zu Folgefehlern
        (EconML „binary treatment only", gescheiterte Optuna-Trials). Hier wird
        stattdessen direkt beim Einlesen ein klarer Fehler geworfen.

        Identitäts-Mappings (z. B. ``"1" → 1``) werden übersprungen — dort ist
        das Verbleiben des Werts korrekt und kein Fehlerindiz. Ebenso werden
        Keys übersprungen, die zugleich ZIELWERT eines anderen Mapping-Eintrags
        sind (z. B. Swap-Mapping ``"0" → 1, "1" → 0``): Der verbleibende Wert
        kann dort das korrekte Ergebnis des anderen Eintrags sein — ein Rest
        ist prinzipiell nicht vom Mapping-Ergebnis unterscheidbar, und ein
        False-Positive-Abbruch eines korrekten Laufs wiegt schwerer als eine
        entgangene Erkennung in diesem Sonderfall.
        """
        # Zielwerte des Mappings normalisieren (numerisch + als String) —
        # Keys, die selbst Zielwert sind, sind nicht verifizierbar (s. o.).
        target_strs = set()
        target_floats = set()
        for v in mapping.values():
            target_strs.add(str(v).strip())
            try:
                target_floats.add(float(v))
            except (TypeError, ValueError):
                pass

        remaining = pd.unique(series.dropna())
        leftovers: List[str] = []
        for k, v in mapping.items():
            ks = str(k).strip()
            try:
                kf: Optional[float] = float(ks)
            except (TypeError, ValueError):
                kf = None
            # Identitäts-Mapping? (Key == Value, numerisch oder als String)
            try:
                if kf is not None and float(v) == kf:
                    continue
            except (TypeError, ValueError):
                pass
            if ks == str(v).strip():
                continue
            # Key ist Zielwert eines anderen Eintrags? → nicht verifizierbar, überspringen.
            if ks in target_strs or (kf is not None and kf in target_floats):
                continue
            # Kommt der Rohwert (numerisch oder als String) noch in der Spalte vor?
            for u in remaining:
                _match = str(u).strip() == ks
                if not _match and kf is not None:
                    try:
                        _match = float(u) == kf
                    except (TypeError, ValueError):
                        _match = False
                if _match:
                    leftovers.append(str(k))
                    break
        if leftovers:
            raise ValueError(
                f"Replacement-Mapping für Spalte '{col_name}' hat nicht gegriffen: "
                f"Die Rohwerte {leftovers} sind nach dem Mapping weiterhin in "
                f"'{file_path}' vorhanden (Unique-Werte: {sorted(map(str, remaining))[:10]}). "
                f"Typischer Grund: Typ-Mismatch zwischen Mapping-Keys (Strings aus "
                f"YAML/UI) und Spalten-Dtype ({series.dtype}). Bitte Mapping und "
                f"Spalteninhalt prüfen."
            )

    def _read_files(self, file_paths: Optional[List[str]] = None, merge_only: bool = False) -> pd.DataFrame:
        dp = self.dp
        paths = file_paths if file_paths is not None else dp.data_path
        df_list: List[pd.DataFrame] = []

        # Replacement-Mappings EINMALIG typ-robust erweitern (str → zusätzlich
        # int/float-Varianten), damit sie auch auf numerischen Spalten greifen.
        _treat_repl = self._expand_replacement_mapping(dp.treatment_replacement)
        _target_repl = self._expand_replacement_mapping(dp.target_replacement)

        for file_path in paths:
            p = str(file_path)
            p_lower = p.lower()
            if p_lower.endswith(".csv"):
                obj = pd.read_csv(
                    file_path,
                    delimiter=dp.delimiter,
                    low_memory=False,
                    chunksize=dp.chunksize,
                )
            elif p_lower.endswith((".parquet", ".pq")):
                # Parquet liefert immer direkt ein DataFrame; eine Chunk-Verarbeitung ist hier
                # bewusst nicht vorgesehen.
                try:
                    obj = pd.read_parquet(file_path)
                except ImportError as e:
                    raise ImportError(
                        "Für Parquet-Dateien wird 'pyarrow' oder 'fastparquet' benötigt. "
                        "Bitte die Abhängigkeiten aus requirements.txt installieren."
                    ) from e
            elif p_lower.endswith(".sas7bdat"):
                obj = pd.read_sas(file_path, chunksize=dp.chunksize, encoding=dp.sas_encoding)
            else:
                raise ValueError(f"Nicht unterstützter Dateityp in data_prep.data_path: {file_path}")

            # pandas liefert bei gesetztem chunksize einen Iterator, sonst direkt ein DataFrame.
            if isinstance(obj, pd.DataFrame):
                iterator = iter([obj])
            else:
                iterator = iter(obj)

            chunk_list: List[pd.DataFrame] = []
            try:
                first = next(iterator)
            except StopIteration as e:
                raise ValueError(f"Die Eingabedatei '{file_path}' enthält keine Daten.") from e

            # Spaltennamen vereinheitlichen, damit Feature-Dictionary, CSV und SAS identisch behandelt werden.
            first.columns = [str(c).upper() for c in first.columns]
            target_cols = self._target_cols()
            treat_col = str(dp.treatment).upper()

            required_columns = target_cols + [treat_col]
            missing_required = [c for c in required_columns if c not in first.columns]
            if missing_required:
                raise ValueError(
                    f"Pflichtspalten fehlen in '{file_path}': {missing_required}. "
                    f"Verfügbare Spalten (erste Datei/erster Chunk): {list(first.columns)[:20]}"
                )

            # Replacement-Mappings (z. B. 'J'/'N' -> 0/1 oder '2' -> 1).
            # WICHTIG: _treat_repl/_target_repl sind die typ-robust erweiterten
            # Varianten (siehe _expand_replacement_mapping) — die rohen Config-
            # Mappings mit reinen String-Keys greifen auf numerischen Spalten nicht.
            if _treat_repl:
                first[treat_col] = first[treat_col].replace(_treat_repl)
            if _target_repl:
                for _tc in target_cols:
                    first[_tc] = first[_tc].replace(_target_repl)

            dtypes = first.dtypes.to_dict()
            chunk_list.append(first)

            for chunk in iterator:
                chunk.columns = [str(c).upper() for c in chunk.columns]
                if _treat_repl:
                    chunk[treat_col] = chunk[treat_col].replace(_treat_repl)
                if _target_repl:
                    for _tc in target_cols:
                        chunk[_tc] = chunk[_tc].replace(_target_repl)
                for col, dt in dtypes.items():
                    if col in chunk.columns:
                        try:
                            chunk[col] = chunk[col].astype(dt)
                        except Exception:
                            # Typ-Downcasts sind best-effort; im Zweifel bleibt der Chunk wie er ist.
                            pass
                chunk_list.append(chunk)

            _df_file = pd.concat(chunk_list, ignore_index=True)

            # Fail-fast-Validierung: Haben die Mappings tatsächlich gegriffen?
            # (Schützt vor stillen No-ops durch Typ-Mismatch, die sonst erst in
            # der Analyse als EconML-/Optuna-Fehler auffallen würden.)
            if dp.treatment_replacement:
                self._verify_replacement_applied(_df_file[treat_col], dp.treatment_replacement, treat_col, p)
                self._logger.info(
                    "Treatment-Replacement angewendet ('%s', Datei '%s'): Unique-Werte nach Mapping: %s",
                    treat_col, p, sorted(pd.unique(_df_file[treat_col].dropna()).tolist())[:10],
                )
            if dp.target_replacement:
                for _tc in target_cols:
                    self._verify_replacement_applied(_df_file[_tc], dp.target_replacement, _tc, p)

            df_list.append(_df_file)

        if len(df_list) == 1:
            return df_list[0]

        # Datei-Herkunft markieren (für Treatment-Balance-Prüfung)
        for i, df_part in enumerate(df_list):
            df_part["__file_source__"] = i

        # Eval-Daten werden immer zusammengeführt (kein treatment_only).
        opt = "merge" if merge_only else dp.multiple_files_option
        if opt == "merge":
            return pd.concat(df_list, ignore_index=True)

        if opt == "treatment_only":
            treat_col = str(dp.treatment).upper()
            treatments = [df[df[treat_col] == 1] for df in df_list]
            ctrl_like = treatments[dp.control_file_index].copy()
            ctrl_like[treat_col] = 0
            del treatments[dp.control_file_index]
            return pd.concat([ctrl_like] + treatments, ignore_index=True)

        raise ValueError(f"Unbekannte data_prep.multiple_files_option={opt}")

    def _check_and_balance_treatments(self, df: pd.DataFrame, treat_col: str, dp, _progress) -> pd.DataFrame:
        """Prüft Treatment-Verteilung pro Datei und gleicht per Downsampling auf eine
        gemeinsame Ziel-Rate aus.

        Wenn die Treatment-Rate zwischen Dateien um mehr als 5 Prozentpunkte abweicht,
        wird gewarnt. Bei balance_treatments=True werden mehrere Ziel-Raten-Kandidaten
        simuliert und diejenige gewählt, die die EFFEKTIVE STICHPROBE maximiert — nicht
        die, die am wenigsten Zeilen verliert.

        Auswahlkriterium: effektive N statt Zeilenverlust
        ─────────────────────────────────────────────────
        effektive N(p) = N_keep(p) · p · (1−p),  mit p = Ziel-Treatment-Rate.

        Begründung (Heterogenitätsanalyse): Die Varianz jedes Effekt-/Uplift-Schätzers
        skaliert mit 1/(N · p · (1−p)); der kleinere Arm limitiert die Präzision. Reines
        „wenigste Zeilen verlieren" maximiert die Gesamtzahl N, ignoriert aber die Balance
        p·(1−p) und kann einen Arm stark schrumpfen lassen (schlechter Overlap, instabile
        CATE/Qini). Effektive N gewichtet den behaltenen Umfang mit der Balance und trifft
        damit den für die Heterogenitätsschätzung tatsächlich nutzbaren Stichprobenumfang.

        Beispiel (gleich große Dateien, Raten 61/62/67/50%):
        - Ziel=50%: 20% Verlust → effektive N ≈ 800 (0.200·N)  ← gewählt (von {min,max})
        - Ziel=67%: 10,5% Verlust → effektive N ≈ 792 (0.198·N)
        Trotz höheren Verlusts gewinnt 50%, weil die bessere Balance überwiegt.
        Mit Gitter (balance_target_grid_step) gewinnt sogar 60%: effektive N ≈ 859 (0.215·N)
        bei ~10,5% Verlust — der eigentliche Sweet-Spot zwischen Balance und Umfang.

        Kandidaten & Schranken (alle optional):
        - Standard-Kandidaten: {min(Raten), max(Raten)} (nur eine Seite wird gedownsamplet).
        - balance_target_grid_step > 0: zusätzliches Gitter Richtung 0.5 (beide Seiten).
        - balance_min_arm_abs / _frac: harte Mindestschranke je Arm (disqualifiziert Kandidaten).
        - balance_max_loss_frac: Deckel auf den Zeilenverlust-Anteil.
        Erfüllt kein Kandidat die Schranken, wird das beste effektive N gewählt und gewarnt.

        Warum überhaupt balancieren?
        ────────────────────────────
        DML/DR handhaben Treatment-Imbalance theoretisch via Propensity-Residualisierung
        (Chernozhukov et al. 2018). Aber bei Multi-File-Daten mit unterschiedlichen Raten
        können CV-Folds systematisch andere Treatment-Verteilungen haben, was Uplift-Metriken
        (Qini, AUUC, Policy Value) verzerrt. Alternativ lösen treatment-/datei-stratifizierte
        CV-Folds dasselbe Problem ohne Datenverlust (separates Thema).
        """
        file_ids = sorted(df["__file_source__"].unique())
        if len(file_ids) <= 1:
            # Einzelne Datei → keine Balance nötig. __file_source__ NICHT entfernen,
            # der Aufrufer braucht sie ggf. für eval_file_index.
            return df

        # Treatment-Rate pro Datei berechnen.
        # Multi-Treatment: "Rate" = Anteil T>0 (alle Arme gepoolt) — (t==1).mean()
        # würde T>=2-Zeilen fälschlich wie Control zählen. Zusätzlich wird die
        # Arm-Verteilung pro Datei geloggt. Das aktive Balancing (unten) bleibt
        # binär definiert und wird bei Multi-Treatment bereits von der
        # Config-Validierung abgelehnt (settings.py).
        _is_multi = bool(self.cfg is not None and getattr(getattr(self.cfg, "treatment", None), "type", "binary") == "multi")
        stats = []
        for fid in file_ids:
            mask = df["__file_source__"] == fid
            n = int(mask.sum())
            t_vals = df.loc[mask, treat_col]
            if _is_multi:
                treat_rate = float((t_vals > 0).mean()) if n > 0 else 0.0
                _arm_counts = t_vals.value_counts().sort_index().to_dict()
                self._logger.info(
                    "Datei %d: %d Zeilen, Treatment-Rate (T>0): %.1f%%, Arm-Verteilung: %s",
                    fid, n, treat_rate * 100, _arm_counts,
                )
            else:
                treat_rate = float((t_vals == 1).mean()) if n > 0 else 0.0
                self._logger.info(
                    "Datei %d: %d Zeilen, Treatment-Rate: %.1f%%",
                    fid, n, treat_rate * 100,
                )
            stats.append({"file": fid, "n": n, "treat_rate": treat_rate})

        if _is_multi and dp.balance_treatments:
            # Doppelter Boden zur Config-Validierung (direkte API-Nutzung).
            raise ValueError(
                "balance_treatments ist bei treatment.type='multi' nicht unterstützt "
                "(binär definierte Ziel-Raten-Suche). Bitte deaktivieren."
            )

        rates = [s["treat_rate"] for s in stats]
        max_diff = max(rates) - min(rates)

        if max_diff > 0.05:  # > 5 Prozentpunkte Unterschied
            self._logger.warning(
                "Treatment-Imbalance erkannt! Treatment-Raten pro Datei: %s "
                "(Differenz: %.1f Prozentpunkte). Dies kann zu verzerrten "
                "Uplift-Metriken führen.",
                [f"{s['treat_rate']*100:.1f}%" for s in stats],
                max_diff * 100,
            )
            rate_strs = [f"{s['treat_rate']*100:.1f}%" for s in stats]
            if _is_multi:
                balance_msg = ("Bei Multi-Treatment nicht automatisch ausgleichbar "
                               "(balance_treatments ist binär definiert) — Arm-Verteilungen der Dateien prüfen.")
            else:
                balance_msg = "Downsampling wird angewendet." if dp.balance_treatments else "Aktiviere balance_treatments für Ausgleich."
            print(
                f"[rubin] WARNUNG: Treatment-Imbalance erkannt! "
                f"Raten pro Datei: {rate_strs} "
                f"(Diff: {max_diff*100:.1f}pp). {balance_msg}",
                flush=True,
            )

            if dp.balance_treatments:
                n_before = len(df)
                _seed = self.cfg.constants.random_seed

                # ── Auswahl-Schranken (optional, Default aus) ──
                _min_arm_abs = int(getattr(dp, "balance_min_arm_abs", 0) or 0)
                _min_arm_frac = float(getattr(dp, "balance_min_arm_frac", 0.0) or 0.0)
                # None explizit behandeln statt `or 1.0`: ein legitimes 0.0 (strengster
                # Verlust-Deckel) ist falsy und würde sonst stillschweigend zu 1.0 (Deckel aus).
                _v_max_loss = getattr(dp, "balance_max_loss_frac", 1.0)
                _max_loss_frac = float(_v_max_loss if _v_max_loss is not None else 1.0)
                _grid_step = float(getattr(dp, "balance_target_grid_step", 0.0) or 0.0)

                n_t_orig = int((df[treat_col] == 1).sum())
                n_c_orig = int((df[treat_col] == 0).sum())
                _arm_floor = max(_min_arm_abs, int(_min_arm_frac * min(n_t_orig, n_c_orig)))

                def _simulate(target_r: float):
                    """Behaltene (Treatment, Control, Gesamt) bei gegebener Ziel-Rate.

                    Nutzt exakt dieselben per-Datei-Formeln wie der Downsampling-Loop unten,
                    damit Simulation und Ausführung konsistent sind.
                    """
                    kept_t = kept_c = 0
                    for s in stats:
                        part = df[df["__file_source__"] == s["file"]]
                        n_t = int((part[treat_col] == 1).sum())
                        n_c = int((part[treat_col] == 0).sum())
                        if abs(s["treat_rate"] - target_r) < 0.01:
                            kept_t += n_t
                            kept_c += n_c
                        elif s["treat_rate"] > target_r and n_c > 0:
                            target_n_t = max(int(target_r / (1 - target_r) * n_c), 1)
                            kept_t += min(n_t, target_n_t)
                            kept_c += n_c
                        elif s["treat_rate"] < target_r and n_t > 0:
                            target_n_c = max(int((1 - target_r) / target_r * n_t), 1)
                            kept_t += n_t
                            kept_c += min(n_c, target_n_c)
                        else:
                            kept_t += n_t
                            kept_c += n_c
                    return kept_t, kept_c, kept_t + kept_c

                # ── Kandidaten-Zielraten: {min, max} (+ optionales Gitter Richtung 0.5) ──
                _cands = {min(rates), max(rates)}
                if _grid_step > 0:
                    _lo, _hi = min(rates), max(rates)
                    _g = _lo
                    while _g <= _hi + 1e-9:
                        _cands.add(round(_g, 4))
                        _g += _grid_step
                    if _lo <= 0.5 <= _hi:
                        _cands.add(0.5)
                _candidates = [p for p in sorted(_cands) if 0.0 < p < 1.0]
                # Degenerierte Zielraten (0 oder 1, z. B. reine Control-/Treatment-Dateien)
                # ausschließen: effektive N wäre 0 und das Downsampling dividierte durch 0.
                if not _candidates:
                    _candidates = [0.5]

                # ── Bewerten: effektive Stichprobe N_keep · p·(1−p) statt nur Zeilenverlust ──
                # Die Varianz eines Effekt-/Uplift-Schätzers skaliert mit 1/(N·p·(1−p));
                # der kleinere Arm limitiert die Präzision. „Effektive N" ist der für die
                # Heterogenitätsschätzung tatsächlich nutzbare Stichprobenumfang. p_actual
                # = kept_t/N_keep (tatsächlich erreichte Balance) → eff_n = kept_t·kept_c/N_keep.
                _evals = []
                for _p in _candidates:
                    _kt, _kc, _nk = _simulate(_p)
                    _e = {
                        "p": _p, "kept_t": _kt, "kept_c": _kc, "n_keep": _nk,
                        "eff_n": (_kt * _kc / _nk) if _nk > 0 else 0.0, "min_arm": min(_kt, _kc),
                        "loss_frac": 1.0 - _nk / max(n_before, 1),
                    }
                    _e["feasible"] = (_e["min_arm"] >= _arm_floor) and (_e["loss_frac"] <= _max_loss_frac)
                    _evals.append(_e)

                _feasible = [e for e in _evals if e["feasible"]]
                if _feasible:
                    _best = max(_feasible, key=lambda e: e["eff_n"])
                else:
                    _best = max(_evals, key=lambda e: e["eff_n"])
                    self._logger.warning(
                        "Treatment-Balance: kein Kandidat erfüllt Arm-Floor (%d) bzw. "
                        "Verlust-Deckel (%.0f%%). Wähle bestes effektive N (Ziel=%.1f%%, "
                        "kleinster Arm=%d). DML/DR tragen Rate-Imbalance ohnehin via "
                        "Propensity-Residualisierung — ggf. balance_treatments deaktivieren.",
                        _arm_floor, _max_loss_frac * 100, _best["p"] * 100, _best["min_arm"],
                    )

                target_rate = _best["p"]
                _lost_t = n_t_orig - _best["kept_t"]
                _lost_c = n_c_orig - _best["kept_c"]
                if _lost_t > 0 and _lost_c > 0:
                    _direction = "gemischtes Downsampling"
                elif _lost_c >= _lost_t:
                    _direction = "Control-Downsampling"
                else:
                    _direction = "Treatment-Downsampling"

                # Kandidaten-Vergleich transparent loggen (effektive N entscheidet).
                self._logger.info(
                    "Balance-Auswahl nach effektiver N (N_keep·p·(1−p)). Kandidaten: %s. "
                    "Gewählt: Ziel=%.1f%% | effektive N=%.0f | kleinster Arm=%d | Verlust=%.1f%% (%s).",
                    "; ".join(
                        f"{e['p']*100:.1f}%→effN={e['eff_n']:.0f},Arm={e['min_arm']},"
                        f"Verlust={e['loss_frac']*100:.1f}%{'' if e['feasible'] else '(✗)'}"
                        for e in _evals
                    ),
                    target_rate * 100, _best["eff_n"], _best["min_arm"],
                    _best["loss_frac"] * 100, _direction,
                )

                balanced_parts = []
                for s in stats:
                    part = df[df["__file_source__"] == s["file"]].copy()
                    if abs(s["treat_rate"] - target_rate) < 0.01:
                        balanced_parts.append(part)
                        continue

                    t_mask = part[treat_col] == 1
                    c_mask = part[treat_col] == 0
                    n_treat = int(t_mask.sum())
                    n_control = int(c_mask.sum())

                    if s["treat_rate"] > target_rate and n_control > 0:
                        # Treatment downsamplen
                        target_n_treat = int(target_rate / (1 - target_rate) * n_control)
                        target_n_treat = max(target_n_treat, 1)
                        if target_n_treat < n_treat:
                            treat_sample = part[t_mask].sample(n=target_n_treat, random_state=_seed)
                            part = pd.concat([part[c_mask], treat_sample], ignore_index=True)
                    elif s["treat_rate"] < target_rate and n_treat > 0:
                        # Control downsamplen
                        target_n_control = int((1 - target_rate) / target_rate * n_treat)
                        target_n_control = max(target_n_control, 1)
                        if target_n_control < n_control:
                            control_sample = part[c_mask].sample(n=target_n_control, random_state=_seed)
                            part = pd.concat([part[t_mask], control_sample], ignore_index=True)

                    balanced_parts.append(part)

                df = pd.concat(balanced_parts, ignore_index=True)
                n_after = len(df)
                self._logger.info(
                    "Treatment-Balance Downsampling: %d → %d Zeilen (%.0f%% entfernt). "
                    "Ziel-Treatment-Rate: %.1f%% (%s).",
                    n_before, n_after, (1 - n_after / max(n_before, 1)) * 100,
                    target_rate * 100, _direction,
                )
                if hasattr(dp, 'log_to_mlflow') and dp.log_to_mlflow:
                    try:
                        import mlflow
                        mlflow.log_param("treatment_balance_applied", True)
                        mlflow.log_metric("treatment_balance_rows_before", n_before)
                        mlflow.log_metric("treatment_balance_rows_after", n_after)
                        mlflow.log_param("treatment_balance_target_rate", round(target_rate, 4))
                        mlflow.log_metric("treatment_balance_effective_n", round(_best["eff_n"], 1))
                        mlflow.log_metric("treatment_balance_min_arm", _best["min_arm"])
                    except Exception:
                        pass
        else:
            self._logger.info(
                "Treatment-Balance OK: Raten pro Datei %s (Diff: %.1f pp).",
                [f"{s['treat_rate']*100:.1f}%" for s in stats],
                max_diff * 100,
            )

        # Hinweis: __file_source__ wird NICHT hier entfernt — der Aufrufer
        # braucht sie ggf. noch für eval_file_index (Train Many, Evaluate Some).
        return df

    # ── KGS8-Anreicherung ──────────────────────────────────────────────
    @staticmethod
    def _normalize_kgs8_key(s: pd.Series) -> pd.Series:
        """KGS8-Schlüssel robust normalisieren.

        String, Whitespace entfernt, Float-Artefakte ('1001000.0' aus
        CSV-/Excel-Reads) bereinigt, rein numerische Schlüssel auf 8 Stellen
        mit führenden Nullen aufgefüllt — führende Nullen sind die klassische
        Verlustquelle bei Gemeindeschlüsseln. Leere Werte/NaN → <NA>."""
        out = s.astype("string").str.strip()
        out = out.str.replace(r"\.0+$", "", regex=True)
        _is_num = out.str.fullmatch(r"\d{1,8}").fillna(False)
        out = out.mask(_is_num, out.str.zfill(8))
        out = out.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
        return out

    def _load_kgs8_reference(self, path) -> pd.DataFrame:
        """Lädt den festen KGS8-Referenzdatensatz (Format per Endung)."""
        p = Path(str(path))
        if not p.is_file():
            raise ValueError(
                f"data_prep.kgs8_file '{path}' existiert nicht oder ist keine Datei. "
                "Die KGS8-Anreicherung ist aktiviert (kgs8_enrich: true) — bitte den Pfad "
                "zum festen Referenzdatensatz setzen oder den Haken entfernen."
            )
        suf = p.suffix.lower()
        if suf in (".parquet", ".pq"):
            ref = pd.read_parquet(p)
        elif suf == ".csv":
            ref = pd.read_csv(p, delimiter=self.dp.delimiter or ",")
        elif suf in (".xlsx", ".xls"):
            ref = pd.read_excel(p)
        elif suf == ".sas7bdat":
            ref = pd.read_sas(p, encoding=self.dp.sas_encoding or "utf-8")
        else:
            raise ValueError(
                f"data_prep.kgs8_file: nicht unterstütztes Format '{suf}' "
                "(unterstützt: .parquet, .csv, .xlsx, .xls, .sas7bdat)."
            )
        ref.columns = [str(c).upper() for c in ref.columns]
        return ref

    def _enrich_with_kgs8(self, df: pd.DataFrame, dp, *, label: str) -> pd.DataFrame:
        """Spielt Features aus dem festen KGS8-Referenzdatensatz an jedes Sample an.

        Left-Join über die normalisierte KGS8-Nummer: Zeilenzahl und -ordnung
        bleiben unverändert; Nichttreffer erhalten NaN (laufen durch die normale
        fill_na-Behandlung). Bestehende Spalten werden NIE überschrieben
        (Kollisionen werden mit Warnung übersprungen; bei Bedarf kgs8_prefix
        setzen). Die angespielten Spalten merkt sich die Pipeline und nimmt sie
        in der Feature-Extraktion zwingend als Features auf."""
        if not dp.kgs8_file or not str(dp.kgs8_file).strip():
            raise ValueError(
                "data_prep.kgs8_enrich ist aktiviert, aber data_prep.kgs8_file ist nicht gesetzt. "
                "Bitte den Pfad zum festen KGS8-Referenzdatensatz angeben "
                "(UI: Feld 'Pfad zum KGS8-Datensatz' in der Datenaufbereitung)."
            )
        key = str(dp.kgs8_column or "KGS8").upper()
        if key not in df.columns:
            raise ValueError(
                f"KGS8-Anreicherung ({label}): Schlüsselspalte '{key}' nicht in den eingelesenen Daten. "
                f"Verfügbare Spalten (Auszug): {list(df.columns)[:20]}. "
                "data_prep.kgs8_column entsprechend setzen."
            )
        ref = self._load_kgs8_reference(dp.kgs8_file)
        ref_key = str(dp.kgs8_ref_column or dp.kgs8_column or "KGS8").upper()
        if ref_key not in ref.columns:
            raise ValueError(
                f"KGS8-Anreicherung: Schlüsselspalte '{ref_key}' nicht im Referenzdatensatz "
                f"'{dp.kgs8_file}'. Verfügbare Spalten (Auszug): {list(ref.columns)[:20]}. "
                "Abweichenden Namen dort via data_prep.kgs8_ref_column setzen."
            )

        _join = "__KGS8_JOIN__"
        ref = ref.copy()
        ref[_join] = self._normalize_kgs8_key(ref[ref_key])
        n_ref_raw = len(ref)
        ref = ref[ref[_join].notna()]
        n_dup = int(ref[_join].duplicated().sum())
        if n_dup > 0:
            self._logger.warning(
                "KGS8-Referenzdatensatz: %d doppelte KGS8-Schlüssel — es gewinnt deterministisch "
                "die jeweils erste Zeile. Der Referenzdatensatz sollte eine Zeile je KGS8 enthalten.",
                n_dup,
            )
            ref = ref.drop_duplicates(subset=[_join], keep="first")

        feat_cols = [c for c in ref.columns if c not in (_join, ref_key)]
        prefix = str(dp.kgs8_prefix or "")
        if prefix:
            _rename = {c: f"{str(prefix).upper()}{c}" for c in feat_cols}
            ref = ref.rename(columns=_rename)
            feat_cols = [_rename[c] for c in feat_cols]
        _collide = [c for c in feat_cols if c in df.columns]
        if _collide:
            self._logger.warning(
                "KGS8-Anreicherung (%s): %d Spalte(n) existieren bereits in den Eingangsdaten und "
                "werden NICHT überschrieben (übersprungen): %s. Bei Bedarf data_prep.kgs8_prefix setzen.",
                label, len(_collide), sorted(_collide)[:10],
            )
            feat_cols = [c for c in feat_cols if c not in df.columns]
        if not feat_cols:
            self._logger.warning(
                "KGS8-Anreicherung (%s): keine anspielbaren Feature-Spalten übrig "
                "(Referenz enthält nur den Schlüssel bzw. nur Kollisionen) — Daten unverändert.",
                label,
            )
            return df

        left_key = self._normalize_kgs8_key(df[key])
        n_before = len(df)
        merged = df.copy()
        merged[_join] = left_key
        merged = merged.merge(ref[[_join] + feat_cols], on=_join, how="left")
        merged = merged.drop(columns=[_join])
        if len(merged) != n_before:
            raise RuntimeError(
                "KGS8-Join hat die Zeilenzahl verändert — das darf nach der "
                "Schlüssel-Deduplizierung des Referenzdatensatzes nicht passieren."
            )

        _ref_keys = set(ref[_join].dropna().tolist())
        matched = int(left_key.isin(_ref_keys).sum())
        rate = (matched / n_before) if n_before else 0.0
        self._geo_last_match_rate = float(rate)   # exakter Wert des letzten Joins (Scoring-Monitoring)
        _log = self._logger.warning if rate < 0.9 else self._logger.info
        _log(
            "KGS8-Anreicherung (%s): %d Spalte(n) angespielt (Referenz: %d Zeilen, %d eindeutige "
            "Schlüssel). Treffer: %d/%d Zeilen (%.1f%%)%s",
            label, len(feat_cols), n_ref_raw, len(ref), matched, n_before, 100.0 * rate,
            "." if rate >= 0.9 else " — NIEDRIGE Trefferquote: Schlüsselformat prüfen "
            "(führende Nullen? richtige Spalte? kgs8_ref_column nötig?).",
        )

        if label == "Train":
            self._kgs8_added_cols = list(feat_cols)
            self._kgs8_info = {
                "file": str(dp.kgs8_file),
                "column": key,
                "ref_rows": int(len(ref)),
                "features_added": int(len(feat_cols)),
                "match_rate": round(float(rate), 4),
                "added_columns": list(feat_cols)[:200],
            }
        if dp.log_to_mlflow:
            try:
                import mlflow
                if label == "Train":
                    mlflow.log_param("kgs8_file", str(dp.kgs8_file))
                    mlflow.log_param("kgs8_column", key)
                    mlflow.log_metric("kgs8_features_added", len(feat_cols))
                    mlflow.log_metric("kgs8_match_rate", rate)
                else:
                    mlflow.log_metric("kgs8_match_rate_eval", rate)
            except Exception:
                pass
        return merged

    # ── PLZ-Anreicherung & kombinierte Geo-Logik ───────────────────────
    @staticmethod
    def _normalize_plz_key(s: pd.Series) -> pd.Series:
        """PLZ-Schlüssel robust normalisieren (analog _normalize_kgs8_key,
        aber 5 Stellen): String, Whitespace entfernt, Float-Artefakte
        ('1067.0') bereinigt, rein numerische Werte auf 5 Stellen mit
        führenden Nullen aufgefüllt (Dresden '01067' verliert beim CSV-/
        Excel-Import sonst die Null). Leere Werte/NaN → <NA>."""
        out = s.astype("string").str.strip()
        out = out.str.replace(r"\.0+$", "", regex=True)
        _is_num = out.str.fullmatch(r"\d{1,5}").fillna(False)
        out = out.mask(_is_num, out.str.zfill(5))
        out = out.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
        return out

    def _load_geo_reference(self, path, *, which: str, field: str) -> pd.DataFrame:
        """Lädt einen Geo-Referenzdatensatz (Format per Endung) — generische
        Variante von _load_kgs8_reference für PLZ-/Kombi-Modus."""
        p = Path(str(path))
        if not p.is_file():
            raise ValueError(
                f"data_prep.{field} '{path}' existiert nicht oder ist keine Datei. "
                f"Die {which}-Anreicherung ist aktiviert — bitte den Pfad zum festen "
                "Referenzdatensatz setzen oder den Haken entfernen."
            )
        suf = p.suffix.lower()
        if suf in (".parquet", ".pq"):
            ref = pd.read_parquet(p)
        elif suf == ".csv":
            ref = pd.read_csv(p, delimiter=self.dp.delimiter or ",")
        elif suf in (".xlsx", ".xls"):
            ref = pd.read_excel(p)
        elif suf == ".sas7bdat":
            ref = pd.read_sas(p, encoding=self.dp.sas_encoding or "utf-8")
        else:
            raise ValueError(
                f"data_prep.{field}: nicht unterstütztes Format '{suf}' "
                "(unterstützt: .parquet, .csv, .xlsx, .xls, .sas7bdat)."
            )
        ref.columns = [str(c).upper() for c in ref.columns]
        return ref

    def _enrich_with_plz(self, df: pd.DataFrame, dp, *, label: str) -> pd.DataFrame:
        """Spielt Features aus dem festen PLZ-Referenzdatensatz an jedes Sample
        an — Spiegelbild von _enrich_with_kgs8 auf PLZ-Ebene (5-stellig)."""
        if not dp.plz_file or not str(dp.plz_file).strip():
            raise ValueError(
                "data_prep.plz_enrich ist aktiviert, aber data_prep.plz_file ist nicht gesetzt. "
                "Bitte den Pfad zum festen PLZ-Referenzdatensatz angeben "
                "(UI: Feld 'Pfad zum PLZ-Datensatz' in der Datenaufbereitung)."
            )
        key = str(dp.plz_column or "PLZ").upper()
        if key not in df.columns:
            raise ValueError(
                f"PLZ-Anreicherung ({label}): Schlüsselspalte '{key}' nicht in den eingelesenen Daten. "
                f"Verfügbare Spalten (Auszug): {list(df.columns)[:20]}. "
                "data_prep.plz_column entsprechend setzen."
            )
        ref = self._load_geo_reference(dp.plz_file, which="PLZ", field="plz_file")
        ref_key = str(dp.plz_ref_column or dp.plz_column or "PLZ").upper()
        if ref_key not in ref.columns:
            raise ValueError(
                f"PLZ-Anreicherung: Schlüsselspalte '{ref_key}' nicht im Referenzdatensatz "
                f"'{dp.plz_file}'. Verfügbare Spalten (Auszug): {list(ref.columns)[:20]}. "
                "Abweichenden Namen dort via data_prep.plz_ref_column setzen."
            )

        _join = "__PLZ_JOIN__"
        ref = ref.copy()
        ref[_join] = self._normalize_plz_key(ref[ref_key])
        n_ref_raw = len(ref)
        ref = ref[ref[_join].notna()]
        n_dup = int(ref[_join].duplicated().sum())
        if n_dup > 0:
            self._logger.warning(
                "PLZ-Referenzdatensatz: %d doppelte PLZ-Schlüssel — es gewinnt deterministisch "
                "die jeweils erste Zeile. Der Referenzdatensatz sollte eine Zeile je PLZ enthalten.",
                n_dup,
            )
            ref = ref.drop_duplicates(subset=[_join], keep="first")

        feat_cols = [c for c in ref.columns if c not in (_join, ref_key)]
        prefix = str(dp.plz_prefix or "")
        if prefix:
            _rename = {c: f"{str(prefix).upper()}{c}" for c in feat_cols}
            ref = ref.rename(columns=_rename)
            feat_cols = [_rename[c] for c in feat_cols]
        _collide = [c for c in feat_cols if c in df.columns]
        if _collide:
            self._logger.warning(
                "PLZ-Anreicherung (%s): %d Spalte(n) existieren bereits in den Eingangsdaten und "
                "werden NICHT überschrieben (übersprungen): %s. Bei Bedarf data_prep.plz_prefix setzen.",
                label, len(_collide), sorted(_collide)[:10],
            )
            feat_cols = [c for c in feat_cols if c not in df.columns]
        if not feat_cols:
            self._logger.warning(
                "PLZ-Anreicherung (%s): keine anspielbaren Feature-Spalten übrig — Daten unverändert.",
                label,
            )
            return df

        left_key = self._normalize_plz_key(df[key])
        n_before = len(df)
        merged = df.copy()
        merged[_join] = left_key
        merged = merged.merge(ref[[_join] + feat_cols], on=_join, how="left")
        merged = merged.drop(columns=[_join])
        if len(merged) != n_before:
            raise RuntimeError(
                "PLZ-Join hat die Zeilenzahl verändert — das darf nach der "
                "Schlüssel-Deduplizierung des Referenzdatensatzes nicht passieren."
            )

        _ref_keys = set(ref[_join].dropna().tolist())
        matched = int(left_key.isin(_ref_keys).sum())
        rate = (matched / n_before) if n_before else 0.0
        self._geo_last_match_rate = float(rate)
        _log = self._logger.warning if rate < 0.9 else self._logger.info
        _log(
            "PLZ-Anreicherung (%s): %d Spalte(n) angespielt (Referenz: %d Zeilen, %d eindeutige "
            "Schlüssel). Treffer: %d/%d Zeilen (%.1f%%)%s",
            label, len(feat_cols), n_ref_raw, len(ref), matched, n_before, 100.0 * rate,
            "." if rate >= 0.9 else " — NIEDRIGE Trefferquote: Schlüsselformat prüfen "
            "(führende Nullen? richtige Spalte? plz_ref_column nötig?).",
        )

        if label == "Train":
            # _kgs8_added_cols trägt historisch bedingt ALLE Anreicherungs-
            # Spalten (Force-Include in der Feature-Extraktion).
            self._kgs8_added_cols = list(getattr(self, "_kgs8_added_cols", []) or []) + list(feat_cols)
            self._plz_info = {
                "file": str(dp.plz_file),
                "column": key,
                "ref_rows": int(len(ref)),
                "features_added": int(len(feat_cols)),
                "match_rate": round(float(rate), 4),
                "added_columns": list(feat_cols)[:200],
            }
        if dp.log_to_mlflow:
            try:
                import mlflow
                if label == "Train":
                    mlflow.log_param("plz_file", str(dp.plz_file))
                    mlflow.log_metric("plz_features_added", len(feat_cols))
                    mlflow.log_metric("plz_match_rate", rate)
                else:
                    mlflow.log_metric("plz_match_rate_eval", rate)
            except Exception:
                pass
        return merged

    def _geo_default_mapping_path(self) -> Path:
        """Pfad der mitgelieferten PLZ↔KGS8-Zuordnungstabelle im Paket."""
        return Path(__file__).resolve().parents[1] / "data" / "geo" / "plz_kgs8_zuordnung.parquet"

    def _geo_load_cardinalities(self, dp, left_plz: pd.Series, left_kgs8: pd.Series, *, label: str):
        """Kardinalitäten für die finer-Entscheidung: je PLZ die Zahl der
        überspannten Gemeinden, je KGS8 die Zahl der eigenen PLZ.

        Quelle (in dieser Reihenfolge): explizite geo_mapping_file → mit-
        gelieferte Tabelle → Fallback auf die in den TRAININGSDATEN
        beobachteten (PLZ, KGS8)-Paare (laute Warnung; für Eval eingefroren).
        Rückgabe: (dict_plz→n_kgs8, dict_kgs8→n_plz, quelle_als_text)."""
        if label != "Train" and getattr(self, "_geo_card", None) is not None:
            return self._geo_card
        mpath = dp.geo_mapping_file or self._geo_default_mapping_path()
        src_txt = None
        d_plz = d_kgs = None
        try:
            p = Path(str(mpath))
            if p.is_file():
                m = pd.read_parquet(p) if p.suffix.lower() in (".parquet", ".pq") else pd.read_csv(p, dtype=str)
                m.columns = [str(c).upper() for c in m.columns]
                need = {"PLZ", "KGS8", "N_KGS8_JE_PLZ", "N_PLZ_JE_KGS8"}
                if not need.issubset(set(m.columns)):
                    raise ValueError(
                        f"Zuordnungstabelle '{p}' hat nicht die erwarteten Spalten {sorted(need)} "
                        f"(gefunden: {list(m.columns)[:10]})."
                    )
                m["PLZ"] = self._normalize_plz_key(m["PLZ"])
                m["KGS8"] = self._normalize_kgs8_key(m["KGS8"])
                d_plz = m.groupby("PLZ")["N_KGS8_JE_PLZ"].max().astype(int).to_dict()
                d_kgs = m.groupby("KGS8")["N_PLZ_JE_KGS8"].max().astype(int).to_dict()
                src_txt = f"Zuordnungstabelle {p.name} ({len(m)} Paare)"
            elif dp.geo_mapping_file:
                raise ValueError(
                    f"data_prep.geo_mapping_file '{mpath}' existiert nicht. Pfad korrigieren "
                    "oder Feld leeren (dann gilt die mitgelieferte Tabelle bzw. der Train-Fallback)."
                )
        except ValueError:
            raise
        except Exception:
            self._logger.warning(
                "Geo-Zuordnungstabelle '%s' konnte nicht gelesen werden — Fallback auf "
                "beobachtete Trainings-Paare.", mpath, exc_info=True,
            )
        if d_plz is None:
            pairs = pd.DataFrame({"PLZ": left_plz, "KGS8": left_kgs8}).dropna().drop_duplicates()
            d_plz = pairs.groupby("PLZ")["KGS8"].nunique().to_dict()
            d_kgs = pairs.groupby("KGS8")["PLZ"].nunique().to_dict()
            src_txt = f"beobachtete Trainings-Paare ({len(pairs)})"
            self._logger.warning(
                "Geo-Anreicherung: keine Zuordnungstabelle verfügbar — die PLZ↔KGS8-Kardinalitäten "
                "kommen aus den %d beobachteten Trainings-Paaren. Bei kleinen Stichproben unterschätzt "
                "das die wahren Werte; mitgelieferte Tabelle: scripts/build_plz_kgs8_mapping.py.",
                len(pairs),
            )
        self._geo_card = (d_plz, d_kgs, src_txt)
        return self._geo_card

    def _enrich_with_geo_finer(self, df: pd.DataFrame, dp, *, label: str) -> pd.DataFrame:
        """Kombinierte Geo-Anreicherung: pro Sample die lokal FEINERE Quelle.

        Stadt-Fall (Gemeinde hat mehr PLZ, als die PLZ Gemeinden überspannt)
        → PLZ-Referenz; Land-Fall → KGS8-Referenz; Gleichstand → geo_tie_source.
        Beide Referenzen müssen dieselben Feature-Spalten tragen (Schnittmenge,
        Warnung bei Differenzen). Hat die gewählte Quelle für ein Sample keinen
        Treffer, greift die jeweils andere; ohne beide bleibt NaN. Zusätzlich
        entsteht GEO_SOURCE (plz|kgs8|none) als kategoriales Feature."""
        for field, val in (("kgs8_file", dp.kgs8_file), ("plz_file", dp.plz_file)):
            if not val or not str(val).strip():
                raise ValueError(
                    f"Kombinierte Geo-Anreicherung ist aktiviert (kgs8_enrich + plz_enrich), "
                    f"aber data_prep.{field} ist nicht gesetzt."
                )
        kkey = str(dp.kgs8_column or "KGS8").upper()
        pkey = str(dp.plz_column or "PLZ").upper()
        for k, what in ((kkey, "kgs8_column"), (pkey, "plz_column")):
            if k not in df.columns:
                raise ValueError(
                    f"Geo-Anreicherung ({label}): Schlüsselspalte '{k}' nicht in den eingelesenen "
                    f"Daten (data_prep.{what}). Verfügbare Spalten (Auszug): {list(df.columns)[:20]}."
                )

        refK = self._load_geo_reference(dp.kgs8_file, which="KGS8", field="kgs8_file")
        refP = self._load_geo_reference(dp.plz_file, which="PLZ", field="plz_file")
        krefkey = str(dp.kgs8_ref_column or dp.kgs8_column or "KGS8").upper()
        prefkey = str(dp.plz_ref_column or dp.plz_column or "PLZ").upper()
        for rk, ref, f in ((krefkey, refK, dp.kgs8_file), (prefkey, refP, dp.plz_file)):
            if rk not in ref.columns:
                raise ValueError(
                    f"Geo-Anreicherung: Schlüsselspalte '{rk}' nicht im Referenzdatensatz '{f}'. "
                    f"Verfügbare Spalten (Auszug): {list(ref.columns)[:20]}."
                )

        _jk, _jp = "__GEOK__", "__GEOP__"
        refK = refK.copy(); refK[_jk] = self._normalize_kgs8_key(refK[krefkey])
        refP = refP.copy(); refP[_jp] = self._normalize_plz_key(refP[prefkey])
        refK = refK[refK[_jk].notna()].drop_duplicates(subset=[_jk], keep="first")
        refP = refP[refP[_jp].notna()].drop_duplicates(subset=[_jp], keep="first")

        featsK = set(refK.columns) - {_jk, krefkey}
        featsP = set(refP.columns) - {_jp, prefkey}
        common = sorted(featsK & featsP)
        if featsK != featsP:
            self._logger.warning(
                "Geo-Anreicherung: Feature-Spalten der Referenzen unterscheiden sich — verwendet "
                "wird die Schnittmenge (%d Spalten). Nur in KGS8-Referenz: %s | nur in PLZ-Referenz: %s",
                len(common), sorted(featsK - featsP)[:10], sorted(featsP - featsK)[:10],
            )
        if not common:
            raise ValueError(
                "Kombinierte Geo-Anreicherung: Die beiden Referenzdatensätze haben KEINE gemeinsamen "
                "Feature-Spalten — pro Sample eine Quelle wählen setzt gleiche Spalten voraus. "
                "Spaltennamen angleichen oder nur eine Anreicherung aktivieren."
            )

        prefix = str(dp.kgs8_prefix or "").upper()
        out_names = {c: f"{prefix}{c}" for c in common}
        _collide = [out_names[c] for c in common if out_names[c] in df.columns]
        if _collide:
            self._logger.warning(
                "Geo-Anreicherung (%s): %d Spalte(n) existieren bereits und werden NICHT "
                "überschrieben: %s. Bei Bedarf data_prep.kgs8_prefix setzen.",
                label, len(_collide), sorted(_collide)[:10],
            )
            common = [c for c in common if out_names[c] not in df.columns]
        if not common:
            self._logger.warning(
                "Geo-Anreicherung (%s): keine anspielbaren Feature-Spalten übrig — Daten unverändert.",
                label,
            )
            return df

        left_k = self._normalize_kgs8_key(df[kkey])
        left_p = self._normalize_plz_key(df[pkey])
        d_plz, d_kgs, card_src = self._geo_load_cardinalities(dp, left_p, left_k, label=label)

        n_plz_je_kgs8 = left_k.map(d_kgs).fillna(1).astype(int)   # wie viele PLZ hat die Gemeinde
        n_kgs8_je_plz = left_p.map(d_plz).fillna(1).astype(int)   # wie viele Gemeinden überspannt die PLZ
        tie = str(dp.geo_tie_source or "kgs8")
        src = np.where(n_plz_je_kgs8 > n_kgs8_je_plz, "plz",
                       np.where(n_kgs8_je_plz > n_plz_je_kgs8, "kgs8", tie))
        hit_p = left_p.isin(set(refP[_jp].tolist())).to_numpy()
        hit_k = left_k.isin(set(refK[_jk].tolist())).to_numpy()
        src = np.where((src == "plz") & ~hit_p & hit_k, "kgs8", src)
        src = np.where((src == "kgs8") & ~hit_k & hit_p, "plz", src)
        src = np.where(~hit_p & ~hit_k, "none", src)
        src = pd.Series(src, index=df.index)

        n_before = len(df)
        merged = df.copy()
        merged[_jk], merged[_jp] = left_k, left_p
        refK2 = refK[[_jk] + list(common)].rename(columns={c: c + "__GK" for c in common})
        refP2 = refP[[_jp] + list(common)].rename(columns={c: c + "__GP" for c in common})
        merged = merged.merge(refK2, on=_jk, how="left").merge(refP2, on=_jp, how="left")
        if len(merged) != n_before:
            raise RuntimeError("Geo-Join hat die Zeilenzahl verändert — Referenzen sind dedupliziert, "
                               "das darf nicht passieren.")
        merged.index = df.index
        use_plz = (src == "plz").to_numpy()
        for c in common:
            vals = merged[c + "__GK"].where(~use_plz, merged[c + "__GP"])
            merged[out_names[c]] = vals
        merged = merged.drop(columns=[_jk, _jp] + [c + "__GK" for c in common] + [c + "__GP" for c in common])

        feat_cols = [out_names[c] for c in common]
        geo_src_col = f"{prefix}GEO_SOURCE"
        if geo_src_col in merged.columns:
            self._logger.warning(
                "Geo-Anreicherung: Spalte '%s' existiert bereits — Herkunfts-Flag wird NICHT "
                "geschrieben (Kollision).", geo_src_col,
            )
        else:
            merged[geo_src_col] = src.astype(str)
            feat_cols = feat_cols + [geo_src_col]

        counts = src.value_counts().to_dict()
        rate = float((src != "none").mean()) if n_before else 0.0
        self._geo_last_match_rate = rate
        _log = self._logger.warning if rate < 0.9 else self._logger.info
        _log(
            "Geo-Anreicherung (%s, genauere Ebene je Sample): %d Spalte(n) angespielt. Quelle je "
            "Sample: %s. Kardinalitäten: %s. Treffer gesamt: %.1f%%%s",
            label, len(feat_cols), {k: int(v) for k, v in counts.items()}, card_src, 100.0 * rate,
            "." if rate >= 0.9 else " — NIEDRIGE Trefferquote: Schlüsselformate prüfen.",
        )

        if label == "Train":
            self._kgs8_added_cols = list(getattr(self, "_kgs8_added_cols", []) or []) + list(feat_cols)
            self._geo_info = {
                "mode": "finer",
                "kgs8_file": str(dp.kgs8_file),
                "plz_file": str(dp.plz_file),
                "cardinality_source": card_src,
                "tie_source": tie,
                "features_added": int(len(feat_cols)),
                "source_counts": {k: int(v) for k, v in counts.items()},
                "match_rate": round(rate, 4),
                "added_columns": list(feat_cols)[:200],
            }
        if dp.log_to_mlflow:
            try:
                import mlflow
                suffix = "" if label == "Train" else "_eval"
                mlflow.log_metric(f"geo_match_rate{suffix}", rate)
                if label == "Train":
                    mlflow.log_param("geo_source_mode", "finer")
                    for k in ("plz", "kgs8", "none"):
                        mlflow.log_metric(f"geo_source_{k}", int(counts.get(k, 0)))
            except Exception:
                pass
        return merged

    def _apply_geo_enrichment(self, df: pd.DataFrame, dp, *, label: str) -> pd.DataFrame:
        """Weiche der Geo-Anreicherung: KGS8 solo | PLZ solo | kombiniert.
        Bei beiden aktiven Anreicherungen entscheidet geo_source_mode
        ("finer" = Default; "kgs8"/"plz" erzwingen eine Quelle)."""
        k_on = bool(getattr(dp, "kgs8_enrich", False))
        p_on = bool(getattr(dp, "plz_enrich", False))
        if k_on and p_on:
            mode = str(getattr(dp, "geo_source_mode", "finer") or "finer")
            if mode == "kgs8":
                return self._enrich_with_kgs8(df, dp, label=label)
            if mode == "plz":
                return self._enrich_with_plz(df, dp, label=label)
            return self._enrich_with_geo_finer(df, dp, label=label)
        if k_on:
            return self._enrich_with_kgs8(df, dp, label=label)
        if p_on:
            return self._enrich_with_plz(df, dp, label=label)
        return df

    # ── Datetime-Features ──────────────────────────────────────────────
    _DT_LOCAL_TZ = "Europe/Berlin"

    _DT_OFFSET_RE = r"(?i)\d{1,2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?\s*(?:Z|UTC|[+-]\d{2}(?::?\d{2})?)\s*$"

    @classmethod
    def _dt_to_local(cls, s: pd.Series) -> pd.Series:
        """Zeitspalte → datetime64 ohne Zone in lokaler Zeit (Europe/Berlin).

        EIN Parser für Training, Eval und Scoring. Echte datetime64-Spalten
        bleiben, wie sie sind; Strings/Objekte werden gelesen (deutsche und
        ISO-Schreibweise), Zeitzonen-Angaben nach Europe/Berlin umgerechnet.
        Tragen die Werte UNTERSCHIEDLICHE UTC-Offsets (ISO-Strings über die
        Zeitumstellung hinweg, "+01:00" und "+02:00", oder teils ohne Angabe),
        liefert pandas keine Datumsspalte mehr — dann wird jeder Wert einzeln
        eingeordnet: mit Offset → Zeitpunkt, nach Europe/Berlin umgerechnet;
        ohne Offset → Uhrzeit wie geschrieben."""
        if pd.api.types.is_datetime64_any_dtype(s):
            ts = s
        else:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FutureWarning)
                    ts = pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=True)
            except (ValueError, TypeError):
                ts = None
            if ts is None or not pd.api.types.is_datetime64_any_dtype(ts):
                u = pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=True, utc=True)
                aware = s.astype("string").str.contains(cls._DT_OFFSET_RE, regex=True).fillna(False).astype(bool)
                ts = u.dt.tz_convert(cls._DT_LOCAL_TZ).dt.tz_localize(None).where(aware, u.dt.tz_localize(None))
        if getattr(ts.dt, "tz", None) is not None:
            ts = ts.dt.tz_convert(cls._DT_LOCAL_TZ).dt.tz_localize(None)
        return ts

    def _dt_build_plan(self, df: pd.DataFrame, dp) -> dict:
        """Erstellt den Extraktionsplan auf den TRAIN-Daten.

        Je Spalte: Rolle (production/analysis/drop) und die konkreten
        Ableitungen. Der Plan wird für die Eval-Daten 1:1 wiederverwendet,
        damit Train und External-Eval exakt dieselben Spalten erzeugen."""
        prod_req = {str(c).upper() for c in (dp.datetime_production or [])}
        ana_req = {str(c).upper() for c in (dp.datetime_analysis or [])}
        listed = prod_req | ana_req
        # Kandidaten: echte datetime64-Spalten (Parquet/SAS) + explizit
        # gelistete String-Spalten (CSV liest Datumsangaben als object).
        # Ist eine explizite features-Liste gesetzt, zählt die DEFAULT-Rolle
        # nur noch für dort ausgewählte Spalten — in der Feature-Auswahl
        # abgewählte Spalten werden von der Datetime-Logik nicht mehr
        # betrachtet. Explizite Listung gewinnt (bewusste Entscheidung).
        _feat_sel = {str(f).upper() for f in (dp.features or [])} if dp.features else None
        cand = [c for c in df.columns
                if str(c).upper() in listed
                or (pd.api.types.is_datetime64_any_dtype(df[c])
                    and (_feat_sel is None or str(c).upper() in _feat_sel))]
        plan, skipped = {}, []
        for col in cand:
            cu = str(col).upper()
            # In BEIDEN Listen → beide Rollen (Zyklik in X + Kohorte im
            # Seitenkanal); sonst Einzelrolle bzw. Default.
            role = ("both" if (cu in prod_req and cu in ana_req)
                    else "production" if cu in prod_req
                    else "analysis" if cu in ana_req
                    else str(dp.datetime_default_role or "analysis"))
            is_dt = pd.api.types.is_datetime64_any_dtype(df[col])
            if not is_dt and pd.api.types.is_numeric_dtype(df[col]) and bool(df[col].notna().any()):
                # Zahlen sind als Datum nicht eindeutig (Epoch-Sekunden? SAS-Zahl?
                # JJJJMMTT?) — pandas würde sie als Nanosekunden seit 1970 lesen:
                # jede Zeile Januar 1970, also konstante, sinnlose Features.
                raise ValueError(
                    f"Datetime-Features: Spalte '{col}' ist als Zeitspalte gelistet, enthält aber Zahlen "
                    f"(dtype {df[col].dtype}). Zahlen lassen sich nicht eindeutig als Datum lesen (Epoch-Sekunden, "
                    "SAS-Zahl, JJJJMMTT?) und würden als Nanosekunden seit 1970 gedeutet. Abhilfe: die Spalte in "
                    "der Quelle als Datum bzw. Datums-Text liefern (SAS: Datumsformat vergeben) oder aus "
                    "datetime_production/datetime_analysis entfernen."
                )
            if not is_dt:
                parsed = self._dt_to_local(df[col])
                _nn = int(df[col].notna().sum())
                ok = int(parsed.notna().sum())
                if _nn > 0 and ok / _nn < 0.9:
                    skipped.append(col)
                    self._logger.warning(
                        "Datetime-Features: Spalte '%s' ist gelistet, aber nur %.0f%% der Werte "
                        "sind als Datum lesbar — Spalte wird übersprungen (bleibt unverändert).",
                        col, 100.0 * ok / max(_nn, 1),
                    )
                    continue
            if role == "drop":
                plan[col] = {"role": "drop", "prod": [], "ana": [], "parse": not is_dt}
                continue
            ts = self._dt_to_local(df[col])
            has_time = bool((ts.dropna().dt.normalize() != ts.dropna()).any())
            # Produktions-Set hängt an der AUSSPIELUNGSART (global, eine
            # Variante für alle Zeitspalten). Staleness-Regel: nutzbar ist
            # ein Kalendermerkmal, wenn seine Periode deutlich länger ist
            # als der Score-Erneuerungstakt.
            #   api   → Situation des Ereignisses ist beim Scoring bekannt:
            #           volle Zyklik (Monat, Wochentag, Wochenende, Uhrzeit).
            #   batch → Score ist vorberechnet; Uhrzeit/Wochentag des
            #           künftigen Ereignisses sind unbekannt — nur träge
            #           Kalenderposition (Monat, Quartal).
            mode = str(getattr(dp, "datetime_scoring_mode", "") or "")
            if role in ("production", "both"):
                if mode not in ("api", "batch"):
                    raise ValueError(
                        "data_prep.datetime_scoring_mode (api | batch) muss gesetzt sein, sobald "
                        f"eine Zeitspalte die Rolle production/both hat (hier: '{col}'). Die "
                        "Ausspielungsart bestimmt, welche Ableitungen beim Scoring überhaupt "
                        "verfügbar sind: api = Score im Moment des Ereignisses (volle Zyklik "
                        "inkl. Uhrzeit/Wochentag), batch = vorberechneter Score (nur träge "
                        "Kalendermerkmale _MONTH/_QUARTER — Uhrzeit/Wochentag des künftigen "
                        "Ereignisses sind beim Batch-Lauf unbekannt)."
                    )
                _prod_set = (["MONTH", "DAY_OF_WEEK", "IS_WEEKEND"] + (["HOUR_OF_DAY"] if has_time else [])
                             if mode == "api" else ["MONTH", "QUARTER"])
            else:
                _prod_set = []
            _ana_full = ["YEAR", "QUARTER", "MONTH", "YEAR_MONTH"]
            if role == "production":
                prod, ana = _prod_set, []
            elif role == "analysis":
                prod, ana = [], _ana_full
            else:  # both — Analyse-Teil ohne Doppelanlage zum Produktions-Teil
                prod = _prod_set
                ana = [d for d in _ana_full if d not in _prod_set]
            plan[col] = {"role": role, "prod": prod, "ana": ana, "parse": not is_dt}
        return {"columns": plan, "skipped": skipped}

    def _engineer_datetime_features(self, df: pd.DataFrame, dp, *, label: str) -> pd.DataFrame:
        """Extrahiert Datetime-Features nach Plan und verwirft die Rohspalten.

        Train baut den Plan (self._dt_plan) und registriert Produktions-
        (self._dt_prod_cols, werden zwingend Features) und Analyse-Spalten
        (self._dt_analysis_cols, landen in analysis_columns.parquet statt X).
        Eval wendet exakt denselben Plan an."""
        if label == "Train":
            self._dt_plan = self._dt_build_plan(df, dp)
            self._dt_prod_cols, self._dt_analysis_cols = [], []
        plan = getattr(self, "_dt_plan", None) or {"columns": {}, "skipped": []}
        made_prod, made_ana, dropped = [], [], []
        for col, spec in plan["columns"].items():
            if col not in df.columns:
                if label != "Train":
                    self._logger.warning(
                        "Datetime-Features (%s): Spalte '%s' fehlt in den Eval-Daten — "
                        "abgeleitete Spalten bleiben dort leer (Preprocessor füllt auf).",
                        label, col,
                    )
                continue
            if spec["role"] == "drop":
                df = df.drop(columns=[col])
                dropped.append(col)
                continue
            ts = self._dt_to_local(df[col])
            cu = str(col).upper()
            for d, _is_prod in [(x, True) for x in spec["prod"]] + [(x, False) for x in spec["ana"]]:
                name = f"{cu}_{d}"
                if name in df.columns:
                    self._logger.warning(
                        "Datetime-Features (%s): Zielspalte '%s' existiert bereits — wird NICHT "
                        "überschrieben (Ableitung übersprungen).", label, name,
                    )
                    continue
                if d == "MONTH":
                    df[name] = ts.dt.month.astype("float64")
                elif d == "DAY_OF_WEEK":
                    df[name] = ts.dt.dayofweek.add(1).astype("float64")   # ISO: Mo=1 … So=7
                elif d == "IS_WEEKEND":
                    df[name] = (ts.dt.dayofweek >= 5).astype("float64").where(ts.notna())
                elif d == "HOUR_OF_DAY":
                    df[name] = ts.dt.hour.astype("float64")
                elif d == "YEAR":
                    df[name] = ts.dt.year.astype("float64")
                elif d == "QUARTER":
                    df[name] = ts.dt.quarter.astype("float64")
                elif d == "YEAR_MONTH":
                    df[name] = ts.dt.strftime("%Y-%m")
                if label == "Train":
                    (made_prod if _is_prod else made_ana).append(name)
            df = df.drop(columns=[col])
            dropped.append(col)
        if label == "Train":
            if str(getattr(dp, "datetime_scoring_mode", "") or "") == "batch" and made_prod:
                self._logger.info(
                    "Datetime-Features: Ausspielungsart batch — Produktions-Set auf träge "
                    "Kalendermerkmale beschränkt (%s). Uhrzeit/Wochentag des künftigen "
                    "Ereignisses sind beim vorberechneten Score unbekannt und werden "
                    "bewusst nicht abgeleitet.", made_prod,
                )
            self._dt_prod_cols = made_prod
            self._dt_analysis_cols = made_ana
            self._dt_info = {
                "scoring_mode": getattr(dp, "datetime_scoring_mode", None),
                "columns": {c: s["role"] for c, s in plan["columns"].items()},
                "production_features": made_prod,
                "analysis_features": made_ana,
                "dropped_raw": dropped,
                "skipped_unparseable": list(plan["skipped"]),
            }
            self._logger.info(
                "Datetime-Features (Train): %d Spalte(n) verarbeitet → %d Produktions-Features, "
                "%d Analyse-Spalten, Rohspalten verworfen: %s",
                len(plan["columns"]), len(made_prod), len(made_ana), dropped,
            )
            if dp.log_to_mlflow:
                try:
                    import mlflow
                    mlflow.log_metric("datetime_production_features", len(made_prod))
                    mlflow.log_metric("datetime_analysis_features", len(made_ana))
                except Exception:
                    pass
        return df

    def run(self) -> DataPrepOutputs:
        dp = self.dp
        out_dir = Path(dp.output_path)
        # Kontrakt-Check: Die Analyse liest X/Y/T über data_files.* und sucht
        # Nebenartefakte (file_source.parquet, dataprep_config.yml) NEBEN x_file.
        # DataPrep schreibt aber ausschließlich nach output_path (feste Namen).
        # Eigene, abweichende data_files-Pfade führen sonst zu stillen Lücken.
        try:
            _df_cfg = getattr(self.cfg, "data_files", None)
            if _df_cfg is not None:
                _mism = {
                    lbl: str(p) for lbl, p in
                    (("x_file", getattr(_df_cfg, "x_file", "")),
                     ("y_file", getattr(_df_cfg, "y_file", "")),
                     ("t_file", getattr(_df_cfg, "t_file", "")))
                    if p and Path(str(p)).parent.resolve() != out_dir.resolve()
                }
                if _mism:
                    self._logger.warning(
                        "data_files-Pfade zeigen NICHT auf output_path (%s): %s. "
                        "DataPrep schreibt alle Artefakte nach output_path — die Analyse würde "
                        "unter diesen Pfaden nichts bzw. Fremdes finden (X/Y/T, file_source.parquet, "
                        "dataprep_config.yml). Empfehlung: data_files auf '%s/<Name>.parquet' setzen.",
                        out_dir, _mism, out_dir,
                    )
        except Exception:
            pass
        out_dir.mkdir(parents=True, exist_ok=True)

        mlflow_run = None
        if dp.log_to_mlflow:
            try:
                import mlflow
            except ModuleNotFoundError as e:
                raise ModuleNotFoundError(
                    "MLflow ist nicht installiert. Für DataPrep-Läufe mit Logging wird MLflow benötigt (pip install mlflow)."
                ) from e

            # MLflow Tracking: Konsolidiert unter work_dir.
            # MLFLOW_TRACKING_URI hat Vorrang (z.B. Remote-Server).
            import os
            work_dir = self.cfg.constants.resolved_work_dir
            os.makedirs(work_dir, exist_ok=True)
            # File-Store-Opt-in BEDINGUNGSLOS — auch eine extern gesetzte
            # MLFLOW_TRACKING_URI kann auf einen File-Pfad zeigen; hinge das
            # Opt-in am if unten, crashte set_experiment genau dann.
            from rubin.utils.mlflow_compat import allow_file_store
            allow_file_store()
            if not os.environ.get("MLFLOW_TRACKING_URI"):
                # Lokaler File-Store ist hier der gewollte Betriebsmodus (Single-User-
                # Tracking, Artefakte konsolidiert unter work_dir; MLflow >=3.14
                # verlangt dafuer das Opt-in oben).
                mlflow_dir = os.path.join(work_dir, "mlruns")
                mlflow.set_tracking_uri(f"file://{os.path.abspath(mlflow_dir)}")

            exp_name = dp.mlflow_experiment_name or self.cfg.mlflow.experiment_name
            from rubin.utils.mlflow_compat import set_experiment_robust
            set_experiment_robust(mlflow, exp_name, logger=self._logger)

            # Run-Name: User-Eingabe oder auto-generiert
            from rubin.utils.run_names import generate_run_name
            run_name = dp.mlflow_run_name if dp.mlflow_run_name else generate_run_name("Datenaufbereitung")
            mlflow.start_run(run_name=run_name)
            mlflow_run = mlflow.active_run()
            mlflow.log_param("pipeline", "data_prep")
            # Snapshot der zentralen Konfiguration ist in DataPrep-Läufen sehr hilfreich,
            # weil Datenaufbereitung und Analyse damit reproduzierbar bleiben.
            if self.cfg.source_config_path and Path(str(self.cfg.source_config_path)).is_file():
                mlflow.log_artifact(self.cfg.source_config_path)

            # Experiment-Name im Output-Verzeichnis speichern, damit die
            # Analyse-Pipeline das gleiche Experiment verwenden kann.
            try:
                (out_dir / ".mlflow_experiment").write_text(exp_name, encoding="utf-8")
            except Exception:
                pass

            # Run-Name im Output-Verzeichnis speichern, damit die UI ihn
            # auf der Konfigurationsseite automatisch übernehmen kann.
            try:
                (out_dir / ".mlflow_run_name").write_text(run_name, encoding="utf-8")
            except Exception:
                pass

        try:
            return self._run_inner(dp, out_dir)
        finally:
            if dp.log_to_mlflow and mlflow_run is not None:
                import mlflow
                mlflow.end_run()

    def _run_inner(self, dp, out_dir) -> DataPrepOutputs:
        """Innere Logik der Datenaufbereitung (von run() aufgerufen)."""
        has_eval = dp.eval_data_path and len(dp.eval_data_path) > 0
        total = 7 if has_eval else 6
        step = [0]
        def _progress(label):
            step[0] += 1
            print(f"[rubin] Step {step[0]}/{total}: {label}", flush=True)

        _progress("Dateien einlesen")
        df = self._read_files()

        # ── KGS8-Anreicherung (optional): Regional-Features je Sample anspielen ──
        # Direkt nach dem Einlesen (reiner Spalten-Join, Zeilenzahl unverändert),
        # damit alle Folgeschritte (Dedup, Balance, Feature-Extraktion, Eval-
        # Transformation) die angespielten Spalten bereits sehen.
        if dp.kgs8_enrich or dp.plz_enrich:
            df = self._apply_geo_enrichment(df, dp, label="Train")

        # ── Datetime-Features (optional): nach der Anreicherung, vor allen
        # zeilenverändernden Schritten — reiner Spalten-Umbau.
        if dp.datetime_features:
            df = self._engineer_datetime_features(df, dp, label="Train")

        _progress("Deduplizierung")
        # Provenienz: Original-Zeilennummer INNERHALB der jeweiligen Quelldatei
        # als Begleitspalte, BEVOR Dedup/Balance Zeilen entfernen und die Indizes
        # neu setzen. Wandert als normale Spalte durch beide Schritte und wird
        # beim Save als row_provenance.parquet neben X/Y/T abgelegt — damit ist
        # im Nachhinein exakt rekonstruierbar, welche Zeilen der Originaldateien
        # behalten wurden (inkl. WELCHES Duplikat einer ID gewonnen hat).
        if "__orig_row__" not in df.columns:
            if "__file_source__" in df.columns:
                df["__orig_row__"] = df.groupby("__file_source__").cumcount()
            else:
                df["__orig_row__"] = range(len(df))
        # Deduplizierung: auf einen Eintrag pro Kunde reduzieren.
        # Geschieht VOR der Treatment-Balance-Prüfung und Feature-Reduktion,
        # damit die Balance-Raten auf deduplizierten Daten berechnet werden
        # und die ID-Spalte anschließend entfernt werden kann.
        treat_col = str(dp.treatment).upper()
        eval_mask = None
        if dp.deduplicate:
            if not dp.deduplicate_id_column:
                raise ValueError(
                    "data_prep.deduplicate ist aktiviert, aber data_prep.deduplicate_id_column ist nicht gesetzt. "
                    "Bitte den Spaltennamen angeben, der die Kunden-ID enthält (z. B. 'PARTNER_ID')."
                )
            id_col = str(dp.deduplicate_id_column).upper()
            if id_col not in df.columns:
                raise ValueError(
                    f"Deduplizierungsspalte '{id_col}' ist nicht im Datensatz vorhanden. "
                    f"Verfügbare Spalten: {list(df.columns)[:20]}"
                )
            n_before = len(df)
            # Zufälliger Vertreter je ID statt "erstes File gewinnt": Bei
            # Duplikaten ÜBER Dateien hinweg würde keep="first" auf dem
            # konkatenierten Frame systematisch die früheren Dateien bevorzugen
            # (spätere — z. B. das TMES-Eval-File — verlören alle
            # Überschneidungen: Selektionsbias). Deshalb: seed-reproduzierbar
            # mischen → dedupen → ursprüngliche Zeilenordnung wiederherstellen.
            _dedup_seed = int(getattr(self.cfg.constants, "random_seed", 42) or 42)
            if "__file_source__" in df.columns:
                _src_before = df["__file_source__"].value_counts().to_dict()
            df = (
                df.sample(frac=1.0, random_state=_dedup_seed)
                  .drop_duplicates(subset=[id_col], keep="first")
                  .sort_index()
                  .reset_index(drop=True)
            )
            if "__file_source__" in df.columns:
                _src_after = df["__file_source__"].value_counts().to_dict()
                self._logger.info(
                    "Deduplizierung: zufälliger Vertreter je '%s' (Seed %d) — Zeilen je Datei vorher %s → nachher %s.",
                    id_col, _dedup_seed, _src_before, _src_after,
                )
            n_after = len(df)
            n_removed = n_before - n_after
            if n_removed > 0:
                self._logger.info(
                    "Deduplizierung auf '%s': %d → %d Zeilen (%d Duplikate entfernt).",
                    id_col, n_before, n_after, n_removed,
                )
            if dp.log_to_mlflow:
                import mlflow
                mlflow.log_param("deduplicate_column", id_col)
                mlflow.log_metric("deduplicate_rows_before", n_before)
                mlflow.log_metric("deduplicate_rows_after", n_after)
                mlflow.log_metric("deduplicate_rows_removed", n_removed)

        # ── Treatment-Balance-Prüfung bei mehreren Dateien (nach Dedup!) ──
        if "__file_source__" in df.columns and treat_col in df.columns:
            df = self._check_and_balance_treatments(df, treat_col, dp, _progress)

        # ── "Train Many, Evaluate Some": Eval-Maske extrahieren (nach Dedup!) ──
        if "__file_source__" in df.columns and dp.eval_file_index is not None:
            # Normalisiere zu Liste — die Config erlaubt Skalar ODER Liste (Union-Typ
            # in settings.py; die UI emittiert bei einer Datei die Skalar-Form).
            _eval_indices = [dp.eval_file_index] if isinstance(dp.eval_file_index, int) else list(dp.eval_file_index)
            valid_indices = sorted(df["__file_source__"].unique())
            _invalid = [i for i in _eval_indices if i not in valid_indices]
            if _invalid:
                self._logger.warning(
                    "eval_file_index %s nicht in Datei-Indizes %s — übersprungen.",
                    _invalid, valid_indices,
                )
            _valid_eval = [i for i in _eval_indices if i in valid_indices]
            if _valid_eval:
                eval_mask = df["__file_source__"].isin(_valid_eval).to_numpy()
                n_eval = int(eval_mask.sum())
                n_total = len(df)
                if n_eval == 0:
                    self._logger.warning("eval_file_index %s: Keine Zeilen nach Balance/Dedup. Eval-Maske wird nicht erstellt.", _valid_eval)
                    eval_mask = None
                else:
                    _idx_str = ", ".join(str(i) for i in _valid_eval)
                    self._logger.info(
                        "TMES: Dateien [%s] als Eval-Set (%d von %d Zeilen = %.1f%%).",
                        _idx_str, n_eval, n_total, n_eval / max(n_total, 1) * 100,
                    )

        # __file_source__ aufräumen — Zuordnung vorher puffern: Sie wird beim
        # Save als file_source.parquet neben X/Y/T abgelegt (falls mehrere
        # Dateien), damit die Analyse eine Qini-Aufschlüsselung JE QUELLDATEI
        # rechnen kann (Diagnose bei gepoolten, heterogenen Experimenten).
        self._file_source_vals = None
        if "__file_source__" in df.columns:
            import os as _os
            # __file_source__ trägt den Datei-INDEX — für lesbare Report-Zeilen
            # auf den Dateinamen (Basename aus data_prep.data_path) mappen.
            _paths = [str(p) for p in (dp.data_path or [])]
            def _label(v):
                sv = str(v)
                if sv.isdigit() and int(sv) < len(_paths):
                    return _os.path.basename(_paths[int(sv)])
                return _os.path.basename(sv) or sv
            _fs = df["__file_source__"].map(_label)
            if _fs.nunique() > 1:
                self._file_source_vals = _fs.tolist()
        # Provenienz-Puffer: welche Original-Zeilen überlebt haben. ID nur, wenn
        # Dedup aktiv war (dann ist sie eindeutig je Zeile und noch im Frame).
        self._row_provenance = None
        if "__orig_row__" in df.columns:
            _prov = {"orig_row": df["__orig_row__"].astype("int64").tolist()}
            if "__file_source__" in df.columns:
                import os as _os2
                _paths2 = [str(p) for p in (dp.data_path or [])]
                def _label2(v):
                    sv = str(v)
                    if sv.isdigit() and int(sv) < len(_paths2):
                        return _os2.path.basename(_paths2[int(sv)])
                    return _os2.path.basename(sv) or sv
                _prov["file"] = df["__file_source__"].map(_label2).tolist()
            _id_col_prov = str(dp.deduplicate_id_column).upper() if (dp.deduplicate and dp.deduplicate_id_column) else None
            if _id_col_prov and _id_col_prov in df.columns:
                _prov[_id_col_prov] = df[_id_col_prov].tolist()
            self._row_provenance = _prov
            df = df.drop(columns=["__orig_row__"])
        if "__file_source__" in df.columns:
            df = df.drop(columns=["__file_source__"])

        # ── Gruppen-Puffer (data_prep.group_column → groups.parquet) ──
        # Eine Gruppen-ID je überlebender Zeile (z. B. Partner-ID): Die Analyse
        # hält damit alle Zeilen einer Gruppe im selben CV-Fold (Zwillings-
        # Leakage-Prävention bei Mehrfach-Samples derselben Einheit).
        self._group_vals = None
        if dp.group_column:
            _gcol = str(dp.group_column).upper()
            # Kombination mit Deduplizierung: auf DERSELBEN Spalte ist die
            # Gruppierung wirkungslos (nach Dedup ist jede Gruppe ein
            # Singleton → Gruppen-CV == normale CV) — fast sicher ein
            # Konfigurationsfehler. Auf VERSCHIEDENEN Spalten ist die Kombi
            # legitim (z. B. exakte Duplikate je LEAD_ID entfernen UND
            # Mehrfach-Leads je PARTNER_ID in den Folds zusammenhalten).
            if dp.deduplicate and dp.deduplicate_id_column:
                _dcol = str(dp.deduplicate_id_column).upper()
                if _dcol == _gcol:
                    self._logger.warning(
                        "deduplicate_id_column und group_column zeigen beide auf '%s': "
                        "Nach der Deduplizierung ist jede Gruppe ein Singleton — die "
                        "Gruppen-Folds sind damit wirkungslos (identisch zu normaler CV). "
                        "Gemeint ist fast immer ENTWEDER Deduplizieren ODER Gruppen-Folds.",
                        _gcol,
                    )
                else:
                    self._logger.info(
                        "Deduplizierung (je '%s') UND Gruppen-Folds (je '%s') kombiniert: "
                        "exakte Duplikate werden entfernt, die verbleibenden Mehrfach-Samples "
                        "je Gruppe bleiben in den Folds zusammen.",
                        _dcol, _gcol,
                    )
            if _gcol not in df.columns:
                raise ValueError(
                    f"data_prep.group_column '{dp.group_column}' nicht in den eingelesenen "
                    f"Spalten gefunden (nach Uppercase-Normalisierung gesucht als '{_gcol}'). "
                    "Bitte Spaltennamen prüfen — die Spalte muss in den Rohdaten vorhanden sein."
                )
            _g_series = df[_gcol]
            _n_missing = int(_g_series.isna().sum())
            _g_str = _g_series.astype(str)
            if _n_missing > 0:
                # NaN-Gruppen NICHT zu einer Riesengruppe "nan" verschmelzen:
                # jede Zeile ohne Gruppen-ID wird ihre eigene Einheit.
                _nan_pos = _g_series.isna().to_numpy().nonzero()[0]
                _g_str = _g_str.copy()
                _g_str.iloc[_nan_pos] = [f"__einzeln_{i}" for i in _nan_pos]
                self._logger.warning(
                    "group_column '%s': %d Zeilen ohne Gruppen-ID — jede davon wird als eigene Gruppe behandelt.",
                    _gcol, _n_missing,
                )
            self._group_vals = _g_str.tolist()
            _n_groups = _g_str.nunique()
            _dups = len(_g_str) - _n_groups
            self._logger.info(
                "Gruppen-Spalte '%s': %d Zeilen, %d Gruppen (%d Zeilen in Mehrfach-Gruppen-Anteil) "
                "→ groups.parquet. Die Analyse nutzt Gruppen-Folds in CV, Tuning und EconML-Cross-Fitting.",
                _gcol, len(_g_str), _n_groups, _dups,
            )

        _progress("Feature-Extraktion")

        score_col = str(dp.score_name).upper() if dp.score_name else None
        target_cols = self._target_cols()
        treat_col = str(dp.treatment).upper()

        if dp.features:
            # Explizite Feature-Liste aus UI oder YAML → höchste Priorität
            # Uppercase-Abgleich: dp.features kann Mixed-Case enthalten, df.columns sind UPPER
            features_upper = [str(f).upper() for f in dp.features]
            available_features = [f for f in features_upper if f in df.columns]
            X = df[available_features].copy()
            if dp.categorical_columns:
                cat_upper = [str(c).upper() for c in dp.categorical_columns]
                categorical_columns = [c for c in cat_upper if c in X.columns]
            else:
                categorical_columns = []
            self._logger.info("Explizite Feature-Liste: %d Features, %d kategorisch.", len(available_features), len(categorical_columns))
        elif dp.feature_path:
            # Feature-Dictionary vorhanden → verwende ROLE/NAME/LEVEL
            _fp = str(dp.feature_path)
            if _fp.lower().endswith(".csv"):
                feature_dictionary = pd.read_csv(_fp)
            else:
                # .xlsx / .xls → openpyxl, dann xlrd als Fallback
                try:
                    feature_dictionary = pd.read_excel(_fp, engine="openpyxl")
                except Exception:
                    feature_dictionary = pd.read_excel(_fp, engine="xlrd")
            # Dictionary-Spaltenheader case-insensitiv machen
            feature_dictionary.columns = [str(c).upper() for c in feature_dictionary.columns]
            required_feature_dict_columns = {"ROLE", "NAME", "LEVEL"}
            missing_feature_dict_columns = sorted(required_feature_dict_columns - set(feature_dictionary.columns))
            if missing_feature_dict_columns:
                raise ValueError(
                    "Im Feature-Dictionary fehlen Pflichtspalten: "
                    f"{missing_feature_dict_columns}. Erwartet werden mindestens ROLE, NAME und LEVEL."
                )
            if dp.log_to_mlflow:
                import mlflow
                mlflow.log_param("feature_path", dp.feature_path)

            input_list = feature_dictionary.loc[feature_dictionary["ROLE"].astype(str).str.upper() == "INPUT", "NAME"].astype(str).str.upper().tolist()
            available_features = [f for f in input_list if f in df.columns]
            X = df[available_features].copy()

            nominal_list = feature_dictionary.loc[feature_dictionary["LEVEL"].astype(str).str.upper() == "NOMINAL", "NAME"].astype(str).str.upper().tolist()
            categorical_columns = [c for c in nominal_list if c in X.columns]
            self._logger.info("Feature-Dictionary: %d INPUT-Features, %d NOMINAL.", len(available_features), len(categorical_columns))
        else:
            # Kein Feature-Dictionary → alle Spalten außer Target/Treatment/Score als Features
            exclude_cols = set(target_cols) | {treat_col}
            if score_col:
                exclude_cols.add(score_col)
            # Die explizit als ID bekannte Spalte (deduplicate_id_column) ist kein
            # Feature: IDs tragen kein kausales Signal, korrelieren aber häufig mit
            # Datei-/Zeitreihenfolge (z.B. TMES-Eval-Datei) und öffnen damit einen
            # Leakage-Kanal. Keine Namensheuristik — nur die konfigurierte Spalte.
            if dp.deduplicate_id_column:
                exclude_cols.add(str(dp.deduplicate_id_column).upper())
                exclude_cols.add(str(dp.deduplicate_id_column))
            # Gruppen-Spalte ist ebenfalls eine ID → kein Feature (Leakage-Kanal).
            if dp.group_column:
                exclude_cols.add(str(dp.group_column).upper())
                exclude_cols.add(str(dp.group_column))
            # Bei aktiver KGS8-Anreicherung ist die Schlüsselspalte eine
            # Join-ID, kein Feature (8-stelliger Gemeindeschlüssel — als Zahl
            # sinnfrei, als Kategorie hochkardinal); analog zu Dedup-/Gruppen-
            # ID. Nur im Automatik-Modus: Bei Feature-Dictionary oder
            # expliziter features-Liste entscheidet weiterhin der Nutzer.
            # Ohne kgs8_enrich bleibt das Verhalten unverändert (keine
            # stille Änderung bestehender Läufe).
            if dp.kgs8_enrich:
                exclude_cols.add(str(dp.kgs8_column or "KGS8").upper())
            if getattr(dp, "plz_enrich", False):
                exclude_cols.add(str(dp.plz_column or "PLZ").upper())
            # Datetime-ANALYSE-Spalten sind bewusst keine Features (absolute
            # Zeit = Scoring-out-of-range + Wellen-Proxy) — sie landen in
            # analysis_columns.parquet neben X/Y/T.
            exclude_cols.update(getattr(self, "_dt_analysis_cols", []) or [])
            available_features = [c for c in df.columns if c not in exclude_cols]
            X = df[available_features].copy()
            categorical_columns = []
            self._logger.info("Kein Feature-Dictionary: %d Features (alle außer Target/Treatment%s).",
                              len(available_features),
                              "/ID" if dp.deduplicate_id_column else "")

        # Gruppen-Spalte darf in KEINEM Branch (explizite Liste, Dictionary) als
        # Feature landen: Gruppen-IDs korrelieren mit Datei-/Zeitstruktur und
        # tragen kein kausales Signal.
        if dp.group_column:
            _gcol_x = str(dp.group_column).upper()
            if _gcol_x in X.columns:
                X = X.drop(columns=[_gcol_x])
                self._logger.warning(
                    "Gruppen-Spalte '%s' aus den Features entfernt (group_column ist eine ID, kein Feature).",
                    _gcol_x,
                )
            # Auch aus available_features entfernen: Die Liste wird für die
            # External-Eval-Transformation wiederverwendet — sonst bekäme
            # X_eval die Spalte, die X nicht mehr hat (Feature-Mismatch).
            available_features = [c for c in available_features if str(c).upper() != _gcol_x]

        # ── In der DataPrep ERZEUGTE Spalten sind IMMER Features ──
        # KGS8-Anreicherung und Datetime-Produktions-Ableitungen: Feature-
        # Dictionary und explizite features-Liste können die frisch erzeugten
        # Spalten nicht kennen — sie werden hier zwingend aufgenommen;
        # exclude_features (unten) kann einzelne weiterhin gezielt
        # ausschließen. Kategorisch-Erkennung per dtype-Heuristik, da das
        # Dictionary keinen LEVEL-Eintrag dafür hat.
        _kgs8_cols = (list(getattr(self, "_kgs8_added_cols", []) or [])
                      + list(getattr(self, "_dt_prod_cols", []) or []))
        if _kgs8_cols:
            _kadd = [c for c in _kgs8_cols if c in df.columns and c not in X.columns]
            for _c in _kadd:
                X[_c] = df[_c]
            available_features = list(available_features) + [c for c in _kadd if c not in available_features]
            _kadd_cat = [c for c in _kadd if str(X[c].dtype) in ("object", "category", "string")]
            if _kadd_cat:
                categorical_columns = list(categorical_columns) + [c for c in _kadd_cat if c not in categorical_columns]
            self._logger.info(
                "KGS8-Anreicherung: %d angespielte Spalte(n) als Features aufgenommen (%d kategorisch per dtype).",
                len(_kadd), len(_kadd_cat),
            )

        if dp.score_as_feature and score_col and score_col in df.columns:
            X[score_col] = df[score_col]

        # Use-Case-Ausschlüsse (Delta über Dictionary/features/Fallback):
        # greift NACH jeder Feature-Bestimmung einheitlich; Target/Treatment/
        # Score sind geschützt.
        if dp.exclude_features:
            _protected = {str(c).upper() for c in [*target_cols, treat_col, score_col or ""] if c}
            _excl = {str(c).upper() for c in dp.exclude_features} - _protected
            _hit = [c for c in X.columns if str(c).upper() in _excl]
            # Tippfehler-Warnung nur für Namen, die auch in den ROHDATEN nicht
            # existieren. Namen, die in den Rohdaten stehen, aber ohnehin kein
            # Input mehr sind (z. B. via UI bereits aus der features-Liste
            # abgewählt), sind kein Tippfehler — sonst warnte jeder Lauf des
            # UI-Flows "Liste → Checkbox-Abwahl" fälschlich.
            _raw_cols = {str(c).upper() for c in df.columns}
            _miss = sorted(_excl - {str(c).upper() for c in X.columns} - _raw_cols)
            if _hit:
                X = X.drop(columns=_hit)
                available_features = [c for c in available_features if c not in _hit]
                categorical_columns = [c for c in categorical_columns if c not in _hit]
                self._logger.info(
                    "exclude_features: %d Spalte(n) für diesen Use Case ausgeschlossen: %s",
                    len(_hit), sorted(_hit),
                )
            if _miss:
                self._logger.warning(
                    "exclude_features: %s nicht unter den Input-Features — Tippfehler "
                    "oder im Dictionary inzwischen umbenannt/entfernt?",
                    _miss,
                )
            # Fürs separate Weglogging zählt die USE-CASE-LISTE (alle real
            # existierenden Namen) — nicht nur die vom Filter aktiv entfernten:
            # Im UI-Flow "Liste → Checkbox-Abwahl" fehlen die Spalten bereits
            # in der features-Liste, der Filter hätte nichts zu tun und die
            # txt bliebe sonst ausgerechnet dort leer.
            self._exclude_applied = sorted(_excl & _raw_cols)
            if dp.log_to_mlflow:
                import mlflow
                mlflow.log_param("exclude_features", ",".join(self._exclude_applied) or "-")

        # Explizite categorical_columns aus YAML/UI überschreiben die Auto-Erkennung
        if dp.categorical_columns and not dp.features:
            cat_upper = [str(c).upper() for c in dp.categorical_columns]
            categorical_columns = [c for c in cat_upper if c in X.columns]


        else:
            # Auto-Modus: object/category-Spalten als kategorisch, numerische Spalten retten
            # CSV/SAS-Dateien laden numerische Spalten als 'object', wenn sie Werte wie
            # ".", "", "N/A" oder Leerzeichen enthalten. Solche Spalten werden hier
            # per pd.to_numeric() zurückkonvertiert, statt sie als kategorisch zu behandeln.
            #
            # WICHTIG: Explizit als kategorisch gelistete Spalten (Feature-Dictionary,
            # Config categorical_columns) werden IMMER als kategorisch übernommen —
            # auch wenn sie einen numerischen Dtype haben (z.B. label-encoded 0/1/2).
            # Die Reklassifizierung greift NUR für auto-erkannte object-Spalten.
            _coerced_count = 0
            _converted_numeric_cat = []
            validated_categorical = []
            for col in X.columns:
                if col in categorical_columns:
                    # Explizit als kategorisch konfiguriert → IMMER übernehmen.
                    # Numerische Spalten (int/float) werden zu category konvertiert —
                    # der User/das Feature-Dictionary hat entschieden.
                    if is_object_like_dtype(X[col].dtype):
                        # Object-Spalte: Prüfen ob sie wirklich Text ist oder
                        # nur wegen Parsing-Artefakten als object geladen wurde
                        coerced = pd.to_numeric(X[col], errors="coerce")
                        n_orig_valid = X[col].notna().sum()
                        n_coerced_valid = coerced.notna().sum()
                        if n_orig_valid > 0 and n_coerced_valid / n_orig_valid >= 0.95:
                            # Fast alle Werte numerisch → als int laden, dann category
                            X[col] = coerced.fillna(-1).astype("int32")
                            _coerced_count += 1
                    if X[col].dtype.kind in ("i", "u", "f"):
                        _converted_numeric_cat.append(col)
                    validated_categorical.append(col)
                elif is_object_like_dtype(X[col].dtype):
                    coerced = pd.to_numeric(X[col], errors="coerce")
                    n_orig_valid = X[col].notna().sum()
                    n_coerced_valid = coerced.notna().sum()
                    if n_orig_valid > 0 and n_coerced_valid / n_orig_valid >= 0.5:
                        X[col] = coerced
                        _coerced_count += 1
                    else:
                        validated_categorical.append(col)
                elif X[col].dtype.name == "category":
                    validated_categorical.append(col)

            categorical_columns = validated_categorical


            if _converted_numeric_cat:
                self._logger.info(
                    "Kategorische Spalten mit numerischem Dtype: %d Spalten "
                    "(explizit als kategorisch konfiguriert, werden als category behandelt): %s",
                    len(_converted_numeric_cat),
                    _converted_numeric_cat[:10] if len(_converted_numeric_cat) <= 10
                    else f"{_converted_numeric_cat[:5]}... (+{len(_converted_numeric_cat)-5})",
                )
            if _coerced_count:
                self._logger.info(
                    "Auto-Typkonversion: %d object-Spalten als numerisch erkannt und konvertiert.",
                    _coerced_count,
                )

        # NaN in kategorischen Spalten → explizite Kategorie "fehlend"
        # (CatBoost-Crash-Schutz; Details im Helper). Gilt für beide
        # Konfigurationswege (explizite categorical_columns wie Auto-Erkennung).
        from rubin.utils.data_utils import decode_bytes_categories, fill_missing_categories
        decode_bytes_categories(X, columns=categorical_columns, logger=self._logger)
        fill_missing_categories(X, columns=categorical_columns, logger=self._logger)

        # Y, T, optional S
        if len(target_cols) == 1:
            Y = df[target_cols[0]].to_numpy().ravel()
        else:
            Y = df[target_cols].sum(axis=1).to_numpy().ravel()
            self._logger.info("Multi-Target: %d Spalten (%s) aufsummiert.", len(target_cols), ", ".join(target_cols))
        T = df[treat_col].to_numpy().ravel()
        S = None
        if score_col and score_col in df.columns:
            S = df[score_col].to_numpy().ravel()

        if dp.binary_target:
            Y = (Y > 0).astype(int)
            if dp.log_to_mlflow:
                import mlflow

                mlflow.log_param("binary_target_conversion", "Target converted to binary (0/1)")

        # ── Wächter: rohe Datetime-Spalten unter den Features ──
        # Rohe Zeitstempel sind für die Modelle unbrauchbar (und bei aktiver
        # Extraktion wären sie längst zerlegt und verworfen). Hierher kommt
        # eine Spalte nur, wenn datetime_features AUS ist oder sie der
        # Datetime-Logik entzogen wurde — laut erinnern: bearbeiten
        # (Extraktion aktivieren) oder abwählen.
        _raw_dt_in_x = [c for c in X.columns if pd.api.types.is_datetime64_any_dtype(X[c])]
        if _raw_dt_in_x:
            self._logger.warning(
                "%d rohe Datetime-Spalte(n) unter den Features: %s — rohe Zeitstempel sind für "
                "die Modelle unbrauchbar. Entweder data_prep.datetime_features aktivieren "
                "(zerlegt sie in nutzbare Ableitungen und verwirft die Rohspalte) oder die "
                "Spalte(n) aus der Feature-Auswahl nehmen.",
                len(_raw_dt_in_x), _raw_dt_in_x,
            )

        _progress("Preprocessing (Encoding, NaN)")
        preproc = fit_preprocessor(X, categorical_columns, fill_na_method=dp.fill_na_method)
        Xp = preproc.transform(X)

        # Artefakte persistieren
        with open(out_dir / "encoding.obj", "wb") as f:
            pickle.dump(preproc.encoding_maps, f)
        with open(out_dir / "missing_values.json", "w", encoding="utf-8") as f:
            json.dump(preproc.fillna_values, f, indent=2, ensure_ascii=False)

        _progress("Memory-Reduktion")
        Xp = reduce_mem_usage(Xp)
        _progress("Artefakte speichern")
        # ── Stale-Dateien aus vorherigen Runs entfernen ──
        # Optionale Dateien (S, eval_mask, eval_*) werden nur geschrieben wenn
        # sie in diesem Run erzeugt wurden. Ohne Cleanup würden veraltete Dateien
        # aus früheren Runs persistieren und Length-Mismatches verursachen.
        for _stale in ["S.parquet", "eval_mask.npy", "groups.parquet",
                       "analysis_columns.parquet", "analysis_columns_eval.parquet",
                       "X_eval.parquet", "T_eval.parquet", "Y_eval.parquet", "S_eval.parquet"]:
            _stale_path = out_dir / _stale
            if _stale_path.exists():
                _stale_path.unlink()
                self._logger.debug("Stale-Datei entfernt: %s", _stale)
        # Nach der Speicherreduktion muss auch das serialisierte Preprocessing den finalen
        # Zielzustand kennen. Sonst würden spätere Transforms wieder auf die alten Typen casten.
        preproc.dtypes_after = Xp.dtypes.apply(lambda x: x.name).to_dict()
        try:
            Xp.to_parquet(out_dir / "X.parquet")
            _fsv = getattr(self, "_file_source_vals", None)
            if _fsv is not None:
                if len(_fsv) == len(Xp):
                    pd.DataFrame({"file_source": _fsv}, index=Xp.index).to_parquet(out_dir / "file_source.parquet")
                    self._logger.info("file_source.parquet gespeichert (%d Zeilen, %d Dateien) — ermöglicht Qini je Quelldatei im Report.", len(_fsv), len(set(_fsv)))
                else:
                    self._logger.info("file_source-Zuordnung übersprungen (Längen-Mismatch %d != %d).", len(_fsv), len(Xp))
            _prov = getattr(self, "_row_provenance", None)
            if _prov is not None:
                _plen = len(_prov["orig_row"])
                if _plen == len(Xp):
                    pd.DataFrame(_prov, index=Xp.index).to_parquet(out_dir / "row_provenance.parquet")
                    self._logger.info(
                        "row_provenance.parquet gespeichert (%d Zeilen, Spalten: %s) — Zeile i von X.parquet stammt aus Original-Zeile orig_row[i] (0-basiert, je Datei) der Spalte 'file'.",
                        _plen, list(_prov.keys()),
                    )
                else:
                    self._logger.info("row_provenance übersprungen (Längen-Mismatch %d != %d).", _plen, len(Xp))
            _gvals = getattr(self, "_group_vals", None)
            if _gvals is not None:
                if len(_gvals) == len(Xp):
                    pd.DataFrame({"group": _gvals}, index=Xp.index).to_parquet(out_dir / "groups.parquet")
                    self._logger.info(
                        "groups.parquet gespeichert (%d Zeilen, %d Gruppen) — die Analyse erkennt die Datei "
                        "automatisch und aktiviert Gruppen-CV.",
                        len(_gvals), len(set(_gvals)),
                    )
                else:
                    self._logger.warning("groups übersprungen (Längen-Mismatch %d != %d).", len(_gvals), len(Xp))
            # Datetime-ANALYSE-Spalten: neben X/Y/T, nie in X — nutzbar als
            # evaluation.benchmark_segments (die Analyse erkennt die Datei).
            _acols = [c for c in (getattr(self, "_dt_analysis_cols", []) or []) if c in df.columns]
            if _acols:
                if len(df) == len(Xp):
                    pd.DataFrame({c: df[c].to_numpy() for c in _acols}, index=Xp.index).to_parquet(
                        out_dir / "analysis_columns.parquet")
                    self._logger.info(
                        "analysis_columns.parquet gespeichert (%d Zeilen, Spalten: %s) — reine "
                        "Analyse-Spalten, z. B. für evaluation.benchmark_segments (Effekt je "
                        "Kohorte/Zeitscheibe); werden nie Modell-Features.",
                        len(df), _acols,
                    )
                else:
                    self._logger.warning("analysis_columns übersprungen (Längen-Mismatch %d != %d).", len(df), len(Xp))
        except ImportError as e:
            raise ImportError(
                "X.parquet konnte nicht geschrieben werden, weil kein Parquet-Engine verfügbar ist. "
                "Bitte 'pyarrow' oder 'fastparquet' installieren."
            ) from e

        dtypes_dict = dict(preproc.dtypes_after)
        with open(out_dir / "dtypes.json", "w", encoding="utf-8") as f:
            json.dump(dtypes_dict, f, indent=2, ensure_ascii=False)

        try:
            pd.DataFrame({"T": T}, index=Xp.index).to_parquet(out_dir / "T.parquet")
            pd.DataFrame({"Y": Y}, index=Xp.index).to_parquet(out_dir / "Y.parquet")
        except ImportError as e:
            raise ImportError(
                "T.parquet/Y.parquet konnten nicht geschrieben werden, weil kein Parquet-Engine verfügbar ist. "
                "Bitte 'pyarrow' oder 'fastparquet' installieren."
            ) from e
        if S is not None:
            try:
                pd.DataFrame({"S": S}, index=Xp.index).to_parquet(out_dir / "S.parquet")
            except ImportError as e:
                raise ImportError(
                    "S.parquet konnte nicht geschrieben werden, weil kein Parquet-Engine verfügbar ist. "
                    "Bitte 'pyarrow' oder 'fastparquet' installieren."
                ) from e

        # Anreicherungs-Plan (Geo-Anspielung, Datetime-Ableitung) an den
        # Preprocessor hängen: er reist mit ihm ins Bundle, damit das Scoring
        # dieselben Schritte auf Rohdaten wiederholt statt die abgeleiteten
        # Spalten als NaN zu ergänzen (rubin/enrichment_replay.py).
        from rubin.enrichment_replay import build_enrichment_plan
        preproc.enrichment_plan = build_enrichment_plan(self, dp)
        if preproc.enrichment_plan is not None:
            _g, _d = preproc.enrichment_plan.get("geo"), preproc.enrichment_plan.get("datetime")
            self._logger.info(
                "Anreicherungs-Plan fürs Scoring gespeichert: Geo=%s, Datetime=%s.",
                f"{len(_g['added_columns'])} Spalte(n)" if _g else "nein",
                f"{len(_d['production_features'])} Feature(s), Ausspielungsart {_d['scoring_mode']}" if _d else "nein",
            )
        with open(out_dir / "preprocessor.pkl", "wb") as f:
            pickle.dump(preproc, f)

        # ── Eval-Maske speichern (Train Many, Evaluate Some) ──
        if eval_mask is not None:
            np.save(out_dir / "eval_mask.npy", eval_mask)
            self._logger.info("eval_mask.npy gespeichert: %d Eval-Zeilen von %d.", int(eval_mask.sum()), len(eval_mask))
            if dp.log_to_mlflow:
                try:
                    import mlflow
                    mlflow.log_param("eval_file_index", dp.eval_file_index)
                    mlflow.log_metric("eval_mask_rows", int(eval_mask.sum()))
                except Exception:
                    pass

        # ── Eval-Daten: fit-on-train, transform-on-eval ──
        if has_eval:
            _progress("Eval-Daten transformieren")
            try:
                df_eval = self._read_files(file_paths=dp.eval_data_path, merge_only=True)
                # KGS8-Anreicherung auch für den externen Eval-Datensatz —
                # X_eval wird unten aus available_features gebaut und braucht
                # dieselben angespielten Spalten wie X (sonst Feature-Mismatch).
                if dp.kgs8_enrich or dp.plz_enrich:
                    df_eval = self._apply_geo_enrichment(df_eval, dp, label="Eval")
                # Datetime-Features nach dem Train-Plan — identische Spalten.
                if dp.datetime_features:
                    df_eval = self._engineer_datetime_features(df_eval, dp, label="Eval")
                # Gruppen-Überschneidung Train↔Eval prüfen: Gruppen-Folds schützen
                # nur die interne CV — liegt dieselbe Gruppe (z. B. Partner) in
                # Train- UND Eval-Daten, bleibt das ein Leakage-Kanal, den kein
                # Fold schließen kann. Laut warnen statt still evaluieren.
                if dp.group_column:
                    _gcol_e = str(dp.group_column).upper()
                    _gvals_tr = getattr(self, "_group_vals", None)
                    if _gcol_e in df_eval.columns and _gvals_tr:
                        _eval_g = df_eval[_gcol_e].dropna().astype(str)
                        _n_overlap = int(_eval_g.isin(set(map(str, _gvals_tr))).sum())
                        if _n_overlap > 0:
                            self._logger.warning(
                                "External Eval: %d von %d Eval-Zeilen gehören zu Gruppen ('%s'), "
                                "die AUCH in den Trainingsdaten vorkommen. Gruppen-Folds schützen nur "
                                "die interne CV — diese Überschneidung bleibt ein Leakage-Kanal und macht "
                                "die externe Evaluation optimistisch. Empfehlung: überschneidende Gruppen "
                                "aus den Eval-Dateien entfernen (oder Dedup über beide Datenquellen).",
                                _n_overlap, len(df_eval), _gcol_e,
                            )
                if dp.deduplicate and dp.deduplicate_id_column:
                    id_col = str(dp.deduplicate_id_column).upper()
                    if id_col in df_eval.columns:
                        df_eval = df_eval.drop_duplicates(subset=[id_col], keep="first").reset_index(drop=True)

                # Gleiche Feature-Extraktion wie Train (gleiche feature_dictionary)
                X_eval = df_eval[[c for c in available_features if c in df_eval.columns]].copy()
                if dp.score_as_feature and score_col and score_col in df_eval.columns:
                    X_eval[score_col] = df_eval[score_col]
                # Fehlende Spalten auffüllen (preproc.transform kümmert sich)
                if len(target_cols) == 1:
                    Y_eval = df_eval[target_cols[0]].to_numpy().ravel()
                else:
                    Y_eval = df_eval[target_cols].sum(axis=1).to_numpy().ravel()
                T_eval = df_eval[treat_col].to_numpy().ravel()
                S_eval = None
                if score_col and score_col in df_eval.columns:
                    S_eval = df_eval[score_col].to_numpy().ravel()

                if dp.binary_target:
                    Y_eval = (Y_eval > 0).astype(int)

                # Transform mit dem auf Train gefitteten Preprocessor
                Xp_eval = preproc.transform(X_eval)
                Xp_eval = reduce_mem_usage(Xp_eval)

                # Eval-Artefakte speichern
                Xp_eval.to_parquet(out_dir / "X_eval.parquet")
                _acols_ev = [c for c in (getattr(self, "_dt_analysis_cols", []) or []) if c in df_eval.columns]
                if _acols_ev and len(df_eval) == len(Xp_eval):
                    pd.DataFrame({c: df_eval[c].to_numpy() for c in _acols_ev}, index=Xp_eval.index).to_parquet(
                        out_dir / "analysis_columns_eval.parquet")
                    self._logger.info("analysis_columns_eval.parquet gespeichert (%d Zeilen, Spalten: %s).",
                                      len(df_eval), _acols_ev)
                pd.DataFrame({"T": T_eval}, index=Xp_eval.index).to_parquet(out_dir / "T_eval.parquet")
                pd.DataFrame({"Y": Y_eval}, index=Xp_eval.index).to_parquet(out_dir / "Y_eval.parquet")
                if S_eval is not None:
                    pd.DataFrame({"S": S_eval}, index=Xp_eval.index).to_parquet(out_dir / "S_eval.parquet")

                self._logger.info(
                    "Eval-Daten transformiert: %d Zeilen, %d Features (Train-Preprocessor angewendet).",
                    len(Xp_eval), Xp_eval.shape[1],
                )
            except Exception as e:
                self._logger.error("Eval-Daten-Transformation fehlgeschlagen: %s", e, exc_info=True)
                raise

        # Schema zusätzlich separat ablegen, damit Datenänderungen schon vor dem Laden des Pickles
        # sichtbar gemacht werden können.
        try:
            from rubin.utils.schema_utils import save_schema, Schema
            save_schema(Schema.from_dataframe(Xp, categorical_columns=categorical_columns), str(out_dir / "schema.json"))
        except Exception:
            pass

        # DataPrep-Konfiguration im Output-Verzeichnis speichern,
        # damit die Analyse-Pipeline sie bei Bedarf nach MLflow loggen kann.
        # categorical_columns wird mit der TATSÄCHLICHEN Liste nach Typ-Erkennung
        # überschrieben, nicht mit der ursprünglichen Config-Liste.
        try:
            import yaml as _yaml
            dp_cfg_dict = {"data_prep": dp.model_dump() if hasattr(dp, "model_dump") else dp.dict()}
            dp_cfg_dict["data_prep"]["categorical_columns"] = categorical_columns
            # Separates Weglogging der Use-Case-Ausschlüsse: eigene kleine
            # Datei (ein Name pro Zeile) — schneller optisch greifbar als die
            # YAML-Kopie und in Git zeilenweise diffbar. Für Retraining kann
            # die Liste 1:1 wieder als exclude_features übernommen werden.
            # KGS8-Anreicherungs-Ergebnis in die Config-Kopie: Report und
            # Nachvollziehbarkeit (welche Spalten, welche Trefferquote).
            _pinfo = getattr(self, "_plz_info", None)
            if _pinfo:
                dp_cfg_dict["data_prep"]["plz_info"] = dict(_pinfo)
            _ginfo = getattr(self, "_geo_info", None)
            if _ginfo:
                dp_cfg_dict["data_prep"]["geo_info"] = dict(_ginfo)
            _kinfo = getattr(self, "_kgs8_info", None)
            if _kinfo:
                dp_cfg_dict["data_prep"]["kgs8_info"] = dict(_kinfo)
            # Datetime-Extraktions-Ergebnis in die Config-Kopie (Report/Nachvollzug).
            _dtinfo = getattr(self, "_dt_info", None)
            if _dtinfo:
                dp_cfg_dict["data_prep"]["datetime_info"] = dict(_dtinfo)
            _applied = getattr(self, "_exclude_applied", None)
            if _applied is not None:
                # Wirkung dokumentieren (Eingabeliste steht als exclude_features
                # ohnehin in der Kopie; applied = real existierende Namen ohne
                # Tippfehler — Report-Kachel und mlflow nutzen dieselbe Quelle).
                dp_cfg_dict["data_prep"]["exclude_features_applied"] = list(_applied)
            if _applied:
                (out_dir / "exclude_features_used.txt").write_text(
                    "\n".join(_applied) + "\n", encoding="utf-8"
                )
            (out_dir / "dataprep_config.yml").write_text(
                _yaml.dump(dp_cfg_dict, default_flow_style=False, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
        except Exception:
            pass

        # Optional: MLflow-Logging der Artefakte
        if dp.log_to_mlflow:
            import mlflow

            artifact_files = [
                "encoding.obj",
                "missing_values.json",
                "X.parquet",
                "dtypes.json",
                "T.parquet",
                "Y.parquet",
                "preprocessor.pkl",
                "schema.json",
                "dataprep_config.yml",
            ]
            if S is not None:
                artifact_files.append("S.parquet")
            # TMES-Maske und Datei-Zuordnung mitloggen (falls erzeugt) — sonst ist
            # im Nachhinein nicht aus den Logs rekonstruierbar, welche Zeilen der
            # Evaluation dienten bzw. aus welcher Quelldatei sie stammen.
            for _extra in ("eval_mask.npy", "file_source.parquet", "row_provenance.parquet", "groups.parquet"):
                if (out_dir / _extra).exists():
                    artifact_files.append(_extra)
            if has_eval:
                artifact_files.extend(["X_eval.parquet", "T_eval.parquet", "Y_eval.parquet"])
                if (out_dir / "S_eval.parquet").exists():
                    artifact_files.append("S_eval.parquet")

            for fn in artifact_files:
                path = out_dir / fn
                if path.exists():
                    mlflow.log_artifact(str(path))

        print(f"[rubin] Step {total}/{total}: Fertig", flush=True)
        return DataPrepOutputs(X=Xp, T=T, Y=Y, S=S, preprocessor=preproc)
