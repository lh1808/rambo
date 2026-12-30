from __future__ import annotations

"""Orchestrierung der Analyse-Pipeline.
Die Analyse-Pipeline ist der zentrale Einstiegspunkt für Entwicklungs- und
Evaluationsläufe.
Aufgaben:
- Einlesen der vorbereiteten Input-Dateien (X/T/Y, optional S, eval_mask)
- optionale Feature-Filterung (Korrelation / Importance)
- optionales Base-Learner-Tuning (BLT) mit Optuna
- optionales Final-Model-Tuning (FMT) mit Nuisance-Caching
- optionales CausalForest-Tuning (CFT) mit setattr + refit_final
- Training der konfigurierten kausalen Learner + Cross-Predictions
  (inkl. Fold-Aligned Predictions für leakage-freies Surrogate-Training)
- RCT-Diagnose: Propensity-Skill prüfen, DummyClassifier für konstante Propensity
- Uplift-Metriken (Qini, AUUC, Uplift@k, Policy Value)
- DRTester-Plots (BLP, Calibration, Qini/TOC-CIs, Policy Values)
- Surrogate-Einzelbaum mit voller Evaluation (Fold-Aligned, alle Plots)
- Historischer Score-Vergleich (Score-Redistribution, Custom Qini)
- Logging nach MLflow, optional HTML-Report
- optional: synchroner Bundle-Export (Production-Artefakte)
Wichtig:
Die Production-Pipeline arbeitet ausschließlich auf Bundles.
Der Bundle-Export ist deshalb bewusst am Ende des Analyselaufs angesiedelt."""

from dataclasses import dataclass
import copy
import gc
import tempfile
import time
from typing import Any, Dict, Optional
import json
import logging
import os

import numpy as np
import pandas as pd

from rubin.artifacts import ArtifactBundler
from rubin.feature_selection import (
    compute_importances,
    select_features_by_importance,
    remove_highly_correlated_features,
)
from rubin.model_management import ModelEntry, choose_champion, write_registry, float_metrics
from rubin.model_registry import ModelContext, ModelRegistry, default_registry
from rubin.enrichment_replay import describe_plan as _describe_enrichment
from rubin.preprocessing import (
    build_simple_preprocessor_from_dataframe,
    FittedPreprocessor,
    restrict_fitted_preprocessor,
)
from rubin.settings import AnalysisConfig
from rubin.training import _predict_effect, train_and_crosspredict_bt_bo, is_multi_treatment, SurrogateTreeWrapper, SURROGATE_MODEL_NAME, get_fold_aligned_data, store_fold_aligned_data, fit_estimator
from rubin.utils.data_utils import reduce_mem_usage, available_cpu_count
from rubin.utils.io_utils import read_table
from rubin.utils.categorical_patch import patch_categorical_features
from rubin.tuning.base_learner import BaseLearnerTuner
from rubin.tuning.final_model import FinalModelTuner
from rubin.tuning.common import build_base_learner
from rubin.evaluation.uplift_metrics import auuc, policy_value, qini_coefficient, uplift_at_k, uplift_curve, mt_eval_summary
from rubin.evaluation.drtester_core import filter_tester_for_mask, fit_drtester_nuisance
from rubin.evaluation.evaluation_plots import (
    evaluate_cate_with_plots,
    generate_ate_barplot,
    generate_cate_distribution_plot,
    generate_uplift_plots,
)
from rubin.evaluation.score_plots import plot_custom_qini_curve, policy_value_comparison_plots
from rubin.reporting import ReportCollector, generate_html_report


@dataclass
class AnalysisResult:
    """Rückgabeobjekt der Analyse-Pipeline."""

    models: Dict[str, Any]
    predictions: Dict[str, pd.DataFrame]
    removed_features: Dict[str, Any]
    eval_summary: Dict[str, Dict[str, float]]


def _log_temp_artifact(mlflow, content_fn, filename: str) -> None:
    """Schreibt ein temporäres Artefakt, loggt es nach MLflow und räumt auf.

    Vermeidet Dateikonflikte bei parallelen Runs, indem ein temporäres
    Verzeichnis verwendet wird.

    Parameters
    ----------
    mlflow:
        Das MLflow-Modul.
    content_fn:
        Callable, das den vollständigen Dateipfad als Argument erhält und die
        Datei schreibt.
    filename:
        Gewünschter Dateiname im MLflow-Artefakt-Store.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, filename)
        content_fn(path)
        mlflow.log_artifact(path)


def _log_figure_fast(mlflow, fig, filename: str) -> None:
    """Rendert eine Matplotlib-Figure EINMAL und loggt sie nach MLflow.

    Cached die PNG-Bytes auf dem Figure-Objekt (fig._rubin_png_cache),
    damit fig_to_base64() im HTML-Report die Bytes wiederverwenden kann
    statt erneut savefig() aufzurufen. Bei großen Datensätzen spart das
    mehrere Sekunden pro Plot.

    Ersetzt mlflow.log_figure(), das intern nochmal savefig() aufruft."""
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    png_bytes = buf.read()
    buf.close()
    # Cache für fig_to_base64
    fig._rubin_png_cache = png_bytes
    # MLflow: Bytes direkt als Artefakt loggen
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, filename)
        with open(path, "wb") as f:
            f.write(png_bytes)
        mlflow.log_artifact(path)



def _log_ram(logger, label: str):
    """Loggt aktuelle RAM-Auslastung des Prozesses."""
    try:
        import psutil
        proc = psutil.Process()
        rss = proc.memory_info().rss / (1024 ** 3)
        total = psutil.virtual_memory().total / (1024 ** 3)
        pct = proc.memory_info().rss / psutil.virtual_memory().total * 100
        logger.info("RAM [%s]: %.1f GB RSS (%.0f%% von %.1f GB)", label, rss, pct, total)
        if pct > 80:
            logger.warning("RAM-Warnung [%s]: %.0f%% Auslastung — OOM-Risiko!", label, pct)
    except ImportError:
        pass  # psutil nicht verfügbar — still ignorieren
    except Exception:
        pass


class AnalysisPipeline:
    """Führt einen kompletten Analyselauf gemäß Konfiguration aus."""

    _logger = logging.getLogger("rubin.analysis")

    def __init__(self, cfg: AnalysisConfig, registry: Optional[ModelRegistry] = None) -> None:
        self.cfg = cfg
        self.registry = registry or default_registry()

    def _read_table(self, path: str, use_index: bool = True) -> pd.DataFrame:
        """Liest eine Tabelle aus CSV oder Parquet."""
        return read_table(path, use_index=use_index)

    def _load_inputs(self) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Lädt X, T, Y, optional S und optional eval_mask."""
        # Fail-fast mit erklärender Meldung statt nackter FileNotFoundError tief
        # im Parquet-Reader (realer Vorfall: frischer Checkout + analyze-quick
        # ohne Daten — die Meldung sagte nur "No such file", nicht was zu tun ist).
        import os as _os
        _fehlend = {
            lbl: str(p) for lbl, p in
            (("x_file", self.cfg.data_files.x_file),
             ("t_file", self.cfg.data_files.t_file),
             ("y_file", self.cfg.data_files.y_file))
            if p and not _os.path.exists(str(p))
        }
        if _fehlend:
            raise FileNotFoundError(
                f"Eingabedateien aus data_files nicht gefunden: {_fehlend}. "
                "Zuerst DataPrep ausführen (schreibt X/Y/T nach data_prep.output_path) "
                "oder die data_files-Pfade in der Config anpassen. "
                "Für den Quickstart-Smoke-Test: einmalig 'pixi run demo-data' "
                "(erzeugt synthetische Daten unter data/processed/)."
            )
        X = self._read_table(self.cfg.data_files.x_file)
        # NaN in kategorischen (category-/object-)Spalten → explizite Kategorie
        # "fehlend": CatBoost akzeptiert keine None/NaN in cat_features (Crash
        # im categorical_patch beim Pool-Aufbau). Der x_file-Pfad umgeht die
        # DataPrep-Stufe, daher hier direkt nach dem Laden absichern.
        from rubin.utils.data_utils import decode_bytes_categories, fill_missing_categories
        decode_bytes_categories(X, logger=self._logger)
        fill_missing_categories(X, logger=self._logger)
        T_df = self._read_table(self.cfg.data_files.t_file)
        Y_df = self._read_table(self.cfg.data_files.y_file)
        T = T_df["T"].to_numpy()
        Y = Y_df["Y"].to_numpy()

        S: Optional[np.ndarray] = None
        S_df: Optional[pd.DataFrame] = None
        if self.cfg.data_files.s_file:
            try:
                S_df = self._read_table(self.cfg.data_files.s_file)
                col = self._pick_score_column(S_df, self.cfg.historical_score.column, self._logger)
                if col is None:
                    S_df = None
                else:
                    S = S_df[col].to_numpy(dtype=float)
                    n_nan = int(np.isnan(S).sum())
                    if n_nan > 0:
                        self._logger.info("Historischer Score: %d NaN-Werte durch 0 ersetzt.", n_nan)
                        S = np.nan_to_num(S, nan=0.0, posinf=0.0, neginf=0.0)
            except FileNotFoundError:
                S = None

        # ── Eval-Maske laden (Train Many, Evaluate Some) ──
        # Wird VOR df_frac geladen, damit sie mit-subsampled wird.
        eval_mask: Optional[np.ndarray] = None
        _mask_cfg = self.cfg.data_files.eval_mask_file
        if _mask_cfg:
            # Normalisiere zu Liste — die Config erlaubt Skalar ODER Liste (Union-Typ
            # in settings.py; die UI emittiert bei einer Datei die Skalar-Form).
            _mask_files = [_mask_cfg] if isinstance(_mask_cfg, str) else list(_mask_cfg)
            _mask_files = [f for f in _mask_files if f and f.strip()]
            if _mask_files:
                try:
                    combined = np.zeros(len(X), dtype=bool)
                    _loaded = 0
                    for _mf in _mask_files:
                        _raw = np.load(_mf).astype(bool)
                        if len(_raw) == len(X):
                            combined |= _raw
                            _loaded += 1
                        else:
                            self._logger.warning(
                                "eval_mask '%s': Länge (%d) passt nicht zu X (%d) — übersprungen.",
                                _mf, len(_raw), len(X),
                            )
                    if _loaded > 0:
                        eval_mask = combined
                        self._logger.info(
                            "TMES: %d Masken geladen (%d/%d Zeilen für Evaluation).",
                            _loaded, int(combined.sum()), len(X),
                        )
                except Exception:
                    self._logger.warning("eval_mask konnte nicht geladen werden.", exc_info=True)

        # ── Gruppen laden (Gruppen-CV gegen Zwillings-Leakage) ──
        # Explizit via data_files.groups_file, sonst Auto-Erkennung:
        # groups.parquet neben x_file (DataPrep schreibt sie dort, wenn
        # data_prep.group_column gesetzt ist).
        self._groups = None
        _groups_path = self.cfg.data_files.groups_file
        _groups_auto = False
        if not _groups_path:
            from pathlib import Path as _GP
            _gcand = _GP(str(self.cfg.data_files.x_file)).parent / "groups.parquet"
            if _gcand.exists():
                _groups_path = str(_gcand)
                _groups_auto = True
        if _groups_path:
            try:
                _gdf = pd.read_parquet(_groups_path)
                _gc = "group" if "group" in _gdf.columns else str(_gdf.columns[0])
                _gser = _gdf[_gc].astype(str)
                if len(_gser) != len(X):
                    self._logger.warning(
                        "groups '%s': Länge (%d) passt nicht zu X (%d) — Gruppen-CV wird ignoriert.",
                        _groups_path, len(_gser), len(X),
                    )
                else:
                    self._groups = _gser.to_numpy()
                    self._groups_source = (str(_groups_path), bool(_groups_auto))
                    _ng = int(_gser.nunique())
                    _gsizes = _gser.value_counts()
                    _n_multi = int(_gsizes[_gsizes > 1].sum())
                    self._logger.info(
                        "Gruppen-CV aktiv (%s%s): %d Zeilen, %d Gruppen — %d Zeilen in Mehrfach-Gruppen "
                        "(max. Gruppengröße %d). Alle Zeilen einer Gruppe bleiben im selben Fold "
                        "(alle CV-, Tuning- und Cross-Fitting-Splits dieses Laufs; Details im Report).",
                        _groups_path, " · auto-erkannt" if _groups_auto else "",
                        len(_gser), _ng, _n_multi, int(_gsizes.max()),
                    )
                    if _ng == len(_gser):
                        self._logger.info(
                            "Hinweis: Jede Zeile hat ihre eigene Gruppe — Gruppen-CV verhält sich "
                            "dann wie zeilenweise CV (kein Schaden, aber auch kein Effekt)."
                        )
                    # Dominanz-Check: Eine Riesengruppe (z. B. NaN-IDs, die beim
                    # Stringifizieren zu EINER Gruppe "nan"/"None" verschmelzen)
                    # ist zwar kein Leakage, macht die Folds aber unbalanciert
                    # und deutet auf einen Datenfehler in der Gruppen-Datei hin.
                    _dom = _gsizes.idxmax()
                    _dom_n = int(_gsizes.max())
                    if _dom_n > max(50, int(0.05 * len(_gser))):
                        self._logger.warning(
                            "Gruppen-CV: Die größte Gruppe '%s' umfasst %d von %d Zeilen (%.1f%%). "
                            "Das ist für echte Einheiten-Gruppen ungewöhnlich — typische Ursache sind "
                            "fehlende Gruppen-IDs, die zu EINER Pseudo-Gruppe verschmolzen wurden "
                            "(z. B. 'nan'/'None'). DataPrep (group_column) behandelt NaN-IDs korrekt "
                            "als Einzel-Gruppen; bei eigener groups-Datei bitte NaN-Zeilen eindeutig "
                            "benennen. Eine Riesengruppe erzeugt kein Leakage, aber stark "
                            "unbalancierte Folds.",
                            str(_dom)[:40], _dom_n, len(_gser), _dom_n / len(_gser) * 100,
                        )
            except Exception:
                self._logger.warning("groups '%s' konnten nicht geladen werden.", _groups_path, exc_info=True)

        if self.cfg.data_processing.df_frac:
            X = X.sample(frac=float(self.cfg.data_processing.df_frac), random_state=self.cfg.constants.random_seed)
            idx = X.index
            T = T_df["T"].loc[idx].to_numpy()
            Y = Y_df["Y"].loc[idx].to_numpy()
            if S is not None and S_df is not None:
                try:
                    col = self._pick_score_column(S_df, self.cfg.historical_score.column, self._logger) or self.cfg.historical_score.column
                    S = S_df[col].loc[idx].to_numpy(dtype=float)
                    S = np.nan_to_num(S, nan=0.0, posinf=0.0, neginf=0.0)
                except Exception:
                    self._logger.warning("Historischer Score konnte nicht geladen werden (Spalte '%s').", self.cfg.historical_score.column, exc_info=True)
                    S = None
            _t_arr = np.asarray(T)
            _y_arr = np.asarray(Y)
            _n_treat = int((_t_arr > 0).sum())
            _n_ctrl = int((_t_arr == 0).sum())
            _y_pos_pct = float((_y_arr > 0).mean()) * 100
            self._logger.info(
                "Daten: %s Zeilen, %d Features | T: %d Control (%.1f%%), %d Treatment (%.1f%%) | Y: %.1f%% positiv",
                f"{len(X):,}", X.shape[1],
                _n_ctrl, _n_ctrl / len(X) * 100, _n_treat, _n_treat / len(X) * 100,
                _y_pos_pct,
            )
            if S is not None:
                self._logger.info("Historischer Score (S): vorhanden (%d Werte)", len(S))

            if eval_mask is not None:
                # eval_mask ist ein numpy-Array → braucht positionelle Indizes.
                # X.index nach sample() enthält Label-Indizes, die bei RangeIndex
                # identisch mit Positionen sind. Für Sicherheit bei nicht-0-basiertem
                # Index: iloc-Positionen über get_indexer berechnen.
                try:
                    positions = T_df.index.get_indexer(idx)
                    eval_mask = eval_mask[positions]
                except Exception:
                    eval_mask = eval_mask[idx.to_numpy()]

            if getattr(self, "_groups", None) is not None:
                try:
                    _gpos = T_df.index.get_indexer(idx)
                    self._groups = self._groups[_gpos]
                except Exception:
                    self._groups = self._groups[idx.to_numpy()]

        if self.cfg.data_files.dtypes_file:
            try:
                with open(self.cfg.data_files.dtypes_file, "r", encoding="utf-8") as f:
                    dtypes = json.load(f)
                _n_applied = 0
                _n_cat = 0
                for c, dt in dtypes.items():
                    if c in X.columns:
                        try:
                            X[c] = X[c].astype(dt)
                            _n_applied += 1
                            if dt == "category":
                                _n_cat += 1
                        except Exception:
                            self._logger.debug("dtype-Cast für Spalte '%s' → '%s' fehlgeschlagen.", c, dt)
                if _n_applied:
                    self._logger.info(
                        "dtypes.json geladen: %d Spalten-Dtypes angewendet (%d kategorial).",
                        _n_applied, _n_cat,
                    )
            except FileNotFoundError:
                pass
        else:
            # Auto-Erkennung: dtypes.json neben X-Datei suchen (DataPrep-Output)
            from pathlib import Path
            _x_path = Path(self.cfg.data_files.x_file)
            _auto_dtypes = _x_path.parent / "dtypes.json"
            if _auto_dtypes.exists():
                try:
                    with open(_auto_dtypes, "r", encoding="utf-8") as f:
                        dtypes = json.load(f)
                    _n_restored = 0
                    _n_cat = 0
                    for c, dt in dtypes.items():
                        if c in X.columns and str(X[c].dtype) != dt:
                            try:
                                X[c] = X[c].astype(dt)
                                _n_restored += 1
                                if dt == "category":
                                    _n_cat += 1
                            except Exception:
                                self._logger.debug("dtype-Cast für Spalte '%s' → '%s' fehlgeschlagen (auto-detect).", c, dt)
                    if _n_restored:
                        self._logger.info(
                            "dtypes.json auto-erkannt (%s): %d Spalten-Dtypes wiederhergestellt (%d kategorial).",
                            _auto_dtypes, _n_restored, _n_cat,
                        )
                except Exception:
                    self._logger.debug("Auto-Erkennung dtypes.json fehlgeschlagen.", exc_info=True)

        # Memory-Reduktion: Datentypen downcasten (float64→float32, int64→int32 etc.)
        if getattr(self.cfg.data_processing, "reduce_memory", True):
            n_before = X.memory_usage(deep=True).sum()
            X = reduce_mem_usage(X)
            n_after = X.memory_usage(deep=True).sum()
            self._logger.info(
                "Memory-Reduktion: %.1f MB → %.1f MB (%.0f%% gespart).",
                n_before / 1e6, n_after / 1e6, (1 - n_after / max(n_before, 1)) * 100,
            )

        # Kategorische Spalten werden über zwei Quellen als category-Dtype markiert:
        #   1. dtypes.json (von DataPrep → enthält "category" wenn korrekt erzeugt)
        #   2. Parquet-Metadaten (preserven category-Dtype automatisch)
        # Beide werden oben bei dtypes-Anwendung / Parquet-Load abgedeckt.

        self._logger.info(
            "Daten geladen: X=%s, T=%s (unique=%s), Y=%s (unique=%s), S=%s",
            X.shape, T.shape, np.unique(T).tolist(), Y.shape, np.unique(Y).tolist(),
            S.shape if S is not None else "None",
        )

        # Fail-fast: Treatment-Arme gegen treatment.type validieren.
        # Ohne diesen Check fällt z. B. ein nicht gegriffenes treatment_replacement
        # (T=[0,1,2] statt [0,1]) erst tief in Tuning/Training als EconML-Fehler
        # bzw. Serie gescheiterter Optuna-Trials auf.
        self._validate_treatment_arms(T, context="Trainingsdaten (t_file)")

        # Defensiv: Index zurücksetzen, damit X.iloc[i] ↔ T[i] ↔ Y[i] ↔ S[i]
        # garantiert position-konsistent sind (nach sample wäre X.index nicht-konsekutiv).
        X = X.reset_index(drop=True)

        # ── Alignment-Assertion: X/T/Y/S müssen gleich lang sein ──
        n = len(X)
        assert len(T) == n, f"T-Länge ({len(T)}) ≠ X-Länge ({n}). Prüfe ob x_file und t_file zusammenpassen."
        assert len(Y) == n, f"Y-Länge ({len(Y)}) ≠ X-Länge ({n}). Prüfe ob x_file und y_file zusammenpassen."
        if S is not None:
            if len(S) != n:
                self._logger.warning(
                    "Historischer Score: S-Länge (%d) ≠ X-Länge (%d). "
                    "Vermutlich stammt s_file aus einem anderen DataPrep-Lauf "
                    "(z.B. vor balance_treatments). Score wird ignoriert.",
                    len(S), n,
                )
                S = None
        if eval_mask is not None:
            if len(eval_mask) != n:
                self._logger.warning(
                    "eval_mask-Länge (%d) ≠ X-Länge (%d) nach Subsampling — Maske wird ignoriert.",
                    len(eval_mask), n,
                )
                eval_mask = None

        if eval_mask is not None:
            self._logger.info(
                "Eval-Maske: %d von %d Zeilen für Evaluation (Train Many, Evaluate Some).",
                int(eval_mask.sum()), len(eval_mask),
            )

        return X, T, Y, S, eval_mask

    @staticmethod
    def _pick_score_column(S_df, wanted: str, logger) -> "Optional[str]":
        """Spalte des historischen Scores wählen. DataPrep schreibt S.parquet
        IMMER mit Spalte "S" — wenn der konfigurierte Name fehlt, die Datei
        aber genau eine Spalte hat, wird diese mit Info-Log verwendet statt
        den Vergleich still zu verlieren (realer Vorfall: historischer
        Vergleich fehlte im Report, weil als column der Original-Spaltenname
        der Rohdaten eingetragen war)."""
        if wanted in S_df.columns:
            return wanted
        if len(S_df.columns) == 1:
            only = str(S_df.columns[0])
            logger.info(
                "Historischer Score: Spalte '%s' nicht gefunden — nutze die einzige Spalte '%s' der s_file.",
                wanted, only,
            )
            return only
        logger.warning(
            "Historischer Score: Spalte '%s' nicht in s_file gefunden. "
            "Verfügbare Spalten: %s. Score wird ignoriert — der historische "
            "Vergleich fehlt dadurch im Report.",
            wanted, list(S_df.columns)[:10],
        )
        return None

    def _log_propensity_drivers(self, X: "pd.DataFrame", T: "np.ndarray", x_file: str = "", mlflow_module=None) -> dict:
        """Diagnose bei angeschlagener RCT-Prüfung: WELCHE Features sagen das
        Treatment vorher (Top-10 Gain-Importances eines schnellen LGBM-Klassifikators
        auf einem Holdout) und wie verteilen sich die Treatment-Raten je Quelldatei
        (falls file_source.parquet existiert). Trennt die zwei typischen Ursachen:
        gepoolte Experimente mit unterschiedlichen Raten (→ balance_treatments,
        RCT je Welle bleibt gültig) vs. echte Selektion / Post-Treatment-Features
        (→ Features prüfen oder study_type=observational)."""
        import os
        result: dict = {"top_features": [], "auc": None, "rates_per_file": {}}
        try:
            from lightgbm import LGBMClassifier
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import roc_auc_score
            _n = len(X)
            _idx = np.random.default_rng(0).choice(_n, size=min(_n, 150_000), replace=False)
            Xs, Ts = X.iloc[_idx], np.asarray(T).astype(int)[_idx]
            _g_pd = getattr(self, "_groups", None)
            if _g_pd is not None and len(_g_pd) == _n:
                # Gruppen-Holdout: Zwillinge derselben Gruppe würden die
                # Propensity-AUC künstlich aufblasen (Wiedererkennung ≠ Selektion).
                from sklearn.model_selection import GroupShuffleSplit
                _gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
                _tr_i, _va_i = next(_gss.split(Xs, Ts, groups=_g_pd[_idx]))
                X_tr, X_va, t_tr, t_va = Xs.iloc[_tr_i], Xs.iloc[_va_i], Ts[_tr_i], Ts[_va_i]
            else:
                X_tr, X_va, t_tr, t_va = train_test_split(Xs, Ts, test_size=0.25, random_state=0, stratify=Ts)
            clf = LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31,
                                 n_jobs=4, random_state=0, verbosity=-1)
            clf.fit(X_tr, t_tr)
            proba = clf.predict_proba(X_va)
            if proba.shape[1] == 2:
                result["auc"] = float(roc_auc_score(t_va, proba[:, 1]))
            else:
                result["auc"] = float(roc_auc_score(t_va, proba, multi_class="ovr"))
            imp = clf.booster_.feature_importance(importance_type="gain")
            total = float(imp.sum()) or 1.0
            order = np.argsort(imp)[::-1][:10]
            result["top_features"] = [(str(X.columns[i]), float(imp[i] / total)) for i in order if imp[i] > 0]
            self._logger.warning(
                "RCT-Diagnose: Treiber der Treatment-Vorhersage (Holdout-AUC %.3f) — Top-Features (Gain-Anteil): %s. "
                "Post-Treatment- oder Selektions-Features hier prüfen.",
                result["auc"], ", ".join(f"{n}={v:.0%}" for n, v in result["top_features"]),
            )
        except Exception:
            self._logger.info("RCT-Diagnose: Treiber-Analyse nicht möglich.", exc_info=True)
        try:
            _fs_path = os.path.join(os.path.dirname(str(x_file)) or ".", "file_source.parquet")
            if os.path.exists(_fs_path):
                fs = pd.read_parquet(_fs_path)["file_source"].astype(str).to_numpy()
                if len(fs) == len(T):
                    _t = np.asarray(T).astype(int)
                    rates = {f: float(_t[fs == f].mean()) for f in sorted(set(fs))}
                    result["rates_per_file"] = rates
                    _spread = (max(rates.values()) - min(rates.values())) if rates else 0.0
                    self._logger.warning(
                        "RCT-Diagnose: Treatment-Raten je Quelldatei: %s (Spannweite %.1f pp). "
                        "Stark unterschiedliche Raten deuten auf GEPOOLTE Experimente als Ursache "
                        "(T wird aus perioden-korrelierten Features vorhersagbar) — dann hilft "
                        "data_prep.balance_treatments, und das RCT je Welle bleibt gültig. "
                        "Ähnliche Raten bei trotzdem hohem Skill deuten auf Selektion INNERHALB "
                        "der Kampagne oder Post-Treatment-Features → study_type=observational erwägen.",
                        {k: round(v, 3) for k, v in rates.items()}, _spread * 100,
                    )
        except Exception:
            self._logger.info("RCT-Diagnose: Raten je Datei nicht ermittelbar.", exc_info=True)
        # Nach MLflow: AUC als Metrik, Kurzfassung als Param, Details als JSON-Artefakt —
        # damit die Diagnose AM RUN hängt und nicht nur im Job-Log vergraben ist.
        if mlflow_module is not None:
            try:
                if result["auc"] is not None:
                    mlflow_module.log_metric("rct_propensity_auc", float(result["auc"]))
                if result["top_features"]:
                    _short = ", ".join(f"{n}={v:.0%}" for n, v in result["top_features"][:5])
                    mlflow_module.log_param("rct_propensity_top_treiber", _short[:490])
                mlflow_module.log_dict(
                    {"auc": result["auc"],
                     "top_features": [{"feature": n, "gain_anteil": round(v, 4)} for n, v in result["top_features"]],
                     "treatment_raten_je_datei": {k: round(v, 4) for k, v in result["rates_per_file"].items()}},
                    "rct_propensity_diagnose.json",
                )
            except Exception:
                self._logger.info("RCT-Diagnose: MLflow-Logging der Treiber fehlgeschlagen.", exc_info=True)
        return result

    def _validate_treatment_arms(self, T: np.ndarray, context: str = "Trainingsdaten") -> None:
        """Fail-fast-Validierung der Treatment-Arme gegen ``treatment.type``.

        Wirft einen klaren ``ValueError`` direkt nach dem Datenladen, statt
        die Inkonsistenz erst tief in Tuning/Training auffallen zu lassen
        (EconML: „binary categorical treatment only"; uplift_metrics:
        „t muss binär (0/1) sein"; reihenweise gescheiterte Optuna-Trials).

        Regeln:
        - binary: exakt die Werte {0, 1} (EconML + Qini/AUUC setzen 0/1 voraus).
        - multi:  Referenzgruppe 0 muss vorhanden sein (reference_group=0 ist
          aktuell die einzige unterstützte Konfiguration, siehe settings.py);
          nicht-konsekutive Arme (z. B. [0, 1, 3]) werden nur gewarnt.
        """
        uniques = sorted(np.unique(np.asarray(T)).tolist())
        t_type = (self.cfg.treatment.type or "binary").lower()

        if t_type == "binary":
            if uniques != [0, 1]:
                raise ValueError(
                    f"treatment.type='binary', aber {context} enthalten die "
                    f"Treatment-Werte {uniques} (erwartet: [0, 1]). "
                    f"Häufigste Ursache: das treatment_replacement-Mapping in der "
                    f"Datenvorbereitung hat nicht (vollständig) gegriffen oder ist "
                    f"nicht konfiguriert. Alternativ treatment.type='multi' setzen, "
                    f"falls bewusst mehrere Treatment-Arme analysiert werden sollen."
                )
        else:  # "multi"
            if 0 not in uniques:
                raise ValueError(
                    f"treatment.type='multi', aber {context} enthalten keine "
                    f"Referenzgruppe 0 (Control). Gefundene Werte: {uniques}. "
                    f"Aktuell wird nur reference_group=0 unterstützt — bitte das "
                    f"treatment_replacement-Mapping so wählen, dass Control auf 0 abbildet."
                )
            expected = list(range(len(uniques)))
            if uniques != expected:
                self._logger.warning(
                    "Multi-Treatment: Arme %s sind nicht konsekutiv (erwartet %s). "
                    "Per-Arm-Metriken (qini_T1, ...) und Reports nummerieren nach "
                    "Arm-Wert — Lücken können zu verwirrenden Bezeichnungen führen.",
                    uniques, expected,
                )

    # ------------------------------------------------------------------
    # Submethoden für die einzelnen Pipeline-Schritte
    # ------------------------------------------------------------------

    def _run_feature_selection(self, cfg, X, T, Y, mlflow):
        """Feature-Selektion: Korrelationsfilter (importance-gesteuert) → Importance-Threshold.

        Reihenfolge:
        1. Importances auf ALLEN Features berechnen
        2. Korrelationsfilter: bei korrelierten Paaren das weniger wichtige entfernen
        3. Importance-Threshold (Top-X%): auf den verbleibenden Features
        
        Vorteile gegenüber der umgekehrten Reihenfolge:
        - Korrelierte Features splitten die Importance → beide könnten unter den Threshold fallen
        - Durch vorherige Korrelationsentfernung konzentriert sich die Importance auf ein Feature
        - Der Korrelationsfilter nutzt die Importances, um das wichtigere Feature zu behalten
        """
        removed: Dict[str, Any] = {}
        fs = cfg.feature_selection

        # Schutzliste (feature_selection.always_keep) case-insensitiv auf die
        # tatsächlichen Spalten auflösen; unbekannte Namen laut benennen.
        _ak_cfg = [str(c) for c in (getattr(fs, "always_keep", None) or []) if str(c).strip()]
        _col_by_upper = {str(c).upper(): c for c in X.columns}
        always_keep_resolved = []
        _ak_missing = []
        for _name in _ak_cfg:
            _hit = _col_by_upper.get(_name.upper())
            (always_keep_resolved.append(_hit) if _hit is not None else _ak_missing.append(_name))
        if _ak_missing:
            self._logger.warning(
                "feature_selection.always_keep: %d Name(n) nicht in den Features gefunden "
                "und ignoriert: %s (Tippfehler? Spalten sind nach DataPrep UPPERCASE).",
                len(_ak_missing), _ak_missing,
            )
        if always_keep_resolved:
            self._logger.info(
                "Feature-Selektion: %d Feature(s) geschützt (always_keep) — werden weder vom "
                "Korrelationsfilter noch vom Budget entfernt: %s",
                len(always_keep_resolved), always_keep_resolved,
            )
            try:
                mlflow.log_param("feature_selection_always_keep", ",".join(map(str, always_keep_resolved))[:450])
            except Exception:
                pass

        # 1. Importances auf ALLEN Features berechnen
        importances = {}
        effective_methods = [m for m in fs.methods if m != "none"]
        if fs.enabled and effective_methods:
            importances = compute_importances(
                methods=effective_methods, X=X, T=T, Y=Y,
                seed=cfg.constants.random_seed,
                n_jobs=1 if cfg.constants.parallel_level <= 1 else -1,
                parallel_methods=cfg.constants.parallel_level >= 3,
            )

            # Importances als Artefakte speichern (vor Filterung, auf allen Features)
            if importances:
                mlflow.log_param("feature_selection_methods", ",".join(effective_methods))
                mlflow.log_param("feature_selection_max_features", fs.max_features)
                for method_name, imp in importances.items():
                    def _write_imp(p, _imp=imp, _method=method_name):
                        df = _imp.rename_axis("feature").reset_index()
                        df.columns = ["feature", _method]
                        df.to_csv(p, index=False)
                    _log_temp_artifact(mlflow, _write_imp, f"feature_importance_{method_name}.csv")

        # 2. Korrelationsfilter (importance-gesteuert)
        absorbed_by: Dict[str, str] = {}
        if fs.enabled and float(fs.correlation_threshold) > 0:
            X, removed_corr, absorbed_by = remove_highly_correlated_features(
                X, correlation_threshold=fs.correlation_threshold,
                correlation_methods=["pearson", "spearman"],
                importances=importances if importances else None,
                protected=always_keep_resolved,
            )
            removed["high_correlation"] = removed_corr
            mlflow.log_metric("features_removed_correlation", len(removed_corr))
            mlflow.log_param("feature_selection_corr_threshold", fs.correlation_threshold)

            def _write_corr(p):
                with open(p, "w", encoding="utf-8") as fh:
                    json.dump(removed_corr, fh, ensure_ascii=False, indent=2)

            _log_temp_artifact(mlflow, _write_corr, "removed_features_corr.json")

            # Importance-Umverteilung: entferntes Feature → überlebendem Partner dazuaddieren.
            # Dadurch wird das Importance-Splitting bei korrelierten Features korrigiert.
            if absorbed_by and importances:
                for method_name, imp in importances.items():
                    for dropped, keeper in absorbed_by.items():
                        if dropped in imp.index and keeper in imp.index:
                            imp[keeper] = imp[keeper] + imp[dropped]
                n_redistributed = len([d for d in absorbed_by if any(d in imp.index for imp in importances.values())])
                if n_redistributed:
                    self._logger.info(
                        "Importance-Umverteilung: %d entfernte Features → Importance auf Partner übertragen.",
                        n_redistributed,
                    )
        else:
            removed["high_correlation"] = []

        # 3. Importance-Threshold (Top-X%) auf verbleibenden Features
        if fs.enabled and effective_methods and importances:
            X, removed_imp, top_per_method = select_features_by_importance(
                X, importances,
                max_features=fs.max_features,
                always_keep=always_keep_resolved,
            )
            removed["importance"] = removed_imp

            mlflow.log_metric("features_after_importance", len(X.columns))
            mlflow.log_metric("features_removed_importance", len(removed_imp))
            for method_name, top_features in top_per_method.items():
                mlflow.log_metric(f"features_top_{method_name}", len(top_features))

            def _write_removed(p):
                with open(p, "w", encoding="utf-8") as fh:
                    json.dump(removed_imp, fh, ensure_ascii=False, indent=2)
            _log_temp_artifact(mlflow, _write_removed, "removed_features_imp.json")

        # Summary logging
        n_imp = len(removed.get("importance", []))
        n_corr = len(removed.get("high_correlation", []))
        if n_imp or n_corr:
            self._logger.info(
                "Feature-Selektion gesamt: %d → %d Features (Korrelation: −%d, Importance: −%d)",
                X.shape[1] + n_imp + n_corr, X.shape[1], n_corr, n_imp,
            )

        # Finale ausgewählte Feature-Menge wegloggen (Namen + Datentyp nach abgeschlossener
        # Reduktion), sobald überhaupt ein Reduktionsschritt lief (Importance-Selektion oder
        # Korrelationsfilter).
        if fs.enabled and (importances or n_corr):
            selected = [(str(c), str(X[c].dtype)) for c in X.columns]
            self._logger.info(
                "Feature-Selektion: %d ausgewählte Features nach Reduktion: %s",
                len(selected), ", ".join(f"{name} ({dt})" for name, dt in selected),
            )

            def _write_selected(p):
                with open(p, "w", encoding="utf-8") as fh:
                    json.dump(
                        [{"feature": name, "dtype": dt} for name, dt in selected],
                        fh, ensure_ascii=False, indent=2,
                    )
            _log_temp_artifact(mlflow, _write_selected, "selected_features.json")

        return X, removed

    def _run_tuning(self, cfg, X, T, Y, mlflow, _progress_cb=None):
        """Base-Learner-Tuning (BLT), Final-Model-Tuning (FMT), CausalForest-Tuning (CFT).

        Bei RCT: BLT Propensity-Diagnose (Skill ≈ 0 bestätigt Randomisierung).
        Gibt tuned_params_by_model zurück (Dict: model_name → role → params)."""
        tuned_params_by_model: Dict[str, Dict[str, Dict[str, Any]]] = {}
        # Referenzen auf Methoden-Ebene, damit das Params-JSON am ENDE der Methode
        # (nach BLT UND FMT) geschrieben werden kann — sonst fehlen die FMT-Params
        # für model_final (inkl. _learner_type im "both"-Modus) im Artefakt.
        _blt_tuner = None
        _fmt_tuner = None

        if cfg.tuning.enabled:
            tuner = BaseLearnerTuner(cfg)
            _blt_tuner = tuner
            self._logger.info(
                "Starte Tuning: X=%s, Y=%s (unique=%s), T=%s (unique=%s)",
                X.shape, Y.shape, np.unique(Y).tolist(), T.shape, np.unique(T).tolist(),
            )
            tuned_params_by_model = tuner.tune_all(cfg.models.models_to_train, X=X, Y=Y, T=T, groups=getattr(self, "_groups", None))

            # Logger: Zusammenfassung
            n_tasks = len(tuner.best_scores)
            self._logger.info(
                "Base-Learner-Tuning: %d Tasks abgeschlossen.",
                n_tasks,
            )
            for _tk, _tv in sorted(tuner.best_scores.items()):
                _sk = tuner.skill_scores.get(_tk, 0.0)
                self._logger.info("  %-40s best=%.6g  skill=%.4f", _tk, _tv, _sk)

            # RCT-Diagnose: Propensity-Skill prüfen.
            # Bei echtem RCT sollte kein Propensity-Modell besser als Zufall sein (Skill ≈ 0).
            # Training nutzt dann DummyClassifier(strategy="prior") für P(T|X) = const.
            _is_rct_check = getattr(cfg, "study_type", "rct") == "rct"
            if _is_rct_check:
                _prop_skills = {k: v for k, v in tuner.skill_scores.items() if "propensity" in k}
                _max_prop_skill = max(_prop_skills.values()) if _prop_skills else 0.0
                if _max_prop_skill > 0.01:
                    self._logger.warning(
                        "RCT-Diagnose: Propensity-Skill = %.4f > 0.01. "
                        "Das Propensity-Modell kann Treatment besser als Zufall vorhersagen — "
                        "die Daten sind möglicherweise NICHT randomisiert. "
                        "Prüfe die Treatment-Zuweisung. Training verwendet trotzdem konstante "
                        "Propensity (DummyClassifier), wie für RCT konfiguriert.",
                        _max_prop_skill,
                    )
                    self._log_propensity_drivers(X, T, x_file=str(getattr(cfg.data_files, "x_file", "")), mlflow_module=mlflow)
                else:
                    # Konstante Propensity = Klassen-Prior-Vektor (DummyClassifier
                    # strategy="prior"). Binär entspricht das mean(T); bei
                    # Multi-Treatment werden die Prior-Anteile pro Arm geloggt —
                    # mean(T) wäre dort keine Wahrscheinlichkeit.
                    _t_int = np.asarray(T).astype(int)
                    _arms, _counts = np.unique(_t_int, return_counts=True)
                    if len(_arms) > 2:
                        _priors = ", ".join(f"P(T={a})={c/len(_t_int):.3f}" for a, c in zip(_arms, _counts))
                        self._logger.info(
                            "RCT-Diagnose bestätigt: Propensity-Skill = %.4f ≈ 0. "
                            "Training verwendet konstante Propensity (Klassen-Priors: %s).",
                            _max_prop_skill, _priors,
                        )
                    else:
                        self._logger.info(
                            "RCT-Diagnose bestätigt: Propensity-Skill = %.4f ≈ 0. "
                            "Training verwendet konstante Propensity P(T|X) = mean(T) = %.3f.",
                            _max_prop_skill, float(np.mean(T)),
                        )

            # Modellgüte der Base-Learner-Tuning-Tasks loggen
            for task_key, score in tuner.best_scores.items():
                mlflow.log_metric(f"tuning_best__{task_key}", score)
                if task_key in tuner.skill_scores:
                    mlflow.log_metric(f"tuning_skill__{task_key}", tuner.skill_scores[task_key])
            mlflow.log_param("blt__n_trials", cfg.tuning.n_trials)
            # Wellen-Plan festhalten: Nach dem Parallelitäts-Cap ist DIES die
            # Größe, die Läufe vergleichbar macht (62 vs. 8 parallele Trials
            # erklärt Qualitätsunterschiede bei identischer Config).
            from rubin.tuning.base_learner import compute_tuning_n_jobs
            from rubin.utils.data_utils import available_cpu_count
            _blt_pj = compute_tuning_n_jobs(cfg.constants.parallel_level, available_cpu_count(), 4,
                                            str(getattr(cfg.base_learner, "type", "lgbm") or "lgbm"))
            mlflow.log_param("blt__parallel_trials", _blt_pj)
            mlflow.log_param("blt__waves", max(1, -(-cfg.tuning.n_trials // _blt_pj)))
            mlflow.log_param("blt__cv_splits", cfg.tuning.cv_splits)
            mlflow.log_param("blt__metric", "log_loss (Klassifikation) / neg_mse (Regression)")
            mlflow.log_param("blt__skill_metric", "Skill Score (Klassifikation) / R² (Regression)")
            mlflow.log_param("blt__single_fold", getattr(cfg.tuning, "single_fold", False))
            if cfg.tuning.models is not None:
                mlflow.log_param("blt__models", ", ".join(cfg.tuning.models))

            # Kurzform: gut sichtbare Top-Level-Metriken pro Modell+Rolle
            for model_name, roles_dict in tuned_params_by_model.items():
                for role in roles_dict:
                    if role == "default":
                        continue
                    # Task-Key rekonstruieren und Score zuordnen
                    try:
                        tk = tuner._task_key(model_name, role)
                        if tk in tuner.best_scores:
                            short_name = f"bl_score__{model_name}__{role}"
                            mlflow.log_metric(short_name, tuner.best_scores[tk])
                    except Exception:
                        pass

            # Beste Parameter auch als MLflow-Params loggen (für schnelle Übersicht)
            # "default" ist ein interner Fallback-Lookup-Key (Kopie der ersten getunten Rolle)
            # und wird für User-facing Outputs herausgefiltert.
            for model_name, roles_dict in tuned_params_by_model.items():
                for role, params in roles_dict.items():
                    if role == "default":
                        continue
                    if isinstance(params, dict):
                        for pk, pv in params.items():
                            try:
                                mlflow.log_param(f"hp__{model_name}__{role}__{pk}", pv)
                            except Exception:
                                pass  # MLflow Param-Limit (500 chars) oder Duplikate

            # Hinweis: Das Params-JSON (tuned_baselearner_params.json) wird bewusst
            # erst am ENDE von _run_tuning geschrieben (nach dem FMT-Block), damit
            # auch die model_final-Params — inkl. des im "both"-Modus gewonnenen
            # _learner_type — im Artefakt landen. Historisch wurde es hier
            # geschrieben, wodurch FMT-Ergebnisse im JSON fehlten.

            # Für HTML-Report sammeln
            if hasattr(self, '_report'):
                self._report.tuning_scores.update(tuner.best_scores)
                self._report.tuning_skill_scores.update(tuner.skill_scores)
                # Tuning-Plan (Task-Sharing-Tabelle)
                try:
                    # Nur die tatsächlich getunten Modelle (= active_models in tune_all):
                    # tuning.models filtert, None = alle. Ohne diesen Filter würde der
                    # Report Tasks für Modelle zeigen, die gar nicht BLT-getunt werden.
                    _blt_sel = cfg.tuning.models
                    _blt_active = ([m for m in cfg.models.models_to_train if m in _blt_sel]
                                   if _blt_sel is not None else list(cfg.models.models_to_train))
                    plan = tuner._build_plan(_blt_active)
                    plan_list = []
                    for task in sorted(plan.values(), key=tuner._task_priority):
                        role_label = {
                            "outcome": "Outcome (Classifier)",
                            "outcome_regression": "Outcome (Regressor)",
                            "propensity": "Propensity (T)",
                            "grouped_outcome_regression": "Grouped Outcome (Regressor)",
                            "pseudo_effect": "Pseudo-Effekt",
                        }.get(task.objective_family, task.objective_family)
                        sig_parts = [cfg.base_learner.type, task.estimator_task, task.sample_scope,
                                     "with_t" if task.uses_treatment_feature else "no_t", task.target_name]
                        plan_list.append({
                            "task_key": task.key,
                            "role": role_label,
                            "models": [m for m, _ in task.roles],
                            "signature": " | ".join(sig_parts),
                        })
                    self._report.add_tuning_plan(plan_list)
                except Exception:
                    pass
                # Best Hyperparameter (pro Tuning-Task)
                try:
                    for task in plan.values():
                        if task.roles:
                            mname, role = task.roles[0]
                            params = tuned_params_by_model.get(mname, {}).get(role, {})
                            if params:
                                self._report.add_best_params(task.key, dict(params))
                except Exception:
                    pass

        if getattr(cfg, "final_model_tuning", None) is not None and cfg.final_model_tuning.enabled:
            if _progress_cb:
                _progress_cb("Final-Model-Tuning")
            final_tuner = FinalModelTuner(cfg)
            _fmt_tuner = final_tuner
            # Nur die in final_model_tuning.models konfigurierten Modelle tunen.
            # None = alle FMT-fähigen Modelle (NonParamDML, DRLearner).
            fmt_models = cfg.final_model_tuning.models
            for mname in cfg.models.models_to_train:
                if fmt_models is not None and mname not in fmt_models:
                    continue
                current = dict(tuned_params_by_model.get(mname, {}) or {})
                try:
                    add = final_tuner.tune_final_model(
                        model_name=mname, X=X, Y=Y, T=T,
                        base_type=cfg.base_learner.type,
                        base_fixed_params=dict(cfg.base_learner.fixed_params or {}),
                        fmt_fixed_params=dict(cfg.final_model_tuning.fixed_params or {}),
                        tuned_roles=current,
                        groups=getattr(self, "_groups", None),
                    )
                    if add:
                        current.update(add)
                        tuned_params_by_model[mname] = current
                except Exception:
                    self._logger.error(
                        "FMT '%s' fehlgeschlagen — bisherige Ergebnisse bleiben erhalten. "
                        "Modell wird mit Default-/BLT-Parametern trainiert.", mname, exc_info=True)
                # Zwischen FMT-Modellen: EconML + CatBoost C++-Speicher freigeben
                gc.collect()
                _log_ram(self._logger, f"nach FMT {mname}")

            # Modellgüte der Final-Model-Tuning-Tasks loggen
            for task_key, score in final_tuner.best_scores.items():
                mlflow.log_metric(f"fmt_best__{task_key}", score)
            mlflow.log_param("fmt__enabled", True)
            mlflow.log_param("fmt__n_trials", cfg.final_model_tuning.n_trials)
            mlflow.log_param("fmt__trials_mode", "sequentiell (n_jobs=1, TPE voll informiert)")
            mlflow.log_param("fmt__cv_splits", getattr(cfg.final_model_tuning, "cv_splits", 3))
            mlflow.log_param("fmt__overfit_penalty", getattr(cfg.final_model_tuning, "overfit_penalty", 0.0))
            mlflow.log_param("fmt__single_fold", getattr(cfg.final_model_tuning, "single_fold", False))
            if cfg.final_model_tuning.models is not None:
                mlflow.log_param("fmt__models", ", ".join(cfg.final_model_tuning.models))

            # Logger: Zusammenfassung (konsistent mit BLT)
            n_fmt = len([k for k in final_tuner.best_scores if "__adjusted" not in k])
            self._logger.info("Final-Model-Tuning: %d Modelle abgeschlossen.", n_fmt)
            if n_fmt > 0:
                for tk, sc in final_tuner.best_scores.items():
                    if "__adjusted" in tk:
                        # Penalized scores loggen wir zusammen mit dem raw-Score
                        continue
                    pen_key = tk + "__adjusted"
                    raw_val = sc
                    pen_val = final_tuner.best_scores.get(pen_key)
                    model_short = tk.replace("final__", "")
                    # Score-Label: abhängig vom konfigurierten Scorer
                    _fmt_scorer = getattr(cfg.final_model_tuning, "scorer", "rscore")
                    score_label = {"qini": "OOF-Qini", "qini_argmax": "OOF-Argmax-Qini"}.get(_fmt_scorer, "OOF-R-Score")
                    if pen_val is not None:
                        delta = abs(raw_val - pen_val)
                        if delta > 1e-10:
                            self._logger.info(
                                "FMT '%s': %s → %.6g (raw) / %.6g (penalized), Δ=%.6g",
                                model_short, score_label, raw_val, pen_val, raw_val - pen_val)
                        else:
                            self._logger.info(
                                "FMT '%s': %s → %.6g (Penalty aktiv, Gap innerhalb Toleranz → kein Effekt)",
                                model_short, score_label, raw_val)
                    else:
                        self._logger.info("FMT '%s': %s → %.6g", model_short, score_label, raw_val)
            if hasattr(self, '_report'):
                # FMT-Scores NICHT in tuning_scores mischen (die gehören zum BL-Tuning).
                # Stattdessen in fmt_info["best_scores"] für die FMT-Report-Sektion.
                # FMT-Plan für Report
                try:
                    fmt_n_trials = cfg.final_model_tuning.n_trials
                    fmt_single_fold = getattr(cfg.final_model_tuning, "single_fold", False)
                    fmt_outer_cv = cfg.data_processing.cross_validation_splits
                    fmt_internal_cv = getattr(cfg.final_model_tuning, "cv_splits", 5)
                    _mc = cfg.data_processing.mc_iters or 1
                    _fits_per_dml = _mc * fmt_internal_cv * 2 + 1  # Nuisance + model_final
                    _fmt_scorer = getattr(cfg.final_model_tuning, "scorer", "rscore")
                    _scorer_fits_per_fold = 0 if _fmt_scorer == "qini" else 4  # RScorer: cv=2 × (model_y + model_t)
                    _scorer_note = "OOF-Qini" if _fmt_scorer == "qini" else "RScorer.score"
                    fmt_plan_list = []
                    # Nur die tatsächlich FMT-getunten Modelle listen (= dieselbe Auswahl
                    # wie die echte FMT-Schleife oben): final_model_tuning.models filtert,
                    # None = alle FMT-fähigen. Ohne diesen Filter würde der Report-Plan
                    # FMT-fähige Modelle zeigen, die gar nicht getunt wurden.
                    _fmt_sel = cfg.final_model_tuning.models
                    for mname in cfg.models.models_to_train:
                        if _fmt_sel is not None and mname not in _fmt_sel:
                            continue
                        name_lower = (mname or "").lower()
                        if name_lower in ("nonparamdml", "drlearner"):
                            _outer = 1 if fmt_single_fold else fmt_outer_cv
                            _pre_fit = _outer * (_fits_per_dml + _scorer_fits_per_fold)
                            _trial_fits = fmt_n_trials * _outer  # 1 refit_final pro Fold pro Trial
                            fmt_plan_list.append({
                                "model": mname, "method": f"OOF {'1' if fmt_single_fold else str(_outer)}-Fold CV",
                                "trials": fmt_n_trials, "fits_per_trial": _outer,
                                "total_fits": _pre_fit + _trial_fits,
                                "note": f"{_outer} Fold(s) × ({_fits_per_dml}+{_scorer_fits_per_fold}) Pre-fit + {fmt_n_trials}T × {_outer} refit_final ({_scorer_note}).",
                            })
                    if fmt_plan_list:
                        self._report.add_fmt_plan(fmt_plan_list)
                    # FMT-Info
                    self._report.add_fmt_info({
                        "n_trials": fmt_n_trials,
                        "single_fold": fmt_single_fold,
                        "cv_internal": fmt_internal_cv,
                        "cv_outer": fmt_outer_cv,
                        "method": "oof_cv",
                        "scorer": getattr(cfg.final_model_tuning, "scorer", "rscore"),
                        "overfit_penalty": getattr(cfg.final_model_tuning, "overfit_penalty", 0.0),
                        "models": [m for m in cfg.models.models_to_train if (m or "").lower() in {"nonparamdml", "drlearner"}],
                        "best_scores": {
                            k.replace("final__", ""): v
                            for k, v in final_tuner.best_scores.items()
                        },
                    })
                except Exception:
                    pass
                # FMT Best Params
                try:
                    for mname in cfg.models.models_to_train:
                        final_params = tuned_params_by_model.get(mname, {}).get("model_final", {})
                        if final_params:
                            self._report.add_fmt_best_params(mname, dict(final_params))
                except Exception:
                    pass

        # ── Tuned Params + Scores als JSON-Artefakt (leicht inspizierbar) ──
        # Wird NACH BLT und FMT geschrieben, damit alle Rollen enthalten sind —
        # insbesondere model_final aus dem FMT inkl. _learner_type ("both"-Modus:
        # welcher Learner pro Rolle gewonnen hat). Nach einem späteren CFT wird
        # das Artefakt in _run_training erneut geschrieben (MLflow überschreibt
        # gleichnamige Artefakte), damit auch forest/grf-Rollen enthalten sind.
        self._tuning_scores = {
            "scores": dict(_blt_tuner.best_scores) if _blt_tuner is not None else {},
            "skill_scores": dict(_blt_tuner.skill_scores) if _blt_tuner is not None else {},
            "fmt_scores": dict(_fmt_tuner.best_scores) if _fmt_tuner is not None else {},
            "cft_scores": {},
        }
        if _blt_tuner is not None or _fmt_tuner is not None:
            self._write_tuned_params_artifact(mlflow, tuned_params_by_model)

        return tuned_params_by_model

    def _write_tuned_params_artifact(self, mlflow, tuned_params_by_model) -> None:
        """Schreibt/überschreibt das Artefakt tuned_baselearner_params.json.

        Payload: alle getunten Params pro Modell/Rolle ("default"-Fallback-Key
        gefiltert — interner Lookup-Key) plus BLT-/FMT-/CFT-Scores aus
        self._tuning_scores. Wird am Ende von _run_tuning und erneut nach dem
        CFT in _run_training aufgerufen, damit forest/grf-Rollen im Artefakt
        landen (CFT läuft erst im Trainingsschritt)."""
        scores = getattr(self, "_tuning_scores", None) or {
            "scores": {}, "skill_scores": {}, "fmt_scores": {}, "cft_scores": {}}

        def _write_tuned_params(p):
            import json
            payload = {
                "params": {k: {r: dict(v) for r, v in roles.items() if r != "default"}
                           for k, roles in tuned_params_by_model.items()},
                **scores,
            }
            with open(p, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False, default=float)
        _log_temp_artifact(mlflow, _write_tuned_params, "tuned_baselearner_params.json")

    def _run_training(self, cfg, X, T, Y, tuned_params_by_model, holdout_data, mlflow, _progress_cb=None):
        """Training der kausalen Learner + Cross-Predictions.

        Bei RCT (study_type="rct") wird für Propensity-Rollen ein DummyClassifier
        verwendet (konstante Propensity = Klassen-Priors; binär entspricht das mean(T)). Cross-Predictions sammeln
        Fold-Aligned Predictions (pro Fold Full-Dataset-Predict) für leakage-freies
        Surrogate-Training.

        Progress-Callback: Wenn CausalForest-Tuning aktiv ist, werden GRF-Modelle zuerst
        trainiert und unter dem Label "CausalForest-Tuning" emittiert; danach wechselt
        das Label auf "Training & Predictions" für die restlichen Modelle.
        """
        models: Dict[str, Any] = {}
        preds: Dict[str, pd.DataFrame] = {}
        fold_models: Dict[str, tuple] = {}  # {name: (fitted_model, val_indices)} für Explainability
        has_missing = X.isnull().any().any()
        keep_fold = cfg.shap_values.calculate_shap_values and holdout_data is None
        _is_rct = getattr(cfg, "study_type", "rct") == "rct"

        # Progress-Steuerung: CausalForest-Tuning als eigene Phase vor dem Haupt-Training.
        # Dazu GRF-Modelle (CausalForestDML/CausalForest) in der Iteration zuerst
        # verarbeiten, wenn CausalForest-Tuning aktiv ist. Models-to-train sind voneinander
        # unabhängig, deshalb ist Umsortierung sicher.
        _grf_names = ("CausalForestDML", "CausalForest")
        _has_grf_tune = any(n in (cfg.models.models_to_train or []) for n in _grf_names) and getattr(cfg.causal_forest, "tune_enabled", False)
        _models_order = list(cfg.models.models_to_train or [])
        if _has_grf_tune:
            _grf = [m for m in _models_order if m in _grf_names]
            _other = [m for m in _models_order if m not in _grf_names]
            _models_order = _grf + _other
        _last_label = None
        _cft_tuner = None  # CausalForestTuner — wird bei Bedarf erstellt (RScorer-Cache intern)

        for name in _models_order:
            # Progress-Label emittieren, wenn Phase wechselt
            if _progress_cb is not None:
                _is_grf = name in _grf_names
                _label = "CausalForest-Tuning" if (_is_grf and _has_grf_tune) else "Training & Predictions"
                if _label != _last_label:
                    _progress_cb(_label)
                    _last_label = _label
            # CausalForestDML und CausalForest können keine fehlenden Werte verarbeiten.
            # Bei fehlenden Werten wird das Modell übersprungen.
            if name in ("CausalForestDML", "CausalForest") and has_missing:
                n_missing_cols = int(X.isnull().any().sum())
                _missing_cols = [str(c) for c in X.columns[X.isnull().any()][:15]]
                self._logger.warning(
                    "%s übersprungen – betroffene Spalten (max. 15): %s. "
                    "Hinweis: Wenn DataPrep eine Fill-Strategie hatte, sind das "
                    "typischerweise Spalten, die in den Eingangsdaten KOMPLETT leer "
                    "waren (siehe missing_values.json bzw. DataPrep-Warnung).",
                    name, _missing_cols,
                )
                self._logger.warning(
                    "%s übersprungen – Daten enthalten fehlende Werte "
                    "(%d Spalten betroffen). GRF-basierte Modelle können keine "
                    "fehlenden Werte verarbeiten. Alle anderen Modelle (mit "
                    "LightGBM/CatBoost als Base Learner) sind davon nicht betroffen.",
                    name, n_missing_cols,
                )
                mlflow.log_param(f"model_enabled__{name}", False)
                mlflow.log_param(f"model_skipped__{name}", "missing_values")
                continue

            mlflow.log_param(f"model_enabled__{name}", True)
            _model_t0 = time.perf_counter()

            # Globalen Random-State pro Modell zurücksetzen, damit die
            # Ergebnisse jedes Modells unabhängig von der Trainingsreihenfolge
            # reproduzierbar sind. Besonders wichtig für Meta-Learner
            # (XLearner, TLearner, SLearner), die keinen eigenen random_state
            # Parameter akzeptieren und intern np.random nutzen.
            np.random.seed(cfg.constants.random_seed)
            import random
            random.seed(cfg.constants.random_seed)

            # parallel_jobs: Kerne pro Base-Learner-Fit.
            # Vollständige Architektur-Dokumentation: docs/architektur.md
            # → "CPU-Parallelisierung: n_jobs / parallel_jobs Architektur"
            # Bei Level 3/4 laufen mehrere Folds parallel → pro Fold weniger Kerne,
            # um CPU-Übersubskription zu vermeiden.
            # CatBoost braucht mehr Threads pro Fit als LightGBM (Symmetric Tree).
            # "both"-Modus: konservativ wie CatBoost (Worst Case) parallelisieren,
            # da pro Trial wechselweise LGBM oder CatBoost trainiert wird.
            pl = cfg.constants.parallel_level
            _bt = (cfg.base_learner.type or "").lower()
            is_catboost = _bt == "catboost" or _bt == "both"
            n_fold_workers = 1  # Default: sequentiell
            if pl <= 1:
                pj = 1
            elif pl <= 2:
                pj = -1  # alle Kerne, Folds sequentiell → kein Konflikt
            else:
                # Level 3/4: Folds parallel → Kerne aufteilen
                n_cpus = available_cpu_count()
                n_cv = cfg.data_processing.cross_validation_splits
                if pl >= 4:
                    if is_catboost:
                        # CatBoost: weniger parallele Folds, mehr Threads pro Fit
                        n_fold_workers = min(n_cv, max(1, n_cpus // 4))
                    else:
                        n_fold_workers = min(n_cv, n_cpus)
                else:
                    n_fold_workers = min(n_cv, max(1, n_cpus // 4), n_cpus)
                pj = max(1, n_cpus // max(1, n_fold_workers))

            # DML/DR-Modelle (+ CausalForestDML): Interne Cross-Fitting-Folds
            # für Nuisance-Residualisierung. EconML-Default=2.
            _dml_cv = cfg.data_processing.dml_crossfit_folds

            ctx = ModelContext(
                seed=cfg.constants.random_seed,
                base_learner_type=cfg.base_learner.type,
                base_fixed_params=dict(cfg.base_learner.fixed_params or {}),
                fmt_fixed_params=dict(cfg.final_model_tuning.fixed_params or {}),
                tuned_params=tuned_params_by_model.get(name, {}),
                parallel_jobs=pj,
                dml_crossfit_folds=_dml_cv,
                mc_iters=cfg.data_processing.mc_iters,
                mc_agg=cfg.data_processing.mc_agg,
                is_rct=_is_rct,
            )

            if name.lower() == "causalforestdml":
                ctx.tuned_params = dict(ctx.tuned_params or {})
                forest_defaults = dict(getattr(cfg.causal_forest, "forest_fixed_params", {}) or {})
                if forest_defaults:
                    existing = dict(ctx.tuned_params.get("forest") or {})
                    ctx.tuned_params["forest"] = {**forest_defaults, **existing}
                # CausalForestDML-Folds laufen immer sequentiell (Deadlock-Prävention) →
                # Base Learner können alle Kerne nutzen.
                if pl >= 2:
                    ctx.parallel_jobs = -1

            if name == "CausalForest":
                # CausalForest forest_fixed_params über "grf" Key in tuned_params setzen
                ctx.tuned_params = dict(ctx.tuned_params or {})
                forest_defaults = dict(getattr(cfg.causal_forest, "forest_fixed_params", {}) or {})
                if forest_defaults:
                    existing = dict(ctx.tuned_params.get("grf") or {})
                    ctx.tuned_params["grf"] = {**forest_defaults, **existing}
                # CausalForest-Folds laufen immer sequentiell (Deadlock-Prävention) →
                # der Forest kann alle Kerne für die interne Baum-Parallelisierung nutzen.
                if pl >= 2:
                    ctx.parallel_jobs = -1

            model = self.registry.create(name, ctx)

            # RCT: Log wenn konstante Propensity verwendet wird
            if _is_rct and name.lower() in {"nonparamdml", "paramdml", "causalforestdml", "drlearner"}:
                self._logger.info("  %s: RCT-Modus → konstante Propensity P(T|X) = mean(T) (DummyClassifier).", name)

            # Debug: Effektive Parameter für jede Rolle loggen
            if name.lower() in {"nonparamdml", "drlearner"}:
                final_params = dict(ctx.fmt_fixed_params or {})
                explicit_final = ctx.tuned_params.get("model_final")
                if explicit_final:
                    final_params.update(explicit_final)
                self._logger.info(
                    "%s model_final effektive Params: %s (explicit_tuned=%s, fmt_fixed=%s)",
                    name, {k: v for k, v in final_params.items() if k in (
                        "min_child_samples", "num_leaves", "max_depth", "n_estimators",
                        "min_data_in_leaf", "depth", "iterations", "min_child_weight",
                        "colsample_bytree", "rsm", "path_smooth", "model_size_reg",
                        "reg_lambda", "reg_alpha", "l2_leaf_reg",
                    )},
                    "ja" if explicit_final else "nein",
                    bool(ctx.fmt_fixed_params),
                )

            # Warnung: DML-Modelle mit model_final profitieren stark von FinalModelTuning
            if name.lower() in {"nonparamdml", "drlearner"} and not cfg.final_model_tuning.enabled:
                has_explicit_final = bool(ctx.tuned_params.get("model_final"))
                if not has_explicit_final:
                    self._logger.warning(
                        "%s: model_final hat keine getunten Parameter. "
                        "Das CATE-Effektmodell nutzt nur base_fixed_params. "
                        "Empfehlung: final_model_tuning.enabled=true aktivieren, "
                        "um model_final über Scorer-Optimierung (Qini/R-Score) zu tunen.",
                        name,
                    )

            # CausalForest / CausalForestDML: Optuna-basiertes Tuning der Forest-Parameter
            if name in ("CausalForestDML", "CausalForest") and getattr(cfg.causal_forest, "tune_enabled", False) and (not getattr(cfg.causal_forest, "tune_models", []) or name in getattr(cfg.causal_forest, "tune_models", [])):
                try:
                    from rubin.tuning.causal_forest import CausalForestTuner
                    if _cft_tuner is None:
                        _cft_tuner = CausalForestTuner(cfg)
                    _n_cf_trials = int(getattr(cfg.causal_forest, "n_trials", 50))
                    # Nuisance-Params: BLT-getunte Params verwenden
                    _nuisance_y_params = dict(cfg.base_learner.fixed_params or {})
                    _nuisance_t_params = dict(cfg.base_learner.fixed_params or {})
                    for _mn in ["NonParamDML", "ParamDML", "CausalForestDML"]:
                        _roles = tuned_params_by_model.get(_mn, {})
                        if _roles.get("model_y"):
                            _nuisance_y_params.update(_roles["model_y"])
                            break
                    for _mn in ["NonParamDML", "ParamDML", "CausalForestDML"]:
                        _roles = tuned_params_by_model.get(_mn, {})
                        if _roles.get("model_t"):
                            _nuisance_t_params.update(_roles["model_t"])
                            break
                    result = _cft_tuner.tune(
                        model_type=name, X=X, Y=Y, T=T,
                        n_trials=_n_cf_trials,
                        nuisance_params_y=_nuisance_y_params,
                        nuisance_params_t=_nuisance_t_params,
                        single_fold=bool(getattr(cfg.causal_forest, "single_fold", False)),
                        groups=getattr(self, "_groups", None),
                    )
                    best_p = result.get("best_params", {})
                    best_score = result.get("best_score")
                    if best_p:
                        # Getunte Forest-Params speichern
                        _forest_key = "forest" if name == "CausalForestDML" else "grf"
                        tuned_params_by_model.setdefault(name, {})[_forest_key] = best_p
                        # Modell mit getunten Params neu konstruieren — den BEREITS oben
                        # korrekt gebauten ctx wiederverwenden (enthält is_rct, den
                        # forest_fixed_params-Merge und parallel_jobs=-1) und nur die
                        # getunten Forest-Params überlagern. Ein frischer ModelContext
                        # an dieser Stelle verlor is_rct/forest_defaults/parallel_jobs →
                        # im RCT-Modus wurde fälschlich geschätzte statt konstanter
                        # Propensity verwendet (inkonsistent mit dem CFT-Tuning und dem
                        # RCT-Log oben).
                        ctx.tuned_params = dict(ctx.tuned_params or {})
                        ctx.tuned_params[_forest_key] = {
                            **(ctx.tuned_params.get(_forest_key) or {}),
                            **best_p,
                        }
                        model = self.registry.create(name, ctx)
                        models[name] = model
                    mlflow.log_param(f"cf_tune__{name}__enabled", True)
                    mlflow.log_param(f"cf_tune__{name}__n_trials", _n_cf_trials)
                    mlflow.log_param(f"cf_tune__{name}__best_params", str(best_p))
                    _cft_scorer = getattr(cfg.causal_forest, "scorer", "rscore")
                    _cft_score_label = {"qini": "OOF-Qini", "qini_argmax": "OOF-Argmax-Qini"}.get(_cft_scorer, "R-Score")
                    if best_score is not None:
                        mlflow.log_metric(f"cf_tune__{name}__best_{'qini' if _cft_scorer == 'qini' else 'r_score'}", best_score)
                    self._logger.info(
                        "CFT '%s': %s → %.6g (%d Trials abgeschlossen).",
                        name, _cft_score_label, best_score if best_score is not None else float("nan"),
                        result.get("n_trials_completed", 0),
                    )
                    # Report: CFT-Ergebnisse analog zu FMT
                    if hasattr(self, '_report'):
                        _cft_mode = "cache_values" if name == "CausalForestDML" else "CausalForestAdapter"
                        self._report.add_cft_info({
                            "model_type": name,
                            "n_trials": _n_cf_trials,
                            "n_trials_completed": result.get("n_trials_completed", 0),
                            "best_score": best_score,
                            "mode": _cft_mode,
                            "scorer": getattr(cfg.causal_forest, "scorer", "rscore"),
                            "single_fold": bool(getattr(cfg.causal_forest, "single_fold", False)),
                        })
                        if best_p:
                            self._report.add_cft_best_params(name, best_p)
                    # Params-JSON aktualisieren: forest/grf-Rollen + CFT-Score sind
                    # erst jetzt bekannt (CFT läuft nach _run_tuning im Trainingsschritt).
                    if hasattr(self, "_tuning_scores") and best_score is not None:
                        self._tuning_scores.setdefault("cft_scores", {})[f"cft__{name}"] = float(best_score)
                    self._write_tuned_params_artifact(mlflow, tuned_params_by_model)
                except Exception:
                    self._logger.warning("CFT '%s' fehlgeschlagen.", name, exc_info=True)
                    mlflow.log_param(f"cf_tune__{name}__enabled", False)

            # Konsistenz mit dem model_final-Log (NonParamDML/DRLearner): für die
            # Forest-Modelle die effektiven Forest-Parameter loggen — deren "model_final"
            # IST der Causal Forest selbst. Nach dem CFT-Block, damit getunte Werte
            # reflektiert sind. Gezeigt werden forest_fixed_params (Config) + CFT-getunte
            # Params; die EconML-Forest-Defaults wirken zusätzlich darunter (analog zu
            # base_fixed_params beim model_final-Log).
            if name in ("CausalForestDML", "CausalForest"):
                _fkey = "forest" if name == "CausalForestDML" else "grf"
                _cft_best = dict((tuned_params_by_model.get(name) or {}).get(_fkey) or {})
                _forest_eff = dict(getattr(cfg.causal_forest, "forest_fixed_params", {}) or {})
                _forest_eff.update(_cft_best)
                self._logger.info(
                    "%s model_final (Forest) effektive Params: %s (cft_tuned=%s, forest_fixed=%s)",
                    name, {k: v for k, v in _forest_eff.items() if k in (
                        "n_estimators", "max_depth", "min_samples_leaf", "min_samples_split",
                        "min_weight_fraction_leaf", "min_var_fraction_leaf", "criterion",
                        "max_samples", "max_features", "min_impurity_decrease",
                    )},
                    "ja" if _cft_best else "nein",
                    bool(getattr(cfg.causal_forest, "forest_fixed_params", {}) or {}),
                )

            if holdout_data is None:
                # ── Alle Modelle: Externe K-Fold Cross-Validation ──
                # Auch DML/DR-Modelle durchlaufen externe CV: Das interne
                # Cross-Fitting erzeugt zwar OOF-Nuisance-Residuals, aber
                # model_final/CATE sieht alle Trainingsdaten. Echte OOF-
                # Garantie für die CATE-Predictions erfordert externe CV.
                self._logger.info("  %s: Starte %d-Fold Cross-Prediction (Seed=%d).", name, cfg.data_processing.cross_validation_splits, cfg.constants.random_seed)
                result = train_and_crosspredict_bt_bo(
                    model=model, X=X, Y=Y, T=T,
                    n_splits=cfg.data_processing.cross_validation_splits,
                    model_name=name, random_state=cfg.constants.random_seed,
                    parallel_level=cfg.constants.parallel_level,
                    max_parallel_folds=n_fold_workers,
                    keep_last_fold_model=keep_fold,
                    groups=getattr(self, "_groups", None),
                )
                if keep_fold:
                    df_pred, fold_model, fold_val_idx = result
                    if fold_model is not None:
                        fold_models[name] = (fold_model, fold_val_idx)
                else:
                    df_pred = result
                current_model = model
            else:
                X_test, T_test, Y_test, _ = holdout_data
                self._logger.info("  %s: Single-Fit auf %d Training-Zeilen, Eval auf %d Holdout-Zeilen.", name, len(X), len(X_test))
                _g_ho = getattr(self, "_groups", None)
                fit_estimator(model, Y, T, X, groups=(_g_ho if _g_ho is not None and len(_g_ho) == len(X) else None))
                current_model = model
                test_pred = _predict_effect(model, X_test)
                df_pred = pd.DataFrame({"Y": Y_test, "T": T_test})
                if test_pred.ndim == 2 and test_pred.shape[1] > 1:
                    n_effects = test_pred.shape[1]
                    for k in range(n_effects):
                        df_pred[f"Predictions_{name}_T{k+1}"] = test_pred[:, k]
                        df_pred[f"Train_{name}_T{k+1}"] = np.nan
                    best_eff = np.nanmax(test_pred, axis=1)
                    best_arm = np.nanargmax(test_pred, axis=1) + 1
                    df_pred[f"OptimalTreatment_{name}"] = np.where(best_eff > 0, best_arm, 0)
                else:
                    df_pred[f"Predictions_{name}"] = test_pred
                    df_pred[f"Train_{name}"] = np.nan

            preds[name] = df_pred
            models[name] = current_model
            _model_dur = time.perf_counter() - _model_t0
            self._logger.info("  %s: Training + Cross-Predictions in %.1fs", name, _model_dur)
            # Predictions mit voller Präzision speichern (float64, 10 signifikante Stellen)
            _log_temp_artifact(mlflow, lambda p, _df=df_pred: _df.to_csv(p, index=False, float_format="%.10g"), f"predictions_{name}.csv")

            # Diagnose: Warnung wenn CATEs kollabiert sind
            pred_cols = [c for c in df_pred.columns if c.startswith(f"Predictions_{name}")]
            for pc in pred_cols:
                vals = df_pred[pc].dropna()
                if len(vals) == 0:
                    continue
                n_unique = vals.nunique()
                val_range = float(vals.max() - vals.min())
                cv_folds = cfg.data_processing.cross_validation_splits

                if (vals == 0).all():
                    self._logger.warning(
                        "WARNUNG: %s hat ausschließlich CATE=0 Predictions! "
                        "Mögliche Ursachen: (1) Daten haben keinen Treatment-Effekt, "
                        "(2) Modell verwendet predict statt predict_proba (Meta-Learner), "
                        "(3) Extrem unbalancierte Klassen.", pc,
                    )
                elif n_unique <= cv_folds + 1 and val_range < abs(vals.mean()) * 0.1:
                    # CATE hat nur so viele Werte wie CV-Folds → model_final/CATE-Modell
                    # ist zu einem Intercept kollabiert (1 Wert pro Fold).
                    self._logger.warning(
                        "WARNUNG: %s hat nur %d distinkte Werte bei %d Folds (Range=%.2e, Mean=%.2e). "
                        "Das CATE-Modell ist wahrscheinlich zu einem Intercept kollabiert. "
                        "Empfehlungen: (1) final_model_tuning.enabled=true aktivieren, "
                        "(2) Prüfen ob base_fixed_params zu restriktiv sind "
                        "(min_child_samples, num_leaves, max_depth), "
                        "(3) Mehr Features oder Feature-Engineering.",
                        pc, n_unique, cv_folds, val_range, abs(vals.mean()),
                    )
                elif n_unique < 20 and len(vals) > 1000:
                    self._logger.warning(
                        "HINWEIS: %s hat nur %d distinkte Werte bei %d Samples. "
                        "Das Modell differenziert wenig zwischen Individuen.",
                        pc, n_unique, len(vals),
                    )
                else:
                    self._logger.info(
                        "%s: CATE min=%.6g, median=%.6g, max=%.6g, std=%.6g, "
                        "unique=%d/%d, non-zero=%d/%d",
                        pc, vals.min(), vals.median(), vals.max(), vals.std(),
                        n_unique, len(vals), (vals != 0).sum(), len(vals),
                    )

            gc.collect()  # Zwischen Modellen: deepcopy-Reste und Fold-Daten freigeben

        _n_trained = len(models)
        # CFT-Scorer-Cache freigeben (kann mehrere GB halten)
        if _cft_tuner is not None:
            del _cft_tuner
            gc.collect()
        _n_skipped = len(cfg.models.models_to_train) - _n_trained
        if _n_skipped > 0:
            self._logger.info("Training: %d Modelle trainiert, %d übersprungen (NaN in Daten).", _n_trained, _n_skipped)

        return models, preds, fold_models

    def _run_evaluation(self, cfg, X, T, Y, S, holdout_data, preds, models, tuned_params_by_model, mlflow, eval_mask=None):
        """Uplift-Evaluation und Diagnose-Plots.

        Drei Phasen:
        1. Quick-Metriken (Qini, AUUC, Uplift@K%, Policy Value) + CATE-Verteilung pro Modell
        2. DRTester-Plots (BLP, Calibration, Qini/TOC-CIs) für Champion + Level-abhängig
        3. Uplift-Plots (Qini-Kurve, Uplift-by-Percentile, Treatment Balance, Score-Redistribution)

        Returns: (eval_summary, policy_values_dict, fitted_tester_bt)
        fitted_tester_bt wird für Surrogate-DRTester weiterverwendet."""
        eval_summary: Dict[str, Dict[str, float]] = {}
        self._eval_scores_ctx = {}  # mname -> (y, t, score) für Je-Datei-Qini
        # Bei TMES sind die Eval-Arrays das Masken-Subset — die Maske erlaubt
        # später das Ausrichten der vollen file_source-Zuordnung darauf.
        self._eval_scores_mask = (
            np.asarray(eval_mask).astype(bool)
            if (eval_mask is not None and holdout_data is None) else None
        )
        policy_values_dict: Dict[str, pd.DataFrame] = {}
        is_mt = is_multi_treatment(T)
        _is_rct = getattr(cfg, "study_type", "rct") == "rct"

        # Warnung: eval_mask wird bei external ignoriert
        if eval_mask is not None and holdout_data is not None:
            self._logger.warning(
                "eval_mask_file ist gesetzt, wird aber ignoriert, da validate_on='%s' "
                "einen eigenen Eval-Datensatz verwendet.",
                cfg.data_processing.validate_on,
            )

        # ── Bootstrap-Iterationen für DRTester Konfidenzintervalle ──
        n_bootstrap = 1000
        self._eval_n_bootstrap = n_bootstrap
        pl = cfg.constants.parallel_level
        import matplotlib.pyplot as plt

        # ── DRTester Nuisance EINMAL fitten (für alle Modelle gleich) ──
        # Beste Classifier-Params finden: DML model_y/model_t bevorzugt, dann
        # DRLearner model_regression/model_propensity, dann base_learner.fixed_params.
        # model_regression ist bei DRLearner der Outcome-CLASSIFIER (discrete_outcome
        # =True, BLT tunt ihn auf log_loss wie model_y) — ohne diesen Zweig liefe
        # der DRTester bei DRLearner-only-Läufen mit Default-Params (und warnte im
        # "both"-Modus fälschlich über fehlendes _learner_type).
        _best_clf_params_y = dict(cfg.base_learner.fixed_params or {})
        _best_clf_params_t = dict(cfg.base_learner.fixed_params or {})
        for mname in ["NonParamDML", "ParamDML", "CausalForestDML", "DRLearner"]:
            roles = tuned_params_by_model.get(mname, {})
            _y_params = roles.get("model_y") or roles.get("model_regression")
            if _y_params:
                _best_clf_params_y = {**_best_clf_params_y, **_y_params}
                break
        for mname in ["NonParamDML", "ParamDML", "CausalForestDML", "DRLearner"]:
            roles = tuned_params_by_model.get(mname, {})
            if roles.get("model_t") or roles.get("model_propensity"):
                _best_clf_params_t = {**_best_clf_params_t, **(roles.get("model_t") or roles.get("model_propensity") or {})}
                break

        fitted_tester_bt = None  # Pre-fitted DRTester für BT
        fitted_tester_mt = {}    # Pre-fitted DRTester pro Arm für MT
        try:
            # DRTester-Nuisance-Modelle: Leichtere Varianten der getunten Modelle.
            # DRTester benötigt Nuisance-Predictions für DR-Outcomes. Die Qualität
            # muss gut sein, aber nicht perfekt — es geht um Diagnostik-Plots, nicht
            # um Champion-Selektion. Daher cappen wir n_estimators auf 100 (statt
            # potentiell 400+). CV=5 wie bei den DML-Modellen für konsistente
            # Nuisance-Qualität (~12-20s Mehrkosten gegenüber cv=3, vernachlässigbar).
            _drtester_n_estimators_cap = 100
            _drtester_cv = 5

            def _cap_estimators(params: dict) -> dict:
                """Begrenzt n_estimators/iterations für DRTester-Modelle."""
                p = dict(params)
                for key in ("n_estimators", "iterations"):
                    if key in p and int(p[key]) > _drtester_n_estimators_cap:
                        p[key] = _drtester_n_estimators_cap
                return p

            dr_params_y = _cap_estimators(_best_clf_params_y)
            dr_params_t = _cap_estimators(_best_clf_params_t)
            pj = 1 if cfg.constants.parallel_level <= 1 else -1
            model_reg = build_base_learner(cfg.base_learner.type, dr_params_y, seed=cfg.constants.random_seed, task="classifier", parallel_jobs=pj)
            # RCT: konstante Design-Propensity statt gelerntem Modell — konsistent
            # zur Registry-Regel für die CATE-Estimatoren (model_registry:
            # Propensity-Rollen → DummyClassifier(prior)). Ein gelernter
            # Classifier kann auf randomisiertem Treatment nur Rauschen fitten;
            # der Prior eliminiert diese Restvarianz aus den DR-Scores und
            # macht den EconML-Propensity-Clip (0.01) strukturell zum No-Op.
            if getattr(cfg, "study_type", "rct") == "rct":
                from sklearn.dummy import DummyClassifier
                model_prop = DummyClassifier(strategy="prior")
                self._logger.info(
                    "DRTester: RCT-Modus → konstante Propensity P(T|X) = mean(T) "
                    "(DummyClassifier prior) statt getuntem Classifier — konsistent "
                    "zu den CATE-Estimatoren; EconML-Propensity-Clip damit ohne Wirkung."
                )
            else:
                model_prop = build_base_learner(cfg.base_learner.type, dr_params_t, seed=cfg.constants.random_seed, task="classifier", parallel_jobs=pj)

            X_val = holdout_data[0] if holdout_data is not None else X
            T_val = holdout_data[1] if holdout_data is not None else T
            Y_val = holdout_data[2] if holdout_data is not None else Y
            # Gruppen für das DRTester-Nuisance-Cross-Fitting: nur im CV/TMES-
            # Modus (X_val == X); für externe Eval-Daten liegen keine Gruppen vor.
            _dr_g = getattr(self, "_groups", None)
            _dr_groups_val = _dr_g if (holdout_data is None and _dr_g is not None and len(_dr_g) == len(X_val)) else None

            # Train-Daten für DRTester: Bei External Eval separater Datensatz,
            # bei Cross-Validation dieselben X/T/Y wie val (wie in causaluka).
            # DRTester benötigt Train-Daten für Calibration, Qini-CI und TOC-CI.
            # Im Cross-Modus sind die Train-Statistiken leicht optimistisch
            # (keine echte Train/Val-Trennung), aber die Plots werden erzeugt
            # und sind diagnostisch nützlich.
            # Prüfe ob Train-Preds vorhanden (für irgendein Modell)
            has_train = any(
                any(c.startswith("Train_") and not np.all(np.isnan(dfp[c].to_numpy(dtype=float)))
                    for c in dfp.columns if c.startswith("Train_"))
                for dfp in preds.values()
            )

            if not is_mt:
                fitted_tester_bt = fit_drtester_nuisance(
                    model_regression=model_reg,
                    model_propensity=model_prop,
                    X_val=X_val, T_val=T_val, Y_val=Y_val,
                    X_train=X if has_train else None,
                    T_train=T if has_train else None,
                    Y_train=Y if has_train else None,
                    cv=_drtester_cv,
                    seed=cfg.constants.random_seed,
                    groups=_dr_groups_val,
                )
                self._logger.info("DRTester Nuisance einmalig gefittet (BT, cv=%d, n_est≤%d). Wird für alle Modelle wiederverwendet.", _drtester_cv, _drtester_n_estimators_cap)
            else:
                # MT: Pro Arm einen binären DRTester fitten (Control vs. Arm k)
                K = len(np.unique(T_val))

                def _fit_arm(arm):
                    arm_mask_val = (T_val == 0) | (T_val == arm)
                    arm_X_val = X_val.loc[X_val.index[arm_mask_val]].copy() if isinstance(X_val, pd.DataFrame) else X_val[arm_mask_val]
                    arm_T_val = (T_val[arm_mask_val] == arm).astype(int)
                    arm_Y_val = Y_val[arm_mask_val]

                    arm_X_train, arm_T_train, arm_Y_train = None, None, None
                    if has_train:
                        arm_mask_tr = (T == 0) | (T == arm)
                        arm_X_train = X.iloc[np.where(arm_mask_tr)[0]].copy()
                        arm_T_train = (T[arm_mask_tr] == arm).astype(int)
                        arm_Y_train = Y[arm_mask_tr]

                    tester = fit_drtester_nuisance(
                        model_regression=build_base_learner(cfg.base_learner.type, dr_params_y, seed=cfg.constants.random_seed, task="classifier", parallel_jobs=pj),
                        model_propensity=build_base_learner(cfg.base_learner.type, dr_params_t, seed=cfg.constants.random_seed, task="classifier", parallel_jobs=pj),
                        X_val=arm_X_val, T_val=arm_T_val, Y_val=arm_Y_val,
                        X_train=arm_X_train, T_train=arm_T_train, Y_train=arm_Y_train,
                        cv=_drtester_cv,
                        seed=cfg.constants.random_seed,
                        groups=(_dr_groups_val[arm_mask_val] if _dr_groups_val is not None else None),
                    )
                    return arm, tester

                if pl >= 3 and K > 2:
                    # Level 3/4: Arme parallel fitten
                    try:
                        from joblib import Parallel, delayed
                        n_cpus = available_cpu_count()
                        n_arm_workers = min(K - 1, n_cpus)
                        self._logger.info("DRTester MT: %d Arme parallel (n_jobs=%d).", K - 1, n_arm_workers)
                        results = Parallel(n_jobs=n_arm_workers, prefer="threads")(
                            delayed(_fit_arm)(arm) for arm in range(1, K)
                        )
                        for arm, tester in results:
                            fitted_tester_mt[arm] = tester
                    except Exception:
                        self._logger.warning("Parallele MT-Arm-Fits fehlgeschlagen, Fallback sequentiell.", exc_info=True)
                        for arm in range(1, K):
                            _, tester = _fit_arm(arm)
                            fitted_tester_mt[arm] = tester
                else:
                    for arm in range(1, K):
                        _, tester = _fit_arm(arm)
                        fitted_tester_mt[arm] = tester

                self._logger.info("DRTester Nuisance einmalig gefittet (MT, %d Arme). Wird für alle Modelle wiederverwendet.", K - 1)
        except Exception:
            self._logger.warning("DRTester Nuisance Pre-Fit fehlgeschlagen. Fallback auf Per-Modell-Fit.", exc_info=True)

        # ── Eval-Maske: Die eigentliche Filterung von X/T/Y/dfp passiert in
        # _evaluate_bt/_evaluate_mt (via eval_mask-Parameter). Hier nur Logging.
        if eval_mask is not None and holdout_data is None:
            self._logger.info(
                "Eval-Maske aktiv: Metriken auf %d von %d Zeilen.",
                int(np.asarray(eval_mask).sum()), len(X),
            )

        self._eval_scores_ctx_full = {}  # mname -> (y, t, score) UNMASKIERT (für Train-Zeilen der Je-Datei-Qini)

        # ── Qini-Rauschband: Permutations-Null auf dem Eval-Kontext ──
        self._compute_qini_noise_band(cfg, X, T, Y, holdout_data, eval_mask, mlflow, is_mt)
        for mname, dfp in preds.items():
            _dfp_full = dfp
            # ── Train Many, Evaluate Some: Nur Eval-Zeilen für Metriken ──
            if eval_mask is not None and holdout_data is None:
                dfp = dfp.loc[eval_mask].reset_index(drop=True)
            y = dfp["Y"].to_numpy()
            t = dfp["T"].to_numpy()

            # Diagnose: CATE-Verteilung pro Modell loggen (vor Evaluation)
            pred_cols = [c for c in dfp.columns if c.startswith(f"Predictions_{mname}")]
            for pc in pred_cols:
                vals = dfp[pc].dropna()
                if len(vals) > 0:
                    self._logger.info(
                        "Evaluation %s: n=%d, min=%.6g, median=%.6g, max=%.6g, "
                        "std=%.6g, non-zero=%d/%d, unique=%.0f",
                        pc, len(vals), vals.min(), vals.median(), vals.max(),
                        vals.std(), (vals != 0).sum(), len(vals),
                        min(vals.nunique(), 999),
                    )

            # ── Phase 1: Schnelle Metriken (IMMER, für Champion-Selektion) ──
            if is_mt:
                mt_pred_cols = [c for c in dfp.columns if c.startswith(f"Predictions_{mname}_T")]
                if mt_pred_cols:
                    scores_2d = dfp[mt_pred_cols].to_numpy()
                    eval_summary[mname] = mt_eval_summary(y=y, t=t, scores_2d=scores_2d, propensity=None)
                    for key, val in eval_summary[mname].items():
                        if isinstance(val, (int, float)):
                            mlflow.log_metric(f"{key}__{mname}", float(val))
                        elif isinstance(val, dict):
                            for sub_key, sub_val in val.items():
                                mlflow.log_metric(f"{key}_{sub_key}__{mname}", float(sub_val))
            else:
                pred_col = f"Predictions_{mname}"
                if pred_col in dfp.columns:
                    s = dfp[pred_col].to_numpy()
                    curve = uplift_curve(y=y, t=t, score=s)
                    self._eval_scores_ctx[mname] = (y, t, s)
                    _pc = f"Predictions_{mname}"
                    if _pc in _dfp_full.columns:
                        self._eval_scores_ctx_full[mname] = (
                            _dfp_full["Y"].to_numpy(), _dfp_full["T"].to_numpy(),
                            _dfp_full[_pc].to_numpy(),
                        )
                    eval_summary[mname] = {
                        "qini": float(qini_coefficient(curve)),
                        "auuc": float(auuc(curve)),
                        "uplift_at_10pct": float(uplift_at_k(curve, k_fraction=0.10)),
                        "uplift_at_20pct": float(uplift_at_k(curve, k_fraction=0.20)),
                        "uplift_at_50pct": float(uplift_at_k(curve, k_fraction=0.50)),
                    }
                    if _is_rct:
                        eval_summary[mname]["policy_value"] = float(policy_value(y=y, t=t, score=s, threshold=0.0))
                    for key, val in eval_summary[mname].items():
                        short = {"uplift_at_10pct": "uplift10", "uplift_at_20pct": "uplift20", "uplift_at_50pct": "uplift50"}.get(key, key)
                        mlflow.log_metric(f"{short}__{mname}", val)

            # ── CATE-Verteilungs-Plots (IMMER, alle Modelle) ──
            # Schnell (~0.5s), reine Histogramme. Zeigen Training- und
            # Cross-Validated-Predictions nebeneinander.
            try:
                if is_mt:
                    mt_pred_cols = [c for c in dfp.columns if c.startswith(f"Predictions_{mname}_T")]
                    for k, pc in enumerate(mt_pred_cols):
                        arm = k + 1
                        val_arr = dfp[pc].to_numpy(dtype=float)
                        train_col = f"Train_{mname}_T{arm}"
                        train_arr = None
                        if train_col in dfp.columns and not np.all(np.isnan(dfp[train_col].to_numpy(dtype=float))):
                            train_arr = dfp[train_col].to_numpy(dtype=float)
                        fig_dist = generate_cate_distribution_plot(
                            cate_preds_val=val_arr, cate_preds_train=train_arr,
                            model_name=mname, arm_label=f"T{arm}",
                        )
                        if fig_dist is not None:
                            _log_figure_fast(mlflow, fig_dist, f"distribution__{mname}_T{arm}.png")
                            if hasattr(self, '_report'):
                                self._report.add_plot(f"{mname}_T{arm}", "cate_distribution", fig_dist)
                            plt.close(fig_dist)
                else:
                    pred_col = f"Predictions_{mname}"
                    if pred_col in dfp.columns:
                        val_arr = dfp[pred_col].to_numpy(dtype=float)
                        train_col = f"Train_{mname}"
                        train_arr = None
                        if train_col in dfp.columns and not np.all(np.isnan(dfp[train_col].to_numpy(dtype=float))):
                            train_arr = dfp[train_col].to_numpy(dtype=float)
                        fig_dist = generate_cate_distribution_plot(
                            cate_preds_val=val_arr, cate_preds_train=train_arr,
                            model_name=mname,
                        )
                        if fig_dist is not None:
                            _log_figure_fast(mlflow, fig_dist, f"distribution__{mname}.png")
                            if hasattr(self, '_report'):
                                self._report.add_plot(mname, "cate_distribution", fig_dist)
                            plt.close(fig_dist)
            except Exception:
                self._logger.warning("CATE-Verteilungsplot für %s fehlgeschlagen.", mname, exc_info=True)

        # ── Champion frühzeitig bestimmen (für Level-abhängige Plot-Steuerung) ──
        _early_champion = self._determine_champion(cfg, eval_summary, models) if eval_summary else None
        self._logger.info(
            "Metriken für %d Modelle berechnet. Vorläufiger Champion: %s. "
            "Diagnostik-Plots: %s",
            len(eval_summary), _early_champion or "–",
            "alle Modelle" if pl <= 2 else ("nur Champion" if pl >= 4 else "Champion + Challenger"),
        )

        # ── Phase 2: DRTester-Plots + Uplift-Plots (Level-abhängig) ──
        # Level 1-2: Alle Modelle bekommen volle Diagnostik
        # Level 3:   Champion + bester Challenger
        # Level 4:   Nur Champion
        if pl >= 4:
            plot_models = {_early_champion} if _early_champion else set()
        elif pl >= 3:
            # Champion + 1 bester Challenger
            plot_models = {_early_champion} if _early_champion else set()
            sel_met = cfg.selection.metric
            other = [(m, eval_summary[m].get(sel_met, 0)) for m in eval_summary if m != _early_champion and m in models and isinstance(eval_summary[m].get(sel_met), (int, float))]
            if other:
                other.sort(key=lambda x: x[1], reverse=cfg.selection.higher_is_better)
                plot_models.add(other[0][0])
        else:
            plot_models = set(preds.keys())

        for mname, dfp in preds.items():
            if mname not in plot_models:
                continue
            y = dfp["Y"].to_numpy()
            t = dfp["T"].to_numpy()

            if is_mt:
                eval_summary, policy_values_dict = self._evaluate_mt(
                    cfg, X, T, Y, holdout_data, mname, dfp, y, t,
                    tuned_params_by_model, eval_summary, policy_values_dict, mlflow,
                    fitted_testers=fitted_tester_mt, eval_mask=eval_mask)
            else:
                eval_summary, policy_values_dict = self._evaluate_bt(
                    cfg, X, T, Y, holdout_data, mname, dfp, y, t,
                    tuned_params_by_model, eval_summary, policy_values_dict, mlflow,
                    fitted_tester=fitted_tester_bt, eval_mask=eval_mask)

        # ── Historischen Score für Phase 3 + Phase 4 vorab berechnen ──
        hist_score_eval = S
        if holdout_data is not None and holdout_data[3] is not None:
            hist_score_eval = holdout_data[3]
        elif eval_mask is not None and S is not None:
            hist_score_eval = S[eval_mask]

        # ── Phase 3: Uplift-Plots (IMMER für alle Modelle) ──
        # Schnell (~2-5s pro Modell), reine Histogramm/Kurven-Plots ohne
        # Bootstrap-Berechnungen. Unabhängig von Phase 2 (DRTester), damit
        # alle Modelle Qini-Kurve, Uplift-by-Percentile und Treatment-Balance
        # im Report haben.
        eval_T = holdout_data[1] if holdout_data is not None else T
        eval_Y = holdout_data[2] if holdout_data is not None else Y
        for mname, dfp in preds.items():
            # ── Train Many, Evaluate Some: auch Uplift-Plots auf Eval-Subset ──
            if eval_mask is not None and holdout_data is None:
                dfp = dfp.loc[eval_mask].reset_index(drop=True)
                eval_T_sk = T[eval_mask]
                eval_Y_sk = Y[eval_mask]
            else:
                eval_T_sk = eval_T
                eval_Y_sk = eval_Y
            y = dfp["Y"].to_numpy()
            t = dfp["T"].to_numpy()
            if is_mt:
                mt_pred_cols = [c for c in dfp.columns if c.startswith(f"Predictions_{mname}_T")]
                if not mt_pred_cols:
                    continue
                K = len(np.unique(T))
                for k in range(1, K):
                    arm = k
                    arm_scores = dfp[mt_pred_cols[k-1]].to_numpy(dtype=float) if k-1 < len(mt_pred_cols) else None
                    if arm_scores is None:
                        continue
                    arm_mask = (eval_T_sk == 0) | (eval_T_sk == arm)
                    arm_cate = arm_scores[arm_mask]
                    arm_T_bin = (eval_T_sk[arm_mask] == arm).astype(int)
                    arm_Y = eval_Y_sk[arm_mask]
                    try:
                        sk_qini, sk_pct, sk_tb = generate_uplift_plots(arm_cate, arm_T_bin, arm_Y)
                        if not _is_rct:
                            sk_tb = None  # Treatment Balance nur bei RCT aussagekräftig
                        if sk_qini is not None:
                            _log_figure_fast(mlflow, sk_qini, f"uplift_qini__{mname}_T{arm}.png")
                        if sk_pct is not None:
                            _log_figure_fast(mlflow, sk_pct, f"uplift_percentile__{mname}_T{arm}.png")
                        if sk_tb is not None:
                            _log_figure_fast(mlflow, sk_tb, f"treatment_balance__{mname}_T{arm}.png")
                        if hasattr(self, '_report'):
                            label = f"{mname}_T{arm}"
                            for fig, key in [(sk_qini, "uplift_qini"), (sk_pct, "uplift_percentile"), (sk_tb, "treatment_balance")]:
                                if fig is not None:
                                    self._report.add_plot(label, key, fig)
                        for fig in [sk_qini, sk_pct, sk_tb]:
                            if fig is not None:
                                plt.close(fig)
                    except Exception:
                        self._logger.warning("Uplift-Plots für %s T%d fehlgeschlagen.", mname, arm, exc_info=True)
            else:
                pred_col = f"Predictions_{mname}"
                if pred_col not in dfp.columns:
                    continue
                cate_vals = dfp[pred_col].to_numpy(dtype=float)
                try:
                    sk_qini, sk_pct, sk_tb = generate_uplift_plots(cate_vals, eval_T_sk, eval_Y_sk, noise_envelope=self._band_for(len(eval_Y_sk)))
                    if not _is_rct:
                        sk_tb = None  # Treatment Balance nur bei RCT aussagekräftig
                    if sk_qini is not None:
                        _log_figure_fast(mlflow, sk_qini, f"uplift_qini__{mname}.png")
                    if sk_pct is not None:
                        _log_figure_fast(mlflow, sk_pct, f"uplift_percentile__{mname}.png")
                    if sk_tb is not None:
                        _log_figure_fast(mlflow, sk_tb, f"treatment_balance__{mname}.png")
                    if hasattr(self, '_report'):
                        for fig, key in [(sk_qini, "uplift_qini"), (sk_pct, "uplift_percentile"), (sk_tb, "treatment_balance")]:
                            if fig is not None:
                                self._report.add_plot(mname, key, fig)
                    for fig in [sk_qini, sk_pct, sk_tb]:
                        if fig is not None:
                            plt.close(fig)
                except Exception:
                    self._logger.warning("Uplift-Plots für %s fehlgeschlagen.", mname, exc_info=True)

                # ── Score-Redistribution-Plot (nur wenn historischer Score vorhanden) ──
                if hist_score_eval is not None:
                    try:
                        from rubin.evaluation.score_plots import plot_score_redistribution
                        # Orientierung + Sanitization wie im Custom-Qini-/Eval-Pfad:
                        # bei higher_is_better=false muss "Top" des historischen
                        # Scores die NIEDRIGEN Werte meinen — sonst kippt das
                        # Spearman-Vorzeichen und die Redistribution vergleicht
                        # gegen das falsche Ende der historischen Rangliste.
                        from rubin.evaluation.uplift_metrics import orient_historical_score
                        _hist_oriented = orient_historical_score(hist_score_eval, cfg.historical_score.higher_is_better)
                        fig_redist = plot_score_redistribution(cate_vals, _hist_oriented, model_name=mname)
                        _log_figure_fast(mlflow, fig_redist, f"score_redistribution__{mname}.png")
                        if hasattr(self, '_report'):
                            self._report.add_plot(mname, "score_redistribution", fig_redist)
                        plt.close(fig_redist)
                    except Exception:
                        self._logger.warning("Score-Redistribution-Plot für %s fehlgeschlagen.", mname, exc_info=True)

        # ── Segment-Benchmark: "Mini-Oracle" aus deklarierten Segmenten ──
        try:
            self._run_segment_benchmark(cfg, X, T, Y, holdout_data, eval_mask, eval_summary, mlflow, is_mt)
        except Exception:
            self._logger.warning("Segment-Benchmark fehlgeschlagen — Lauf geht ohne Benchmark weiter.", exc_info=True)

        # Historischer Score (nur BT) — hist_score_eval bereits oben berechnet
        if hist_score_eval is not None and is_mt:
            self._logger.info("Historischer Score (S) vorhanden, wird aber bei Multi-Treatment übersprungen.")

        if hist_score_eval is None and getattr(cfg.data_files, "s_file", None):
            self._logger.warning(
                "Historischer Vergleich ENTFÄLLT, obwohl s_file konfiguriert ist (%s) — "
                "der Score konnte nicht geladen werden (siehe frühere Warnung zu Spalte '%s'). "
                "Dadurch fehlen im Report: Zeile im Modellvergleich, historischer Teil der "
                "Heterogenitäts-Sektion und die Vergleichsspalte in 'Qini je Quelldatei'.",
                cfg.data_files.s_file, cfg.historical_score.column,
            )
        if hist_score_eval is not None and not is_mt:
            # Full-Kontext des historischen Scores puffern (orientiert, UNMASKIERT):
            # damit zeigt "Qini je Quelldatei" den historischen Vergleich auch auf
            # Train-only-Dateien bei TMES (Delta-Spalte + Alle-Modelle-Matrix voll).
            try:
                if holdout_data is None and S is not None:
                    from rubin.evaluation.uplift_metrics import orient_historical_score as _orient
                    self._eval_scores_ctx_full[str(cfg.historical_score.name)] = (
                        np.asarray(Y, dtype=float), np.asarray(T),
                        np.asarray(_orient(S, cfg.historical_score.higher_is_better), dtype=float),
                    )
            except Exception:
                self._logger.warning("Full-Kontext des historischen Scores nicht puffer-bar.", exc_info=True)
            eval_summary, policy_values_dict = self._evaluate_historical_score(
                cfg, X, T, Y, holdout_data, preds, hist_score_eval, eval_summary, policy_values_dict, mlflow,
                fitted_tester=fitted_tester_bt, eval_mask=eval_mask)

        if eval_summary:
            def _write_eval(p):
                with open(p, "w", encoding="utf-8") as fh:
                    json.dump(eval_summary, fh, ensure_ascii=False, indent=2)

            _log_temp_artifact(mlflow, _write_eval, "uplift_eval_summary.json")

        return eval_summary, policy_values_dict, fitted_tester_bt

    def _evaluate_bt(self, cfg, X, T, Y, holdout_data, mname, dfp, y, t, tuned_params_by_model, eval_summary, policy_values_dict, mlflow, fitted_tester=None, eval_mask=None):
        """Binary-Treatment: DRTester-Diagnostik-Plots für ein Modell.

        Metriken (Qini, AUUC, etc.) werden bereits in Phase 1 berechnet.
        Diese Methode erzeugt nur die teuren DRTester-Plots (Calibration,
        Qini/TOC mit Bootstrap-CIs) und Uplift-Plots."""
        pred_col = f"Predictions_{mname}"
        if pred_col not in dfp.columns:
            return eval_summary, policy_values_dict

        # X/T/Y für DRTester-Plots: bei eval_mask auf Eval-Zeilen filtern
        use_mask = eval_mask is not None and holdout_data is None
        X_eval = X.loc[eval_mask].reset_index(drop=True) if use_mask else X
        T_eval = T[eval_mask] if use_mask else T
        Y_eval = Y[eval_mask] if use_mask else Y
        dfp_eval = dfp.loc[eval_mask].reset_index(drop=True) if use_mask else dfp

        # Wenn eval_mask aktiv ist, muss der fitted_tester auf das Eval-Subset gefiltert werden
        ft_eval = fitted_tester
        if use_mask and fitted_tester is not None:
            ft_eval = filter_tester_for_mask(fitted_tester, eval_mask, len(X_eval))

        try:
            train_col = f"Train_{mname}"
            cate_train = None
            # Train-CATEs nur verwenden wenn vorhanden und nicht-NaN.
            # Bewusst aus dem VOLLEN dfp (nicht dfp_eval): evaluate_cal nutzt
            # cate_preds_train_ ausschließlich für die Quantil-Cuts
            # (np.quantile) — die Gruppen-Zuordnung läuft über cate_preds_val_.
            # Bei aktiver Eval-Maske (TMES) repräsentiert nur die volle Spalte
            # die Train-Verteilung; eine auf Eval-Zeilen gefilterte Teilmenge
            # würde die Cuts zur Eval-Subpopulation hin verzerren und die
            # Stichprobe grundlos verkleinern. Passt zudem zur Länge von
            # X_train/T_train/Y_train (= volle Daten) unten.
            if train_col in dfp.columns and not np.all(np.isnan(dfp[train_col].to_numpy(dtype=float))):
                cate_train = dfp[train_col].to_numpy(dtype=float)

            bundle = evaluate_cate_with_plots(
                X_val=(holdout_data[0] if holdout_data is not None else X_eval),
                T_val=(holdout_data[1] if holdout_data is not None else T_eval),
                Y_val=(holdout_data[2] if holdout_data is not None else Y_eval),
                cate_preds_val=dfp_eval[pred_col].to_numpy(dtype=float),
                X_train=X if cate_train is not None else None,
                T_train=T if cate_train is not None else None,
                Y_train=Y if cate_train is not None else None,
                cate_preds_train=cate_train, n_groups=10,
                fitted_tester=ft_eval,
                n_bootstrap=getattr(self, '_eval_n_bootstrap', 1000),
                seed=cfg.constants.random_seed,
            )
            policy_values_dict[mname] = bundle.policy_values
            bundle.log_to_mlflow(mlflow, mname, log_temp_artifact_fn=_log_temp_artifact)
            if hasattr(self, '_report'):
                bundle.add_to_report(self._report, mname)
            bundle.close_figures()
        except Exception:
            self._logger.warning("DRTester/Uplift-Plots für %s fehlgeschlagen.", mname, exc_info=True)

        return eval_summary, policy_values_dict

    def _evaluate_mt(self, cfg, X, T, Y, holdout_data, mname, dfp, y, t, tuned_params_by_model, eval_summary, policy_values_dict, mlflow, fitted_testers=None, eval_mask=None):
        """Multi-Treatment: DRTester-Diagnostik-Plots für ein Modell.

        Metriken (per-Arm Qini, AUUC, globaler Policy Value) werden bereits
        in Phase 1 berechnet. Diese Methode erzeugt nur die teuren
        DRTester-Plots pro Treatment-Arm und Uplift-Plots."""

        # eval_mask: auf Eval-Subset filtern (wie bei _evaluate_bt)
        use_mask = eval_mask is not None and holdout_data is None
        if use_mask:
            dfp = dfp.loc[eval_mask].reset_index(drop=True)
            X = X.loc[eval_mask].reset_index(drop=True)
            T = T[eval_mask]
            Y = Y[eval_mask]

        mt_pred_cols = [c for c in dfp.columns if c.startswith(f"Predictions_{mname}_T")]
        if not mt_pred_cols:
            return eval_summary, policy_values_dict

        scores_2d = dfp[mt_pred_cols].to_numpy()

        try:
            n_effects = scores_2d.shape[1]
            for k in range(n_effects):
                arm = k + 1
                arm_scores = scores_2d[:, k]
                try:
                    eval_X = (holdout_data[0] if holdout_data is not None else X)
                    eval_T = (holdout_data[1] if holdout_data is not None else T)
                    eval_Y = (holdout_data[2] if holdout_data is not None else Y)
                    arm_mask = (eval_T == 0) | (eval_T == arm)
                    arm_X = eval_X.loc[eval_X.index[arm_mask]].copy()
                    arm_T = (eval_T[arm_mask] == arm).astype(int)
                    arm_Y = eval_Y[arm_mask]
                    arm_cate = arm_scores[arm_mask]

                    train_col = f"Train_{mname}_T{arm}"
                    cate_train, arm_X_train, arm_T_train, arm_Y_train = None, None, None, None
                    if holdout_data is not None and train_col in dfp.columns and not np.all(np.isnan(dfp[train_col].to_numpy(dtype=float))):
                        train_mask = (T == 0) | (T == arm)
                        cate_train = dfp[train_col].to_numpy(dtype=float)[train_mask]
                        arm_X_train = X.iloc[np.where(train_mask)[0]].copy()
                        arm_T_train = (T[train_mask] == arm).astype(int)
                        arm_Y_train = Y[train_mask]

                    # Pre-fitted DRTester für diesen Arm verwenden (wenn vorhanden)
                    arm_tester = (fitted_testers or {}).get(arm)
                    bundle = evaluate_cate_with_plots(
                        X_val=arm_X, T_val=arm_T, Y_val=arm_Y, cate_preds_val=arm_cate,
                        X_train=arm_X_train, T_train=arm_T_train, Y_train=arm_Y_train,
                        cate_preds_train=cate_train, n_groups=10,
                        fitted_tester=arm_tester,
                        n_bootstrap=getattr(self, '_eval_n_bootstrap', 1000),
                        seed=cfg.constants.random_seed,
                    )
                    arm_label = f"{mname}_T{arm}"
                    policy_values_dict[arm_label] = bundle.policy_values
                    bundle.log_to_mlflow(mlflow, arm_label, log_temp_artifact_fn=_log_temp_artifact)
                    if hasattr(self, '_report'):
                        bundle.add_to_report(self._report, arm_label)
                    bundle.close_figures()
                except Exception:
                    self._logger.warning("DRTester-Plots für %s T%d fehlgeschlagen.", mname, arm, exc_info=True)
        except Exception:
            self._logger.warning("DRTester-Plots für %s fehlgeschlagen.", mname, exc_info=True)

        return eval_summary, policy_values_dict

    def _compute_qini_noise_band(self, cfg, X, T, Y, holdout_data, eval_mask, mlflow, is_mt):
        """Permutations-Nullband des Qini auf dem Eval-Kontext berechnen.

        Hängt nur von (y, t, n) ab und gilt für ALLE Scores dieses Laufs
        (Modelle, historischer Score, Segment-Benchmark). Bei Gruppen-CV wird
        gruppenweise permutiert. Ergebnis: self._qini_null_band (mit
        Kurven-Envelope für die Plots), mlflow-Metriken, Report-Info."""
        self._qini_null_band = None
        _ev_cfg = getattr(cfg, "evaluation", None)
        if is_mt or _ev_cfg is None or not getattr(_ev_cfg, "qini_noise_band", False):
            return
        try:
            from rubin.evaluation.uplift_metrics import qini_null_band
            if holdout_data is not None:
                _nb_y, _nb_t, _nb_g = holdout_data[2], holdout_data[1], None
            elif eval_mask is not None:
                _nb_y, _nb_t = Y[eval_mask], T[eval_mask]
                _g = getattr(self, "_groups", None)
                _nb_g = _g[np.asarray(eval_mask).astype(bool)] if _g is not None and len(_g) == len(Y) else None
            else:
                _nb_y, _nb_t = Y, T
                _nb_g = getattr(self, "_groups", None)
            self._qini_null_band = qini_null_band(
                _nb_y, _nb_t,
                n_permutations=int(getattr(_ev_cfg, "qini_noise_permutations", 200)),
                groups=_nb_g, seed=int(cfg.constants.random_seed),
            )
            _nb = self._qini_null_band
            self._logger.info(
                "Qini-Rauschband (Permutations-Null, B=%d%s): sd=%.5f, 95%%-Band [%.5f, %.5f] "
                "auf n=%d Eval-Zeilen — Qini-Werte innerhalb des Bands sind von Zufall "
                "nicht unterscheidbar.",
                _nb["n_permutations"], ", gruppenweise" if _nb["grouped"] else "",
                _nb["sd"], _nb["lo"], _nb["hi"], _nb["n"],
            )
            mlflow.log_metric("qini_noise_sd", _nb["sd"])
            mlflow.log_metric("qini_noise_lo", _nb["lo"])
            mlflow.log_metric("qini_noise_hi", _nb["hi"])
            if hasattr(self, "_report"):
                self._report.qini_noise_info = {
                    "sd": _nb["sd"], "lo": _nb["lo"], "hi": _nb["hi"],
                    "n": _nb["n"], "n_permutations": _nb["n_permutations"],
                    "grouped": _nb["grouped"], "n_groups": _nb["n_groups"],
                }
        except Exception:
            self._logger.warning("Qini-Rauschband fehlgeschlagen — Lauf geht ohne Band weiter.", exc_info=True)

    def _band_for(self, n):
        """Qini-Rauschband, wenn es zum Kontext der Länge n gehört (sonst None)."""
        band = getattr(self, "_qini_null_band", None)
        return band if (band is not None and band.get("n") == int(n)) else None

    def _run_segment_benchmark(self, cfg, X, T, Y, holdout_data, eval_mask, eval_summary, mlflow, is_mt):
        """Segment-Benchmark bewerten (siehe rubin/evaluation/segment_benchmark.py).

        Ehrlichkeits-Regeln: Segment-ATEs kommen NIE aus den Eval-Zeilen —
        cross: out-of-fold; TMES: aus den Train-Zeilen (~eval_mask);
        external: aus den Trainingsdaten. Der Score läuft danach durch die
        normale Eval-Strecke (eval_summary, _eval_scores_ctx → per-File-Qini,
        Vergleichsplots)."""
        _ev_cfg = getattr(cfg, "evaluation", None)
        cols_req = list(getattr(_ev_cfg, "benchmark_segments", None) or []) if _ev_cfg is not None else []
        if not cols_req:
            return
        if is_mt:
            self._logger.info("Segment-Benchmark übersprungen: Multi-Treatment wird (noch) nicht unterstützt.")
            return
        from rubin.evaluation.segment_benchmark import (
            fit_segment_benchmark, fit_score_segment_benchmark_oof,
            resolve_benchmark_columns, score_segment_benchmark)
        bench_name = str(getattr(_ev_cfg, "benchmark_name", "segment_benchmark"))
        max_levels = int(getattr(_ev_cfg, "benchmark_max_levels", 25))
        min_rows = int(getattr(_ev_cfg, "benchmark_min_rows", 20))
        min_effect = float(getattr(_ev_cfg, "benchmark_min_effect", 0.0) or 0.0)
        seed = int(cfg.constants.random_seed)
        groups = getattr(self, "_groups", None)
        if groups is not None and len(groups) != len(Y):
            groups = None

        def _seg_source(df, buffer):
            """Schmales DataFrame der angefragten Benchmark-Spalten.

            Spalten kommen aus df; fehlt eine (z. B. von der Feature-Selektion
            entfernt), wird sie aus dem VOR der Selektion gesicherten Puffer
            ergänzt (zeilengleich, da die Selektion nur Spalten entfernt)."""
            parts, restored = {}, []
            by_up = {str(c).upper(): c for c in df.columns}
            buf_up = {str(c).upper(): c for c in (buffer.columns if buffer is not None else [])}
            for name in cols_req:
                u = str(name).upper()
                if u in by_up:
                    parts[by_up[u]] = df[by_up[u]]
                elif u in buf_up and buffer is not None and len(buffer) == len(df):
                    parts[buf_up[u]] = buffer[buf_up[u]]
                    restored.append(buf_up[u])
            src = pd.DataFrame(parts, index=df.index) if parts else None
            return src, restored

        src_train, restored = _seg_source(X, getattr(self, "_bench_seg_train_df", None))
        if restored:
            self._logger.info(
                "Segment-Benchmark: Spalte(n) %s wurden von der Feature-Selektion aus X entfernt — "
                "für den Benchmark aus dem Original-X wiederhergestellt (der Benchmark braucht sie "
                "nur zum Segmentieren). Sollen sie auch MODELL-Feature bleiben, gehören sie in "
                "feature_selection.always_keep.", restored,
            )
        if src_train is None:
            self._logger.warning("Segment-Benchmark entfällt: keine der Spalten %s in X oder im Puffer gefunden.", cols_req)
            return
        cols, skipped = resolve_benchmark_columns(cols_req, list(src_train.columns), max_levels, src_train)
        for sk in skipped:
            self._logger.warning("Segment-Benchmark: Spalte '%s' übersprungen (%s).", sk["column"], sk["reason"])
        if not cols:
            self._logger.warning("Segment-Benchmark entfällt: keine der Spalten %s nutzbar.", cols_req)
            return

        if holdout_data is not None:
            # External: fit auf Train, score auf Holdout (Spalten dort nötig —
            # das Feature-Alignment kann sie entfernt haben → Eval-Puffer)
            src_eval, restored_ev = _seg_source(holdout_data[0], getattr(self, "_bench_seg_eval_df", None))
            if restored_ev:
                self._logger.info("Segment-Benchmark: Spalte(n) %s im Eval-Datensatz aus dem Original-Eval-X wiederhergestellt.", restored_ev)
            miss = [c for c in cols if src_eval is None or c not in src_eval.columns]
            if miss:
                self._logger.warning("Segment-Benchmark entfällt: Spalten %s fehlen im Eval-Datensatz.", miss)
                return
            bench = fit_segment_benchmark(src_train[cols], T, Y, columns=cols, groups=groups, min_rows=min_rows, min_effect=min_effect)
            if bench is None:
                return
            score = score_segment_benchmark(bench, src_eval[cols])
            eval_y, eval_t = np.asarray(holdout_data[2]), np.asarray(holdout_data[1])
            mode = "external"
        elif eval_mask is not None:
            _m = np.asarray(eval_mask).astype(bool)
            g_tr = groups[~_m] if groups is not None else None
            bench = fit_segment_benchmark(src_train[cols].loc[~_m], T[~_m], Y[~_m], columns=cols, groups=g_tr, min_rows=min_rows, min_effect=min_effect)
            if bench is None:
                return
            score = score_segment_benchmark(bench, src_train[cols].loc[_m])
            eval_y, eval_t = np.asarray(Y[_m]), np.asarray(T[_m])
            mode = "tmes"
        else:
            score, bench = fit_score_segment_benchmark_oof(
                src_train[cols], T, Y, columns=cols, groups=groups,
                n_splits=int(getattr(cfg.data_processing, "cross_validation_splits", 5)),
                seed=seed, min_rows=min_rows, min_effect=min_effect)
            if bench is None or score is None:
                return
            eval_y, eval_t = np.asarray(Y), np.asarray(T)
            mode = "cross"

        score = np.asarray(score, dtype=float)
        curve_b = uplift_curve(y=eval_y, t=eval_t, score=score)
        self._eval_scores_ctx[bench_name] = (eval_y, eval_t, score)
        eval_summary[bench_name] = {
            "qini": float(qini_coefficient(curve_b)),
            "auuc": float(auuc(curve_b)),
            "uplift_at_10pct": float(uplift_at_k(curve_b, k_fraction=0.10)),
            "uplift_at_20pct": float(uplift_at_k(curve_b, k_fraction=0.20)),
            "uplift_at_50pct": float(uplift_at_k(curve_b, k_fraction=0.50)),
        }
        if getattr(cfg, "study_type", "rct") == "rct":
            # Tie-feste Top-50%-Politik (Begründung: siehe historischer Score)
            from rubin.evaluation.uplift_metrics import tiebreak_jitter
            _rng_b = np.random.default_rng(42)
            _order_b = np.argsort(-(score + tiebreak_jitter(score, _rng_b)))
            _tmask = np.zeros(len(score))
            _tmask[_order_b[: len(score) // 2]] = 1.0
            eval_summary[bench_name]["policy_value"] = float(policy_value(y=eval_y, t=eval_t, score=_tmask, threshold=0.5))
        for key, val in eval_summary[bench_name].items():
            short = {"uplift_at_10pct": "uplift10", "uplift_at_20pct": "uplift20", "uplift_at_50pct": "uplift50"}.get(key, key)
            mlflow.log_metric(f"{short}__{bench_name}", val)
        self._logger.info(
            "Segment-Benchmark '%s' (%s, Spalten %s, %d Segmente, tau²=%.3g%s): Qini=%.5f — "
            "so viel Ranking-Ausbeute steckt in der bloßen Kenntnis dieser Segmente; "
            "der ehrliche Deckel für die Modelle.",
            bench_name, mode, cols, bench.n_segments, bench.tau2,
            "" if bench.heterogeneity_detected else " → keine belegbare Heterogenität, Score ≈ konstant",
            eval_summary[bench_name]["qini"],
        )
        # T-Raten-Drift über die Segmente (nur RCT relevant): balance_treatments
        # gleicht Treatment-Raten nur ZWISCHEN DATEIEN aus — Drift über
        # inhaltliche Segmente (Realfall: 0.74-0.79 über Score-Klassen) bleibt
        # davon unberührt und bedeutet: kein einheitlich randomisiertes Design
        # über diese Segmente. Diff-in-Means JE Segment bleibt intern valide,
        # aber gepoolte Metriken (ATE, Qini) mischen Designs.
        t_rate_drift = None
        try:
            _tr = [r["t_rate"] for r in bench.table if r.get("estimable") and isinstance(r.get("t_rate"), (int, float))]
            if len(_tr) >= 2:
                t_rate_drift = float(max(_tr) - min(_tr))
                if getattr(cfg, "study_type", "rct") == "rct" and t_rate_drift > 0.03:
                    self._logger.warning(
                        "Segment-Benchmark '%s': Treatment-Raten driften über die Segmente "
                        "um %.1fpp (%.3f bis %.3f). Das ist KEIN einheitlich randomisiertes "
                        "Design über diese Segmente — balance_treatments (DataPrep) gleicht "
                        "nur zwischen DATEIEN aus, nicht zwischen Segmenten. Diff-in-Means je "
                        "Segment bleibt intern valide; gepoolte Metriken mischen Designs. "
                        "Bei starkem Drift study_type='observational' (Propensity-Korrektur) erwägen.",
                        bench_name, t_rate_drift * 100, min(_tr), max(_tr),
                    )
        except Exception:
            self._logger.debug("T-Raten-Drift-Check übersprungen.", exc_info=True)
        # Forest-Plot (Priorisierung/Depriorisierung auf einen Blick) → mlflow + Report
        _forest_b64 = None
        try:
            import base64, io
            import matplotlib.pyplot as _plt
            from rubin.evaluation.evaluation_plots import generate_segment_forest_plot
            _fig_f = generate_segment_forest_plot(bench.table, bench.global_ate, min_effect)
            if _fig_f is not None:
                _log_figure_fast(mlflow, _fig_f, f"segment_forest__{bench_name}.png")
                _buf = io.BytesIO()
                _fig_f.savefig(_buf, format="png", dpi=110, bbox_inches="tight")
                _forest_b64 = base64.b64encode(_buf.getvalue()).decode("ascii")
                _plt.close(_fig_f)
        except Exception:
            self._logger.warning("Segment-Forest-Plot fehlgeschlagen.", exc_info=True)

        _summary = {
            "name": bench_name, "mode": mode, "columns": cols,
            "skipped_columns": skipped, "n_segments": bench.n_segments,
            "tau2": bench.tau2, "heterogeneity_detected": bench.heterogeneity_detected,
            "q_stat": bench.q_stat, "q_pvalue": bench.q_pvalue,
            "t_rate_drift": t_rate_drift,
            "restored_after_fs": restored,
            "min_effect": min_effect,
            "forest_plot": _forest_b64,
            "global_ate": bench.global_ate, "grouped": groups is not None,
            "qini": eval_summary[bench_name]["qini"],
            "table": [
                {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}
                for r in bench.table[:40]
            ],
        }
        self._segment_benchmark_summary = _summary
        if hasattr(self, "_report"):
            self._report.segment_benchmark_info = _summary

    def _plot_hist_uplift_basics(self, hist_name, hist_score, eval_y, eval_t, is_rct, mlflow):
        """Standard-Uplift-Plots (Qini-Kurve, Uplift-by-Percentile, bei RCT
        Treatment-Balance) für den HISTORISCHEN Score — bundle-unabhängig,
        damit der Score im Report eine vollwertige Plot-Karte hat, auch wenn
        der DRTester-Block scheitert (realer Vorfall: historischer Score ohne
        jeden Analyseplot im Report)."""
        import matplotlib.pyplot as plt
        try:
            _bf = getattr(self, "_band_for", None)  # Methoden-Harness-Tests nutzen SimpleNamespace-self
            sk_qini, sk_pct, sk_tb = generate_uplift_plots(np.asarray(hist_score, dtype=float), np.asarray(eval_t), np.asarray(eval_y), noise_envelope=_bf(len(np.asarray(eval_y))) if _bf else None)
            if not is_rct:
                sk_tb = None
            for fig, key in [(sk_qini, "uplift_qini"), (sk_pct, "uplift_percentile"), (sk_tb, "treatment_balance")]:
                if fig is None:
                    continue
                _log_figure_fast(mlflow, fig, f"{key}__{hist_name}.png")
                if hasattr(self, '_report'):
                    self._report.add_plot(hist_name, key, fig)
                plt.close(fig)
        except Exception:
            self._logger.warning("Uplift-Plots für historischen Score %s fehlgeschlagen.", hist_name, exc_info=True)

    def _plot_models_vs_hist_qini(self, preds, hist_score, hist_name, eval_mask, mlflow):
        """Custom-Qini "Modell vs. historischer Score" je Modell — eigener
        Fehler-Scope pro Modell, entkoppelt vom DRTester-Block."""
        import matplotlib.pyplot as plt
        from rubin.evaluation.score_plots import plot_custom_qini_curve
        for mname, dfp in preds.items():
            pred_col = f"Predictions_{mname}"
            if pred_col not in dfp.columns:
                continue
            try:
                dfp_cmp = dfp.loc[eval_mask].reset_index(drop=True) if eval_mask is not None else dfp
                df_cmp = pd.DataFrame({
                    "Y": dfp_cmp["Y"].to_numpy(), "T": dfp_cmp["T"].to_numpy(),
                    mname: dfp_cmp[pred_col].to_numpy(dtype=float), hist_name: hist_score,
                })
                fig, ax = plt.subplots(figsize=(10, 6))
                _bf = getattr(self, "_band_for", None)
                plot_custom_qini_curve(data=df_cmp, causal_score_label=mname, affinity_score_label=hist_name, ax=ax, relative_axes=True, noise_envelope=_bf(len(df_cmp)) if _bf else None)
                _log_figure_fast(mlflow, fig, f"custom_qini__{mname}_vs_{hist_name}.png")
                if hasattr(self, '_report'):
                    self._report.add_plot(mname, f"qini_vs_{hist_name}", fig)
                plt.close(fig)
            except Exception:
                self._logger.warning("Qini-Vergleich vs. historischen Score für %s fehlgeschlagen.", mname, exc_info=True)

    def _evaluate_historical_score(self, cfg, X, T, Y, holdout_data, preds, hist_score_eval, eval_summary, policy_values_dict, mlflow, fitted_tester=None, eval_mask=None):
        """Vergleich der kausalen Modelle gegen einen historischen Score."""
        import matplotlib.pyplot as plt
        from rubin.utils.plot_theme import apply_rubin_theme
        apply_rubin_theme()

        hist_name = cfg.historical_score.name
        from rubin.evaluation.uplift_metrics import orient_historical_score
        hist_score = orient_historical_score(hist_score_eval, cfg.historical_score.higher_is_better)


        # Bei eval_mask: X/T/Y auf Eval-Subset filtern (hist_score ist bereits gefiltert)
        use_mask = eval_mask is not None and holdout_data is None
        # External-Eval: X_val muss der HOLDOUT-Datensatz sein, nicht das
        # Trainings-X (sonst Längen-Mismatch im DRTester-Zweig → der lief bei
        # validate_on=external immer in die Fallback-Warnung; realer Befund).
        if holdout_data is not None:
            eval_X = holdout_data[0]
        else:
            eval_X = X.loc[eval_mask].reset_index(drop=True) if use_mask else X
        eval_y = holdout_data[2] if holdout_data is not None else (Y[eval_mask] if use_mask else Y)
        eval_t = holdout_data[1] if holdout_data is not None else (T[eval_mask] if use_mask else T)

        # ── Plausibilitäts-Guards für den historischen Score (reale Vorfälle:
        # upstream imputierter "Mittelwert pro Score"-Block und invers skalierte
        # Rang-Scores beim Default higher_is_better=true) ──
        try:
            from rubin.evaluation.uplift_metrics import historical_score_anomalies
            _diag = historical_score_anomalies(
                hist_score, eval_y, eval_t,
                higher_is_better=cfg.historical_score.higher_is_better,
            )
            if _diag["dominance_suspect"]:
                self._logger.warning(
                    "Historischer Score '%s': Der Einzelwert %.6g stellt %.0f%% aller Zeilen "
                    "(%d von %d) — typisch ein upstream imputierter Mittelwert/Default für "
                    "Zeilen OHNE echten Score. Dieser Block ist im Ranking unsortierbar und "
                    "DECKELT den Qini des historischen Scores strukturell; auch das Qini-"
                    "Potenzial der Gesamtpopulation sinkt entsprechend. Empfehlung: score-lose "
                    "Zeilen upstream als fehlend lassen oder den Vergleich zusätzlich auf "
                    "Zeilen mit echtem Score lesen.",
                    hist_name, _diag["dominant_value"], _diag["dominant_share"] * 100,
                    _diag["dominant_count"], len(hist_score),
                )
            if _diag["orientation_suspect"]:
                self._logger.warning(
                    "Historischer Score '%s': Nach Orientierung (higher_is_better=%s) "
                    "korreliert der Score in der Kontrollgruppe NEGATIV mit dem Outcome "
                    "(r=%.3f, n=%d). Bei Affinitäts-/Response-Scores spricht das für eine "
                    "verkehrte Orientierung — bitte historical_score.higher_is_better "
                    "prüfen (Rang-Scores mit '1 = beste Klasse' brauchen false). Qini/AUUC "
                    "des historischen Scores wären sonst systematisch zu schlecht.",
                    hist_name, cfg.historical_score.higher_is_better,
                    _diag["control_corr"], _diag["control_n"],
                )
        except Exception:
            self._logger.debug("Hist-Score-Guards übersprungen.", exc_info=True)

        curve_h = uplift_curve(y=eval_y, t=eval_t, score=hist_score)
        self._eval_scores_ctx[hist_name] = (np.asarray(eval_y), np.asarray(eval_t), np.asarray(hist_score, dtype=float))
        eval_summary[hist_name] = {
            "qini": float(qini_coefficient(curve_h)),
            "auuc": float(auuc(curve_h)),
            "uplift_at_10pct": float(uplift_at_k(curve_h, k_fraction=0.10)),
            "uplift_at_20pct": float(uplift_at_k(curve_h, k_fraction=0.20)),
            "uplift_at_50pct": float(uplift_at_k(curve_h, k_fraction=0.50)),
        }
        # Standard-Uplift-Plots für den historischen Score — bewusst VOR dem
        # DRTester-Block und mit eigenem Fehler-Scope (bundle-unabhängig).
        self._plot_hist_uplift_basics(hist_name, hist_score, eval_y, eval_t,
                                      getattr(cfg, "study_type", "rct") == "rct", mlflow)
        if getattr(cfg, "study_type", "rct") == "rct":
            # Politik-Schwelle für den historischen Score: Median statt 0.
            # threshold=0.0 ist nur für CATE-Skalen sinnvoll (natürlicher
            # Nullpunkt "positiver Effekt"). Historische Scores haben keinen:
            # rein positive Scores behandelten bisher ALLE (PV = ATE,
            # nichtssagend), invertierte lower-better-Scores NIEMANDEN
            # (PV = 0, irreführender Champion-Vorsprung im Report). Die
            # Median-Politik "behandle die bessere Hälfte" ist orientierungs-
            # symmetrisch und mit uplift_at_50pct interpretierbar verwandt.
            # Tie-feste Top-50%-Politik: Bei diskreten Scores kann ein
            # Median-Threshold degenerieren (dominante Klasse am schlechten
            # Ende mit >=50% Masse → ">= Median" behandelt ALLE). Daher wird
            # die Politik direkt über die Rangliste definiert — mit demselben
            # seed-fixierten Tie-Jitter wie die Uplift-Kurven, wodurch die
            # behandelte Menge exakt die obere Hälfte ist und policy_value
            # konsistent zu uplift_at_50pct bleibt.
            from rubin.evaluation.uplift_metrics import tiebreak_jitter
            _rng_h = np.random.default_rng(42)
            _order_h = np.argsort(-(hist_score + tiebreak_jitter(hist_score, _rng_h)))
            _treat_mask = np.zeros(len(hist_score))
            _treat_mask[_order_h[: len(hist_score) // 2]] = 1.0
            eval_summary[hist_name]["policy_value"] = float(policy_value(y=eval_y, t=eval_t, score=_treat_mask, threshold=0.5))
        for key, val in eval_summary[hist_name].items():
            short = {"uplift_at_10pct": "uplift10", "uplift_at_20pct": "uplift20", "uplift_at_50pct": "uplift50"}.get(key, key)
            mlflow.log_metric(f"{short}__{hist_name}", val)

        # Distribution-Plot für historischen Score
        try:
            fig_dist = generate_cate_distribution_plot(
                cate_preds_val=hist_score, model_name=hist_name,
            )
            if fig_dist is not None:
                _log_figure_fast(mlflow, fig_dist, f"distribution__{hist_name}.png")
                if hasattr(self, '_report'):
                    self._report.add_plot(hist_name, "cate_distribution", fig_dist)
                plt.close(fig_dist)
        except Exception:
            self._logger.warning("Distribution-Plot für %s fehlgeschlagen.", hist_name, exc_info=True)

        try:
            # Bei eval_mask: fitted_tester filtern
            ft_hist = fitted_tester
            if use_mask and fitted_tester is not None:
                ft_hist = filter_tester_for_mask(fitted_tester, eval_mask, len(eval_X))

            # Train-Daten: immer voller Datensatz (wie in der funktionierenden Version)
            if ft_hist is not None:
                bundle_h = evaluate_cate_with_plots(
                    fitted_tester=ft_hist,
                    X_val=eval_X, T_val=eval_t, Y_val=eval_y,
                    cate_preds_val=hist_score,
                    X_train=X, T_train=T, Y_train=Y,
                    cate_preds_train=hist_score if not use_mask else None,
                    n_groups=10,
                    n_bootstrap=getattr(self, '_eval_n_bootstrap', 1000),
                    seed=cfg.constants.random_seed,
                )
            else:
                # Fallback: eigene Nuisance fitten
                params_y = dict(cfg.base_learner.fixed_params or {})
                params_t = dict(cfg.base_learner.fixed_params or {})
                pj = 1 if cfg.constants.parallel_level <= 1 else -1
                model_reg = build_base_learner(cfg.base_learner.type, params_y, seed=cfg.constants.random_seed, task="classifier", parallel_jobs=pj)
                if getattr(cfg, "study_type", "rct") == "rct":
                    from sklearn.dummy import DummyClassifier
                    model_prop = DummyClassifier(strategy="prior")  # RCT: Design-Propensity (s. Haupt-Pfad)
                    self._logger.info("DRTester (Fallback-Pfad): RCT-Modus → konstante Propensity (DummyClassifier prior).")
                else:
                    model_prop = build_base_learner(cfg.base_learner.type, params_t, seed=cfg.constants.random_seed, task="classifier", parallel_jobs=pj)
                bundle_h = evaluate_cate_with_plots(
                    model_regression=model_reg, model_propensity=model_prop,
                    X_val=eval_X, T_val=eval_t, Y_val=eval_y,
                    cate_preds_val=hist_score,
                    X_train=X, T_train=T, Y_train=Y,
                    cate_preds_train=hist_score,
                    n_groups=10,
                    n_bootstrap=getattr(self, '_eval_n_bootstrap', 1000),
                    seed=cfg.constants.random_seed,
                )
            policy_values_dict[hist_name] = bundle_h.policy_values
            bundle_h.log_to_mlflow(mlflow, hist_name, log_temp_artifact_fn=_log_temp_artifact)
            if hasattr(self, '_report'):
                bundle_h.add_to_report(self._report, hist_name)
            bundle_h.close_figures()

        except Exception:
            self._logger.warning("DRTester/Uplift-Plots für historischen Score fehlgeschlagen.", exc_info=True)
        # Je-Modell-Vergleichsplots UNABHÄNGIG vom DRTester-Block erzeugen:
        # Ein bundle_h-Fehler (Bootstrap/Tester) darf nicht alle
        # "Modell vs. historisch"-Qini-Plots mitreißen (realer Vorfall:
        # Vergleich erschien nur beim SurrogateTree, dessen Block eigenständig ist).
        self._plot_models_vs_hist_qini(preds, hist_score, hist_name, eval_mask if use_mask else None, mlflow)

        try:
            hist_pv = policy_values_dict.get(hist_name)
            if (hist_pv is not None and len(hist_pv) > 0
                    and hasattr(hist_pv, 'columns') and "policy_value" in hist_pv.columns
                    and len(policy_values_dict) > 1):
                figs = policy_value_comparison_plots(policy_values_dict, comparison_model_name=hist_name)
                for model_name, fig in figs.items():
                    _log_figure_fast(mlflow, fig, f"policy_compare__{model_name}_vs_{hist_name}.png")
                    if hasattr(self, '_report'):
                        self._report.add_plot(model_name, f"policy_compare_vs_{hist_name}", fig)
                    plt.close(fig)
        except Exception:
            self._logger.warning("Policy-Value-Vergleich fehlgeschlagen.", exc_info=True)

        return eval_summary, policy_values_dict

    # ------------------------------------------------------------------
    # Surrogate-Einzelbaum (Teacher-Learner)
    # ------------------------------------------------------------------

    def _determine_champion(self, cfg, eval_summary, models):
        """Ermittelt den Champion-Modellnamen anhand der Konfiguration und eval_summary.

        Wird vor dem Bundle-Export aufgerufen, damit der Surrogate-Einzelbaum
        den Champion bereits kennt. Nur Einträge, die auch in `models` existieren,
        werden als Kandidaten betrachtet (historische Scores, Surrogates etc. ausgeschlossen)."""
        manual = (getattr(cfg.selection, "manual_champion", None) or "").strip() or None
        if manual and manual in models:
            return manual

        _exclude = {SURROGATE_MODEL_NAME}
        entries = [
            ModelEntry(name=name, artifact_path=f"models/{name}.pkl", metrics=float_metrics(metrics or {}))
            for name, metrics in eval_summary.items()
            if name not in _exclude and name in models
        ]
        champion = choose_champion(entries, metric=cfg.selection.metric, higher_is_better=cfg.selection.higher_is_better)
        if champion is None and entries:
            champion = entries[0].name
        return champion

    def _compute_per_file_qini(self, cfg, champion_name):
        """Qini + Raten je Quelldatei für den Champion — nur wenn DataPrep
        eine file_source.parquet neben den X/Y/T-Artefakten abgelegt hat
        (mehrere Eingangsdateien) und die Länge zum Eval-Kontext passt."""
        import os
        ctx = getattr(self, "_eval_scores_ctx", {}) or {}
        if champion_name not in ctx:
            self._logger.info("Je-Datei-Qini übersprungen: Champion '%s' nicht im Eval-Score-Kontext (z.B. Multi-Treatment oder Modell ohne Predictions).", champion_name)
            return {}
        # External-Eval: Die Metriken laufen auf dem Holdout-Datensatz — die
        # file_source-Zuordnung beschreibt aber die TRAININGS-Dateien. Eine
        # Aufschlüsselung wäre semantisch falsch → Sektion bewusst aus.
        try:
            if str(getattr(cfg.data_processing, "validate_on", "cross")).lower() == "external":
                self._logger.info("Je-Datei-Qini übersprungen: validate_on=external (Metriken laufen auf dem Holdout, die Zuordnung beschreibt Trainingsdateien).")
                return {}
        except Exception:
            pass
        y, t, score = ctx[champion_name]
        _x_dir = os.path.dirname(str(cfg.data_files.x_file)) or "."
        _cands = [os.path.join(_x_dir, "file_source.parquet")]
        _mask_p = str(getattr(cfg.data_files, "eval_mask_file", "") or "")
        if _mask_p:
            _cands.append(os.path.join(os.path.dirname(_mask_p) or ".", "file_source.parquet"))
        fs_path = next((p for p in _cands if os.path.exists(p)), None)
        if fs_path is None:
            self._logger.info("Je-Datei-Qini übersprungen: file_source.parquet nicht gefunden (gesucht: %s) — DataPrep vor dem Feature-Update, nur eine Eingangsdatei, oder eigene Ausgabepfade ohne Nebenartefakte.", _cands)
            return {}
        fs = pd.read_parquet(fs_path)["file_source"].astype(str).to_numpy()
        fs_full, tmes_mask = fs, None
        if len(fs) != len(y):
            _mask = getattr(self, "_eval_scores_mask", None)
            if _mask is not None and len(_mask) == len(fs) and int(_mask.sum()) == len(y):
                # TMES: Eval-Arrays sind das Masken-Subset — Zuordnung darauf
                # ausrichten; Train-only-Dateien werden unten aus dem vollen
                # OOF-Kontext ergänzt (Rolle "Training").
                tmes_mask = _mask
                fs = fs[_mask]
            else:
                self._logger.info("Je-Datei-Qini: Längen-Mismatch file_source=%d vs eval=%d — übersprungen.", len(fs), len(y))
                return {}
        from rubin.evaluation.uplift_metrics import per_file_qini_rows
        rows = per_file_qini_rows(y, t, score, fs)
        role_eval = tmes_mask is not None
        for r in rows:
            r["role"] = ("Evaluation" if role_eval else "")
        if tmes_mask is not None:
            # Train-only-Dateien: Qini auf ihren OOF-Zeilen (= CV-Metrik),
            # klar als "Training" gekennzeichnet; GESAMT bleibt Eval-basiert.
            full = (getattr(self, "_eval_scores_ctx_full", {}) or {}).get(champion_name)
            if full is not None and len(full[0]) == len(fs_full):
                yf, tf, sf = full
                train_fs = fs_full[~tmes_mask]
                if len(train_fs):
                    tr_rows = per_file_qini_rows(yf[~tmes_mask], tf[~tmes_mask], sf[~tmes_mask], train_fs)
                    tr_rows = [r for r in tr_rows if r["file"] != "GESAMT"]
                    for r in tr_rows:
                        r["role"] = "Training"
                    rows = [r for r in rows if r["file"] != "GESAMT"] + tr_rows + [r for r in rows if r["file"] == "GESAMT"]
        self._logger.info("Je-Datei-Qini (Champion %s): %s", champion_name,
                          {r["file"]: (round(r["qini"], 4) if r["qini"] is not None else None) for r in rows})
        # Zusätzlich: Qini je Datei für ALLE bewerteten Scores (Modelle + ggf.
        # historischer Score) — für die Vergleichsspalte und die Detail-Tabelle.
        models: dict = {}
        full_ctx = getattr(self, "_eval_scores_ctx_full", {}) or {}
        for name, (yy, tt, ss) in ctx.items():
            if len(yy) != len(fs):
                continue
            models[name] = {r["file"]: r["qini"] for r in per_file_qini_rows(yy, tt, ss, fs)}
            if tmes_mask is not None and name in full_ctx and len(full_ctx[name][0]) == len(fs_full):
                yf, tf, sf = full_ctx[name]
                for r in per_file_qini_rows(yf[~tmes_mask], tf[~tmes_mask], sf[~tmes_mask], fs_full[~tmes_mask]):
                    if r["file"] != "GESAMT":
                        models[name][r["file"]] = r["qini"]
        hist_name = ""
        try:
            if getattr(cfg.historical_score, "name", None) and cfg.historical_score.name in models:
                hist_name = str(cfg.historical_score.name)
        except Exception:
            pass
        return {"rows": rows, "models": models, "hist_name": hist_name, "champion": champion_name}

    def _compute_heterogeneity_assessment(self, cfg, eval_summary, champion_name):
        """Bewertet die gefundene Heterogenität und den historischen Vergleich.

        Gibt ein Dict mit zwei getrennten Bewertungen zurück:
        - heterogeneity: Rein modellbasierte Heterogenitäts-Bewertung
        - hist_comparison: Vergleich mit historischem Score (falls vorhanden)
        """
        _exclude = {SURROGATE_MODEL_NAME, "Ensemble"}
        # Nicht-Modelle aus dem Konsens heraushalten: historischer Score und
        # Segment-Benchmark sind Referenz-Scores, keine Modell-Stimmen.
        try:
            if getattr(cfg.historical_score, "name", None):
                _exclude.add(str(cfg.historical_score.name))
        except Exception:
            pass
        _ev_cfg = getattr(cfg, "evaluation", None)
        _bench_name = str(getattr(_ev_cfg, "benchmark_name", "segment_benchmark")) if _ev_cfg is not None else "segment_benchmark"
        _exclude.add(_bench_name)

        champ_metrics = eval_summary.get(champion_name, {})
        champ_qini = champ_metrics.get("qini", 0.0)
        champ_pv = champ_metrics.get("policy_value", 0.0)
        uplift_10 = champ_metrics.get("uplift_at_10pct", 0.0)
        uplift_50 = champ_metrics.get("uplift_at_50pct", 0.0)

        concentration = (uplift_10 / uplift_50) if uplift_50 > 0 and uplift_10 > 0 else 0.0

        model_qinis = {
            n: m.get("qini", 0.0) for n, m in eval_summary.items()
            if n not in _exclude
        }
        n_positive_qini = sum(1 for v in model_qinis.values() if v > 0)
        n_models = len(model_qinis)

        # ── 1. Heterogenitäts-Bewertung (rein modellbasiert) ──
        details = []
        if champ_qini <= 0:
            level = "none"
            details.append("Champion-Qini ≤ 0 — kein Modell sortiert besser als Random.")
        elif champ_pv < 0:
            level = "none"
            details.append("Policy Value negativ — Targeting schadet.")
        elif n_positive_qini >= 3 and champ_pv > 0 and concentration >= 1.5:
            level = "strong"
            details.append(f"Konzentration Top-10/50: {concentration:.1f}×.")
            details.append(f"Konsens: {n_positive_qini}/{n_models} Modelle mit positivem Qini.")
        elif n_positive_qini >= 2 and champ_pv >= 0:
            level = "moderate"
            details.append(f"Konsens: {n_positive_qini}/{n_models} Modelle mit positivem Qini.")
        else:
            level = "weak"
            details.append(f"Nur {n_positive_qini}/{n_models} Modell(e) mit positivem Qini.")

        # ── Rauschband-Einordnung: Qini-Werte innerhalb der Permutations-Null
        # sind von Zufall nicht unterscheidbar → Einstufung ehrlich dämpfen.
        from rubin.utils.number_format import decimals_for as _dec_for, fmt_num as _fmt_num
        _nb = getattr(self, "_qini_null_band", None)
        noise_within = None
        noise_two_sd = None
        if _nb and _nb.get("sd"):
            noise_two_sd = 2.0 * float(_nb["sd"])
            noise_within = bool(abs(champ_qini) <= noise_two_sd)
            # Qini und Bandbreite in gleicher Stellenzahl — bei seltenen Zielereignissen
            # liegen beide um 1e-4 und wären mit vier Nachkommastellen nicht unterscheidbar.
            _nd = _dec_for([champ_qini, noise_two_sd])
            if noise_within:
                details.append(
                    f"Champion-Qini {_fmt_num(champ_qini, _nd)} liegt INNERHALB des Qini-Rauschbands "
                    f"(2σ = ±{_fmt_num(noise_two_sd, _nd)}, Permutations-Null) — von Zufall nicht "
                    f"unterscheidbar; power-stärkere Belege sind BLP-p und Segment-ΔATEs."
                )
                if level in ("strong", "moderate"):
                    _old = level
                    level = "moderate" if _old == "strong" else "weak"
                    details.append(f"Einstufung von '{_old}' herabgestuft (Qini im Rauschband).")
            else:
                details.append(
                    f"Champion-Qini {_fmt_num(champ_qini, _nd)} liegt außerhalb des Rauschbands (2σ = ±{_fmt_num(noise_two_sd, _nd)})."
                )

        _levels = {
            "strong":   {"color": "#1a7f37", "bg": "#e8f5ec", "border": "#a3d9b1", "label": "Starke Heterogenität"},
            "moderate": {"color": "#7a5a00", "bg": "#fffbeb", "border": "#e8d49c", "label": "Moderate Heterogenität"},
            "weak":     {"color": "#b35900", "bg": "#fff3e6", "border": "#f0c78a", "label": "Schwache Heterogenität"},
            "none":     {"color": "#9B111E", "bg": "#fef2f2", "border": "#f5c6cb", "label": "Keine Heterogenität"},
        }
        style = _levels[level]

        heterogeneity = {
            "level": level, **style,
            "details": details,
            "champion": champion_name,
            "champion_qini": round(champ_qini, 6),
            "champion_pv": round(champ_pv, 6),
            "n_positive_qini": n_positive_qini,
            "n_models": n_models,
            "concentration": round(concentration, 2),
            "noise_two_sd": round(noise_two_sd, 6) if noise_two_sd is not None else None,
            "noise_within": noise_within,
        }

        # ── 2. Historischer Score-Vergleich (separat) ──
        hist_comparison = None
        hist_name = getattr(cfg.historical_score, "name", None)
        if hist_name and hist_name in eval_summary:
            hist_metrics = eval_summary[hist_name]
            hist_qini = hist_metrics.get("qini", 0.0)
            hist_pv = hist_metrics.get("policy_value", 0.0)
            qini_diff = champ_qini - hist_qini
            pv_diff = champ_pv - hist_pv
            beats_qini = qini_diff > 0
            beats_pv = pv_diff > 0

            # Level für historischen Vergleich
            if beats_qini and beats_pv:
                h_level = "beats_both"
                h_label = "Champion übertrifft historischen Score"
                h_style = _levels["strong"]
            elif beats_qini:
                h_level = "beats_qini"
                h_label = "Champion übertrifft historischen Score (Qini)"
                h_style = _levels["moderate"]
            elif hist_qini <= 0:
                h_level = "hist_negative"
                h_label = "Historischer Score hat keinen Uplift"
                h_style = _levels["weak"]
            else:
                h_level = "behind"
                h_label = "Champion hinter historischem Score"
                h_style = _levels["none"]

            hist_comparison = {
                "level": h_level, **h_style,
                "label": h_label,
                "hist_name": hist_name,
                "hist_qini": round(hist_qini, 6),
                "hist_pv": round(hist_pv, 6),
                "champion_qini": round(champ_qini, 6),
                "champion_pv": round(champ_pv, 6),
                "qini_diff": round(qini_diff, 6),
                "pv_diff": round(pv_diff, 6),
                "beats_qini": beats_qini,
                "beats_pv": beats_pv,
            }

        # ── 3. Segment-Benchmark-Vergleich: die Drei-Stufen-Diagnose ──
        benchmark_comparison = None
        _bs = getattr(self, "_segment_benchmark_summary", None)
        if _bs:
            b_qini = float(_bs.get("qini", 0.0))
            b_within = bool(noise_two_sd is not None and abs(b_qini) <= noise_two_sd)
            b_details = []
            if (not _bs.get("heterogeneity_detected")) or b_within:
                bc_level, bc_style = "bench_nothing", _levels["weak"]
                bc_label = "Deklarierte Segmente ohne messbare Ranking-Ausbeute"
                if not _bs.get("heterogeneity_detected"):
                    b_details.append(
                        "Die Zwischen-Segment-Varianz ist statistisch nicht belegbar (τ² ≈ 0) — "
                        "der Benchmark-Score kollabiert auf den Gesamt-ATE."
                    )
                if b_within and noise_two_sd is not None:
                    b_details.append(
                        f"Benchmark-Qini {_fmt_num(b_qini, _dec_for([b_qini, noise_two_sd]))} liegt im Rauschband "
                        f"(±{_fmt_num(noise_two_sd, _dec_for([b_qini, noise_two_sd]))})."
                    )
                b_details.append(
                    "Konsequenz: Aus diesen Segmenten kann KEIN Modell mehr Qini holen — "
                    "ein flacher Modell-Qini ist hier kein Lernversagen."
                )
            elif champ_qini >= b_qini - (float(_nb["sd"]) if _nb and _nb.get("sd") else 0.0):
                bc_level, bc_style = "bench_captured", _levels["strong"]
                bc_label = "Modell hat die bekannte Segment-Moderation eingefangen"
                b_details.append(
                    f"Champion-Qini {champ_qini:.4f} erreicht den Segment-Benchmark ({b_qini:.4f}) — "
                    "mehr ist aus den deklarierten Segmenten nicht zu holen; zusätzlicher Qini "
                    "müsste aus anderer, bisher unbelegter Heterogenität kommen."
                )
            else:
                bc_level, bc_style = "bench_gap", _levels["moderate"]
                bc_label = "Lücke zum Segment-Benchmark — Modell lernt bekannte Moderation nicht voll"
                b_details.append(
                    f"Der Benchmark erreicht Qini {b_qini:.4f}, der Champion nur {champ_qini:.4f}. "
                    "Die deklarierten Segmente tragen messbare Moderation, die das Modell nicht "
                    "ausschöpft — Hebel: Segment-Spalten in feature_selection.always_keep, "
                    "Imputation prüfen, Regularisierung/Blattgrößen."
                )
            benchmark_comparison = {
                "level": bc_level, **bc_style, "label": bc_label, "details": b_details,
                "bench_name": _bs.get("name"), "bench_qini": round(b_qini, 6),
                "champion_qini": round(champ_qini, 6),
                "tau2": _bs.get("tau2"), "n_segments": _bs.get("n_segments"),
                "columns": _bs.get("columns"), "mode": _bs.get("mode"),
                "heterogeneity_detected": _bs.get("heterogeneity_detected"),
                "within_noise": b_within,
            }

        return {"heterogeneity": heterogeneity, "hist_comparison": hist_comparison,
                "benchmark_comparison": benchmark_comparison}

    def _build_surrogate_regressor(self, cfg):
        """Erzeugt einen Einzelbaum-Regressor aus der Surrogate- und Base-Learner-Konfiguration."""
        tree_cfg = cfg.surrogate_tree
        base_type = cfg.base_learner.type.lower()
        seed = cfg.constants.random_seed

        # Surrogate-Tree ist ein Einzelbaum — "both" macht hier keinen Sinn,
        # da kein Tuning stattfindet. Fallback auf CatBoost (= globaler Default).
        if base_type == "both":
            base_type = "catboost"

        if base_type == "lgbm":
            params = {
                "n_estimators": 1,
                "num_leaves": tree_cfg.num_leaves,
                "min_child_samples": tree_cfg.min_samples_leaf,
                "max_depth": tree_cfg.max_depth if tree_cfg.max_depth is not None else -1,
                "learning_rate": 1.0,  # Einzelbaum: kein Shrinkage
                "subsample": 1.0,
                "colsample_bytree": 1.0,
                "reg_alpha": 0.0,
                "reg_lambda": 0.0,
            }
        elif base_type == "catboost":
            params = {
                "iterations": 1,
                # Lossguide (leaf-wise) statt SymmetricTree: NUR damit wirken
                # min_data_in_leaf UND max_leaves überhaupt — beim CatBoost-
                # Default SymmetricTree wird min_data_in_leaf STILL ignoriert
                # (empirisch verifiziert: identische Bäume bei 50 vs. 900) und
                # eine Blattzahl-Grenze existiert nicht. Lossguide macht den
                # CatBoost-Surrogate strukturell zum LightGBM-Pendant
                # (leaf-wise Einzelbaum) → alle drei Config-Parameter haben
                # bei beiden Base-Learnern dieselbe Semantik.
                "grow_policy": "Lossguide",
                "max_leaves": tree_cfg.num_leaves,
                "min_data_in_leaf": tree_cfg.min_samples_leaf,
                "depth": tree_cfg.max_depth if tree_cfg.max_depth is not None else 16,
                "learning_rate": 1.0,
                "bootstrap_type": "No",  # Kein Bootstrapping für Einzelbaum
                "rsm": 1.0,
                "l2_leaf_reg": 0.0,
            }
        else:
            raise ValueError(f"Unbekannter base_learner.type={base_type!r} für Surrogate-Tree.")

        return build_base_learner(base_type, params, seed=seed, task="regressor", parallel_jobs=1 if cfg.constants.parallel_level <= 1 else -1)

    @staticmethod
    def _log_surrogate_tree_info(tree_model, base_type: str):
        """Extrahiert Baumtiefe und Blattanzahl für Logging."""
        base_type = base_type.lower()
        depth, n_leaves = None, None
        try:
            if base_type == "lgbm":
                info = tree_model.booster_.dump_model()
                tree_info = info.get("tree_info", [{}])
                if tree_info:
                    n_leaves = tree_info[0].get("num_leaves")
                    # LGBM dump_model kennt keinen 'max_depth'-Key (weder pro Baum noch
                    # top-level) → Tiefe aus der tree_structure ableiten: Anzahl der
                    # Split-Ebenen bis zum tiefsten Blatt (Blatt = kein 'split_index').
                    def _lgbm_depth(node):
                        if not isinstance(node, dict) or "split_index" not in node:
                            return 0
                        return 1 + max(_lgbm_depth(node.get("left_child", {})),
                                       _lgbm_depth(node.get("right_child", {})))
                    depth = _lgbm_depth(tree_info[0].get("tree_structure", {}))
            elif base_type == "catboost":
                all_params = tree_model.get_all_params()
                depth = all_params.get("depth")
                # Echte Blattzahl aus dem Modell: Mit grow_policy=Lossguide ist
                # der Baum asymmetrisch — die alte 2^depth-Formel (SymmetricTree)
                # würde absurde Werte loggen (z. B. 65536 bei depth=16).
                try:
                    # Erster Baum (konsistent zum LGBM-Zweig tree_info[0]);
                    # beim Surrogate-Einzelbaum ohnehin der einzige.
                    n_leaves = int(tree_model.get_tree_leaf_counts()[0])
                except Exception:
                    n_leaves = 2 ** int(depth) if depth is not None else None
        except Exception:
            logging.getLogger("rubin.pipeline").debug("Surrogate-Bauminfo konnte nicht extrahiert werden (%s).", base_type, exc_info=True)
        return depth, n_leaves

    def _train_and_evaluate_surrogate(self, cfg, X, T, Y, teacher_name, preds, holdout_data, models, eval_summary, mlflow, surrogate_name=None, run_drtester=False, fitted_tester=None, eval_mask=None, S=None):
        """Trainiert den Surrogate-Einzelbaum und evaluiert ihn (volle Evaluation wie Champion).

        Nutzt Fold-Aligned Predictions für komplett leakage-freies Training:
        Für Surrogate-Fold k wird Champion_k's Prediction verwendet — Champion_k hat
        Fold k nie gesehen → kein Informationspfad von Val-Samples ins Training-Target.
        Final-Fit für Produktion nutzt Full-Data-Refit-Predictions des Champions.

        Volle Evaluation: Metriken (Qini, AUUC, Uplift@K%), DRTester-Plots (BLP,
        Calibration, Qini/TOC-CIs, Policy Values), Uplift-Plots, Score-Redistribution,
        Custom Qini vs. Historischer Score.

        Parameters
        ----------
        teacher_name : str
            Name des Modells, dessen CATE-Predictions als Regressionsziel dienen.
        surrogate_name : str, optional
            Name für den Surrogate im eval_summary/Report. Default: SURROGATE_MODEL_NAME.
        run_drtester : bool
            Wenn True, werden volle DRTester-Plots erzeugt.
        fitted_tester : CustomDRTester, optional
            Pre-fitted DRTester (vermeidet redundantes Nuisance-Fitting).
        S : np.ndarray, optional
            Historischer Score für Score-Redistribution und Custom Qini Plots.

        Returns
        -------
        surrogate_wrapper : SurrogateTreeWrapper
        surrogate_df : pd.DataFrame
        """
        from sklearn.model_selection import StratifiedKFold

        base_type = cfg.base_learner.type
        # Surrogate-Tree: "both" macht hier keinen Sinn (kein Tuning, Einzelbaum).
        # Fallback auf CatBoost (= globaler Default).
        if (base_type or "").lower() == "both":
            base_type = "catboost"
        seed = cfg.constants.random_seed
        n_splits = cfg.data_processing.cross_validation_splits
        sname = surrogate_name or SURROGATE_MODEL_NAME
        is_mt = is_multi_treatment(T)

        champion_df = preds[teacher_name]

        if holdout_data is None:
            # --- Cross-Modus ---
            # Surrogate trainiert auf den Train-Predictions des Champions (Full-Data-Refit),
            # um die gelernte CATE-Funktion bestmöglich nachzulernen.
            # Cross-Validation erzeugt OOS-Predictions für faire Vergleichbarkeit mit dem Champion.
            if is_mt:
                mt_cols_train = sorted([c for c in champion_df.columns if c.startswith(f"Train_{teacher_name}_T")])
                mt_cols_pred = sorted([c for c in champion_df.columns if c.startswith(f"Predictions_{teacher_name}_T")])
                n_effects = len(mt_cols_pred)

                fold_aligned, fold_splits = get_fold_aligned_data(champion_df)
                _use_fold_aligned = fold_aligned and fold_splits and len(fold_aligned) == len(fold_splits)

                if _use_fold_aligned:
                    self._logger.info(
                        "Surrogate MT K-Fold CV: Fold-Aligned Predictions (%d Folds, komplett leakage-frei).",
                        len(fold_splits),
                    )

                surrogate_preds = np.full((len(X), n_effects), np.nan, dtype=float)
                final_trees = {}
                for k in range(n_effects):
                    if _use_fold_aligned:
                        for fold_k, (tr_idx, va_idx) in enumerate(fold_splits):
                            fp = fold_aligned[fold_k]
                            fold_target_k = fp[:, k] if fp.ndim > 1 else fp
                            tree_k = self._build_surrogate_regressor(cfg)
                            tree_k.fit(X.iloc[tr_idx], fold_target_k[tr_idx])
                            surrogate_preds[va_idx, k] = tree_k.predict(X.iloc[va_idx])
                    else:
                        # Fallback: OOF
                        oof_k = champion_df[mt_cols_pred[k]].to_numpy(dtype=float)
                        _surr_strata = (np.asarray(T).astype(int) * 10 + np.asarray(Y).astype(int))
                        _g_su = getattr(self, "_groups", None)
                        if _g_su is not None and len(_g_su) == len(X):
                            from sklearn.model_selection import StratifiedGroupKFold as _SGKF
                            cv = _SGKF(n_splits=n_splits, shuffle=True, random_state=seed)
                            _surr_split = cv.split(X, _surr_strata, groups=_g_su)
                        else:
                            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                            _surr_split = cv.split(X, _surr_strata)
                        for tr_idx, va_idx in _surr_split:
                            tree_k = self._build_surrogate_regressor(cfg)
                            tree_k.fit(X.iloc[tr_idx], oof_k[tr_idx])
                            surrogate_preds[va_idx, k] = tree_k.predict(X.iloc[va_idx])

                    # Final-Fit Produktion
                    if mt_cols_train and not np.all(np.isnan(champion_df[mt_cols_train[0]].to_numpy(dtype=float))):
                        prod_k = champion_df[mt_cols_train[k]].to_numpy(dtype=float)
                    elif _use_fold_aligned:
                        prod_k = np.mean([fold_aligned[i][:, k] if fold_aligned[i].ndim > 1 else fold_aligned[i] for i in sorted(fold_aligned.keys())], axis=0)
                    else:
                        prod_k = champion_df[mt_cols_pred[k]].to_numpy(dtype=float)
                    final_tree_k = self._build_surrogate_regressor(cfg)
                    final_tree_k.fit(X, prod_k)
                    final_trees[k] = final_tree_k

                surrogate_df = pd.DataFrame({"Y": Y, "T": T})
                for k in range(n_effects):
                    surrogate_df[f"Predictions_{sname}_T{k+1}"] = surrogate_preds[:, k]
                    surrogate_df[f"Train_{sname}_T{k+1}"] = final_trees[k].predict(X)
                best_eff = np.nanmax(surrogate_preds, axis=1)
                best_arm = np.nanargmax(surrogate_preds, axis=1) + 1
                surrogate_df[f"OptimalTreatment_{sname}"] = np.where(best_eff > 0, best_arm, 0)

                final_tree = None  # Nicht genutzt bei MT
            else:
                train_col = f"Train_{teacher_name}"

                # ── Fold-Aligned Predictions (komplett Leakage-frei) ──
                # Jeder Champion_k wurde ohne Fold k trainiert. Champion_k.predict(X_all)
                # enthält KEINE Information über Fold k. Für Surrogate-Fold k (Val) wird
                # Champion_k's Prediction auf den Train-Folds als Target verwendet.
                # → Kein Informationspfad von Val-Samples ins Training-Target.
                fold_aligned, fold_splits = get_fold_aligned_data(champion_df)

                if fold_aligned and fold_splits and len(fold_aligned) == len(fold_splits):
                    self._logger.info(
                        "Surrogate K-Fold CV: Fold-Aligned Predictions (%d Folds, komplett leakage-frei). "
                        "Jeder Surrogate-Fold nutzt Champion-Predictions von einem Modell, "
                        "das den Val-Fold nie gesehen hat.",
                        len(fold_splits),
                    )
                    surrogate_preds = np.full(len(X), np.nan, dtype=float)
                    for fold_k, (tr_idx, va_idx) in enumerate(fold_splits):
                        # Champion_k hat Fold k (= va_idx) NIE gesehen → leakage-frei
                        fold_target = fold_aligned[fold_k]
                        if fold_target.ndim > 1:
                            fold_target = fold_target.ravel()
                        tree = self._build_surrogate_regressor(cfg)
                        tree.fit(X.iloc[tr_idx], fold_target[tr_idx])
                        surrogate_preds[va_idx] = tree.predict(X.iloc[va_idx])
                else:
                    # Fallback: OOF-Predictions (indirekt leakage, aber akzeptabel)
                    self._logger.warning(
                        "Surrogate: Fold-Aligned Predictions nicht verfügbar. "
                        "Fallback auf OOF-Predictions (indirekt leakage)."
                    )
                    pred_col = f"Predictions_{teacher_name}"
                    oof_target = champion_df[pred_col].to_numpy(dtype=float)
                    surrogate_preds = np.full_like(oof_target, np.nan, dtype=float)
                    _surr_strata = (np.asarray(T).astype(int) * 10 + np.asarray(Y).astype(int))
                    _g_su = getattr(self, "_groups", None)
                    if _g_su is not None and len(_g_su) == len(X):
                        from sklearn.model_selection import StratifiedGroupKFold as _SGKF
                        cv = _SGKF(n_splits=n_splits, shuffle=True, random_state=seed)
                        _surr_split = cv.split(X, _surr_strata, groups=_g_su)
                    else:
                        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                        _surr_split = cv.split(X, _surr_strata)
                    for tr_idx, va_idx in _surr_split:
                        tree = self._build_surrogate_regressor(cfg)
                        tree.fit(X.iloc[tr_idx], oof_target[tr_idx])
                        surrogate_preds[va_idx] = tree.predict(X.iloc[va_idx])

                # Final-Fit für Produktion: Full-Data-Refit-Predictions als Ziel
                # (weniger Rauschen → besseres Produktionsmodell, keine Evaluation darauf).
                if train_col in champion_df.columns and not np.all(np.isnan(champion_df[train_col].to_numpy(dtype=float))):
                    production_target = champion_df[train_col].to_numpy(dtype=float)
                    self._logger.info("Surrogate Final-Fit: Trainiert auf Full-Data-Refit-Predictions (Produktion).")
                else:
                    # Fallback: Averaged Fold-Aligned Predictions (alle K Modelle gemittelt)
                    if fold_aligned:
                        production_target = np.mean([fold_aligned[k].ravel() if fold_aligned[k].ndim > 1 else fold_aligned[k] for k in sorted(fold_aligned.keys())], axis=0)
                        self._logger.info("Surrogate Final-Fit: Gemittelte Fold-Aligned Predictions (K Modelle).")
                    else:
                        production_target = champion_df[f"Predictions_{teacher_name}"].to_numpy(dtype=float)
                        self._logger.info("Surrogate Final-Fit: OOF-Predictions als Fallback.")
                final_tree = self._build_surrogate_regressor(cfg)
                final_tree.fit(X, production_target)
                final_trees = {}

                surrogate_df = pd.DataFrame({"Y": Y, "T": T})
                surrogate_df[f"Predictions_{sname}"] = surrogate_preds
                surrogate_df[f"Train_{sname}"] = final_tree.predict(X)

        else:
            # --- External-Eval-Modus ---
            champion_model = models[teacher_name]
            # Auch das Ensemble wird direkt prädiziert: ShapeSafeEnsembleCate
            # kapselt Mitglieder + Gewichte selbst (const_marginal_effect,
            # shape-normalisiert) — die Vorhersage nutzt damit garantiert die
            # evaluierte Ensemble-Zusammensetzung.
            train_target = np.asarray(_predict_effect(champion_model, X))

            X_test, T_test, Y_test, _ = holdout_data

            if is_mt and train_target.ndim == 2:
                n_effects = train_target.shape[1]
                final_trees = {}
                eval_preds = np.full((len(X_test), n_effects), np.nan, dtype=float)
                for k in range(n_effects):
                    tree_k = self._build_surrogate_regressor(cfg)
                    tree_k.fit(X, train_target[:, k])
                    eval_preds[:, k] = tree_k.predict(X_test)
                    final_trees[k] = tree_k
                final_tree = None

                surrogate_df = pd.DataFrame({"Y": Y_test, "T": T_test})
                for k in range(n_effects):
                    surrogate_df[f"Predictions_{sname}_T{k+1}"] = eval_preds[:, k]
                    surrogate_df[f"Train_{sname}_T{k+1}"] = np.nan
                best_eff = np.nanmax(eval_preds, axis=1)
                best_arm = np.nanargmax(eval_preds, axis=1) + 1
                surrogate_df[f"OptimalTreatment_{sname}"] = np.where(best_eff > 0, best_arm, 0)
            else:
                final_tree = self._build_surrogate_regressor(cfg)
                final_tree.fit(X, train_target.reshape(-1))
                eval_pred = final_tree.predict(X_test)
                final_trees = {}

                surrogate_df = pd.DataFrame({"Y": Y_test, "T": T_test})
                surrogate_df[f"Predictions_{sname}"] = eval_pred.reshape(-1)
                surrogate_df[f"Train_{sname}"] = np.nan

        surrogate_wrapper = SurrogateTreeWrapper(
            tree=final_tree, trees=final_trees, champion_name=teacher_name,
        )

        # Evaluation mit denselben Metriken
        # Bei eval_mask: Metriken nur auf Eval-Subset (konsistent mit Phase 1)
        use_mask = eval_mask is not None and holdout_data is None
        surr_eval_df = surrogate_df.loc[eval_mask].reset_index(drop=True) if use_mask else surrogate_df
        try:
            y_s = surr_eval_df["Y"].to_numpy()
            t_s = surr_eval_df["T"].to_numpy()
            if is_mt:
                mt_cols_s = [c for c in surr_eval_df.columns if c.startswith(f"Predictions_{sname}_T")]
                scores_2d = surr_eval_df[mt_cols_s].to_numpy()
                eval_summary[sname] = mt_eval_summary(y=y_s, t=t_s, scores_2d=scores_2d)
            else:
                s = surr_eval_df[f"Predictions_{sname}"].to_numpy()
                curve = uplift_curve(y=y_s, t=t_s, score=s)
                eval_summary[sname] = {
                    "qini": float(qini_coefficient(curve)),
                    "auuc": float(auuc(curve)),
                    "uplift_at_10pct": float(uplift_at_k(curve, k_fraction=0.10)),
                    "uplift_at_20pct": float(uplift_at_k(curve, k_fraction=0.20)),
                    "uplift_at_50pct": float(uplift_at_k(curve, k_fraction=0.50)),
                }
                if getattr(cfg, "study_type", "rct") == "rct":
                    eval_summary[sname]["policy_value"] = float(policy_value(y=y_s, t=t_s, score=s, threshold=0.0))
            for key, val in eval_summary[sname].items():
                if isinstance(val, (int, float)):
                    short = {"uplift_at_10pct": "uplift10", "uplift_at_20pct": "uplift20", "uplift_at_50pct": "uplift50"}.get(key, key)
                    mlflow.log_metric(f"{short}__{sname}", float(val))
                elif isinstance(val, dict):
                    for sub_key, sub_val in val.items():
                        mlflow.log_metric(f"{key}_{sub_key}__{sname}", float(sub_val))
            self._logger.info("Surrogate-Evaluation: %s", eval_summary[sname])
        except Exception:
            self._logger.warning("Surrogate-Evaluation fehlgeschlagen.", exc_info=True)

        # Surrogate CATE-Verteilungsplot
        try:
            import matplotlib.pyplot as plt
            if is_mt:
                mt_cols_s = [c for c in surrogate_df.columns if c.startswith(f"Predictions_{sname}_T")]
                for k, pc in enumerate(mt_cols_s):
                    arm = k + 1
                    fig_dist = generate_cate_distribution_plot(
                        cate_preds_val=surrogate_df[pc].to_numpy(dtype=float),
                        model_name=sname, arm_label=f"T{arm}",
                    )
                    if fig_dist is not None:
                        _log_figure_fast(mlflow, fig_dist, f"distribution__{sname}_T{arm}.png")
                        if hasattr(self, '_report'):
                            self._report.add_plot(f"{sname}_T{arm}", "cate_distribution", fig_dist)
                        plt.close(fig_dist)
            else:
                pred_col_s = f"Predictions_{sname}"
                if pred_col_s in surrogate_df.columns:
                    fig_dist = generate_cate_distribution_plot(
                        cate_preds_val=surrogate_df[pred_col_s].to_numpy(dtype=float),
                        model_name=sname,
                    )
                    if fig_dist is not None:
                        _log_figure_fast(mlflow, fig_dist, f"distribution__{sname}.png")
                        if hasattr(self, '_report'):
                            self._report.add_plot(sname, "cate_distribution", fig_dist)
                        plt.close(fig_dist)
        except Exception:
            self._logger.warning("Surrogate-CATE-Verteilungsplot fehlgeschlagen.", exc_info=True)

        # Surrogate Uplift-Plots (Qini-Kurve, Uplift-by-Percentile, Treatment-Balance)
        try:
            import matplotlib.pyplot as plt
            y_s = surr_eval_df["Y"].to_numpy()
            t_s = surr_eval_df["T"].to_numpy()
            if is_mt:
                mt_cols_s = [c for c in surr_eval_df.columns if c.startswith(f"Predictions_{sname}_T")]
                K = len(np.unique(t_s))
                for k in range(1, K):
                    if k - 1 >= len(mt_cols_s):
                        continue
                    arm_scores = surr_eval_df[mt_cols_s[k - 1]].to_numpy(dtype=float)
                    arm_mask = (t_s == 0) | (t_s == k)
                    arm_cate = arm_scores[arm_mask]
                    arm_T_bin = (t_s[arm_mask] == k).astype(int)
                    arm_Y = y_s[arm_mask]
                    try:
                        sk_qini, sk_pct, sk_tb = generate_uplift_plots(arm_cate, arm_T_bin, arm_Y)
                        if getattr(cfg, "study_type", "rct") != "rct":
                            sk_tb = None
                        label = f"{sname}_T{k}"
                        for fig, key, fname in [
                            (sk_qini, "uplift_qini", f"uplift_qini__{sname}_T{k}.png"),
                            (sk_pct, "uplift_percentile", f"uplift_percentile__{sname}_T{k}.png"),
                            (sk_tb, "treatment_balance", f"treatment_balance__{sname}_T{k}.png"),
                        ]:
                            if fig is not None:
                                _log_figure_fast(mlflow, fig, fname)
                                if hasattr(self, '_report'):
                                    self._report.add_plot(label, key, fig)
                                plt.close(fig)
                    except Exception:
                        self._logger.warning("Uplift-Plots für %s T%d fehlgeschlagen.", sname, k, exc_info=True)
            else:
                pred_col_s = f"Predictions_{sname}"
                if pred_col_s in surr_eval_df.columns:
                    cate_vals = surr_eval_df[pred_col_s].to_numpy(dtype=float)
                    try:
                        sk_qini, sk_pct, sk_tb = generate_uplift_plots(cate_vals, t_s, y_s, noise_envelope=self._band_for(len(y_s)))
                        if getattr(cfg, "study_type", "rct") != "rct":
                            sk_tb = None
                        for fig, key, fname in [
                            (sk_qini, "uplift_qini", f"uplift_qini__{sname}.png"),
                            (sk_pct, "uplift_percentile", f"uplift_percentile__{sname}.png"),
                            (sk_tb, "treatment_balance", f"treatment_balance__{sname}.png"),
                        ]:
                            if fig is not None:
                                _log_figure_fast(mlflow, fig, fname)
                                if hasattr(self, '_report'):
                                    self._report.add_plot(sname, key, fig)
                                plt.close(fig)
                    except Exception:
                        self._logger.warning("Uplift-Plots für %s fehlgeschlagen.", sname, exc_info=True)
        except Exception:
            self._logger.warning("Surrogate-Uplift-Plots fehlgeschlagen.", exc_info=True)

        # ── Score-Redistribution-Plot (nur wenn historischer Score vorhanden) ──
        if not is_mt:
            try:
                import matplotlib.pyplot as plt
                hist_score_eval = S
                if holdout_data is not None and holdout_data[3] is not None:
                    hist_score_eval = holdout_data[3]
                elif eval_mask is not None and S is not None:
                    hist_score_eval = S[eval_mask]
                if hist_score_eval is not None:
                    # Orientierung + Sanitization IDENTISCH zum Modell-Pfad
                    # (siehe Custom-Qini-Block der Modelle): Ohne diese
                    # Angleichung wird die historische Kurve im Surrogate-Plot
                    # bei higher_is_better=false mit falscher Orientierung
                    # gerechnet und verläuft anders als in den Modell-Plots —
                    # gleiches S, gleiche Zeilen, aber ungespiegelter Score.
                    from rubin.evaluation.uplift_metrics import orient_historical_score
                    hist_score_eval = orient_historical_score(hist_score_eval, cfg.historical_score.higher_is_better)
                    pred_col_s = f"Predictions_{sname}"
                    if pred_col_s in surr_eval_df.columns:
                        cate_vals = surr_eval_df[pred_col_s].to_numpy(dtype=float)
                        from rubin.evaluation.score_plots import plot_score_redistribution
                        fig_redist = plot_score_redistribution(cate_vals, hist_score_eval, model_name=sname)
                        _log_figure_fast(mlflow, fig_redist, f"score_redistribution__{sname}.png")
                        if hasattr(self, '_report'):
                            self._report.add_plot(sname, "score_redistribution", fig_redist)
                        plt.close(fig_redist)

                        # Custom Qini: Surrogate vs historischer Score
                        hist_name = getattr(cfg.historical_score, "name", None)
                        if hist_name:
                            try:
                                df_cmp = pd.DataFrame({
                                    "Y": surr_eval_df["Y"].to_numpy(),
                                    "T": surr_eval_df["T"].to_numpy(),
                                    sname: cate_vals,
                                    hist_name: hist_score_eval,
                                })
                                fig_cq, ax_cq = plt.subplots(figsize=(10, 6))
                                plot_custom_qini_curve(data=df_cmp, causal_score_label=sname, affinity_score_label=hist_name, ax=ax_cq, relative_axes=True, noise_envelope=self._band_for(len(df_cmp)))
                                _log_figure_fast(mlflow, fig_cq, f"custom_qini__{sname}_vs_{hist_name}.png")
                                if hasattr(self, '_report'):
                                    self._report.add_plot(sname, f"qini_vs_{hist_name}", fig_cq)
                                plt.close(fig_cq)
                            except Exception:
                                self._logger.warning("Custom-Qini-Plot %s vs %s fehlgeschlagen.", sname, hist_name, exc_info=True)
            except Exception:
                self._logger.warning("Score-Redistribution/Custom-Qini-Plot für %s fehlgeschlagen.", sname, exc_info=True)

        # Baumtiefe und Blattanzahl loggen
        try:
            log_tree = final_tree if final_tree is not None else (final_trees.get(0) if final_trees else None)
            if log_tree is not None:
                depth, n_leaves = self._log_surrogate_tree_info(log_tree, base_type)
                if depth is not None:
                    mlflow.log_param("surrogate_tree_depth", int(depth))
                if n_leaves is not None:
                    mlflow.log_param("surrogate_tree_n_leaves", int(n_leaves))
            if is_mt:
                mlflow.log_param("surrogate_tree_n_arms", len(final_trees))
            mlflow.log_param("surrogate_tree_base_type", base_type)
            mlflow.log_param("surrogate_tree_teacher", teacher_name)
        except Exception:
            pass

        # ── DRTester-Diagnostik-Plots (nur wenn run_drtester=True) ──
        if run_drtester and not is_mt:
            try:
                import matplotlib.pyplot as plt
                pred_col_s = f"Predictions_{sname}"
                if pred_col_s in surrogate_df.columns:
                    cate_vals = surr_eval_df[pred_col_s].to_numpy(dtype=float)
                    y_s = surr_eval_df["Y"].to_numpy()
                    t_s = surr_eval_df["T"].to_numpy()
                    eval_X = holdout_data[0] if holdout_data is not None else (X.loc[eval_mask].reset_index(drop=True) if use_mask else X)

                    ft_surr = fitted_tester
                    if use_mask and fitted_tester is not None:
                        ft_surr = filter_tester_for_mask(fitted_tester, eval_mask, len(eval_X))

                    if ft_surr is not None:
                        bundle_s = evaluate_cate_with_plots(
                            fitted_tester=ft_surr,
                            X_val=eval_X, T_val=t_s, Y_val=y_s,
                            cate_preds_val=cate_vals,
                            X_train=X if holdout_data is not None else None,
                            T_train=T if holdout_data is not None else None,
                            Y_train=Y if holdout_data is not None else None,
                            cate_preds_train=None, n_groups=10,
                            n_bootstrap=getattr(self, '_eval_n_bootstrap', 1000),
                            seed=cfg.constants.random_seed,
                        )
                    else:
                        pj = 1 if cfg.constants.parallel_level <= 1 else -1
                        model_reg = build_base_learner(cfg.base_learner.type, {}, seed=cfg.constants.random_seed, task="classifier", parallel_jobs=pj)
                        if getattr(cfg, "study_type", "rct") == "rct":
                            from sklearn.dummy import DummyClassifier
                            model_prop = DummyClassifier(strategy="prior")  # RCT: Design-Propensity (s. Haupt-Pfad)
                            self._logger.info("DRTester (External-Pfad): RCT-Modus → konstante Propensity (DummyClassifier prior).")
                        else:
                            model_prop = build_base_learner(cfg.base_learner.type, {}, seed=cfg.constants.random_seed, task="classifier", parallel_jobs=pj)
                        bundle_s = evaluate_cate_with_plots(
                            model_regression=model_reg, model_propensity=model_prop,
                            X_val=eval_X, T_val=t_s, Y_val=y_s,
                            cate_preds_val=cate_vals,
                            X_train=X, T_train=T, Y_train=Y,
                            cate_preds_train=None, n_groups=10,
                            n_bootstrap=getattr(self, '_eval_n_bootstrap', 1000),
                            seed=cfg.constants.random_seed,
                        )

                    if bundle_s is not None:
                        bundle_s.log_to_mlflow(mlflow, sname, log_temp_artifact_fn=_log_temp_artifact)
                        if hasattr(self, '_report'):
                            bundle_s.add_to_report(self._report, sname)
                        bundle_s.close_figures()
                        self._logger.info("DRTester-Plots für %s erzeugt.", sname)
            except Exception:
                self._logger.warning("DRTester-Plots für %s fehlgeschlagen.", sname, exc_info=True)

        return surrogate_wrapper, surrogate_df

    @staticmethod
    def _collect_base_learner_info(cfg, tuned_params_by_model):
        """Base-Learner-Sektion für die Bundle-metadata.json.

        Für type='lgbm'/'catboost' genügt der konfigurierte Typ. Für
        type='both' wird zusätzlich der von Optuna pro Modell und Rolle
        gewählte Learner (_learner_type aus den getunten Params) festgehalten —
        sonst wäre aus dem Bundle nicht rekonstruierbar, welcher Learner
        „gewonnen" hat. Rollen ohne getunte Params fallen zur Laufzeit auf
        CatBoost zurück (siehe build_base_learner in tuning/common.py);
        das dokumentiert 'fallback_without_tuned_params'.
        """
        info = {"type": cfg.base_learner.type}
        if (cfg.base_learner.type or "").lower() != "both":
            return info
        info["fallback_without_tuned_params"] = "catboost"
        chosen = {}
        for mname, roles in (tuned_params_by_model or {}).items():
            role_map = {}
            for role, params in (roles or {}).items():
                # "default" ist ein interner Fallback-Lookup-Key (Kopie der ersten
                # getunten Rolle) — wie im Params-JSON wird er hier gefiltert.
                if role == "default" or not isinstance(params, dict):
                    continue
                lt = params.get("_learner_type")
                if lt:
                    role_map[role] = lt
            if role_map:
                chosen[mname] = role_map
        info["chosen_per_role"] = chosen
        return info

    def _run_bundle_export(self, cfg, models, eval_summary, X, T, Y, X_full, T_full, Y_full, selected_feature_columns, holdout_data, export_bundle, bundle_dir, bundle_id, mlflow,
                           tuned_params_by_model=None):
        """Synchroner Bundle-Export am Ende des Analyselaufs.

        tuned_params_by_model: Optionales Tuning-Ergebnis (model → role → params).
        Wird genutzt, um die Base-Learner-Wahl (insb. den im "both"-Modus von
        Optuna gewählten _learner_type pro Rolle) in die metadata.json zu schreiben."""
        bundle_cfg = getattr(cfg, "bundle", None)
        export_bundle_effective = bool(bundle_cfg.enabled) if bundle_cfg is not None else False
        if export_bundle is not None:
            export_bundle_effective = bool(export_bundle)
        if not export_bundle_effective:
            return

        bundle_base_dir = bundle_dir or (getattr(bundle_cfg, "base_dir", None) or "runs/bundles")
        bundle_id_effective = bundle_id or getattr(bundle_cfg, "bundle_id", None)
        bundle_log_to_mlflow = bool(getattr(bundle_cfg, "log_to_mlflow", True))

        bundler = ArtifactBundler(base_dir=bundle_base_dir)
        paths = bundler.create_bundle_dir(bundle_id=bundle_id_effective)
        bundler.write_config(paths, config_path=cfg.source_config_path)
        # Bundle-Preprocessor: Production bekommt ROHDATEN, daher muss das Bundle die
        # gelernten Encoding-Maps + NA-Fill des DataPrep-FittedPreprocessor tragen.
        # Der SimpleCSVPreprocessor (nur Schema/Dtype) würde Kategoriale per
        # .astype("category") batch-abhängig fehl-enkodieren. Wir laden daher den
        # DataPrep-Preprocessor (liegt neben x_file) und schränken ihn auf die
        # selektierten Features ein. Fallback (mit Warnung) auf Schema-only, wenn er
        # fehlt oder selektierte Features ihm unbekannt sind.
        import pickle as _pickle
        from pathlib import Path as _Path
        preproc = None
        try:
            _dp_pp = _Path(cfg.data_files.x_file).resolve().parent / "preprocessor.pkl"
            if _dp_pp.is_file():
                with open(_dp_pp, "rb") as _f:
                    _dp_preproc = _pickle.load(_f)
                if isinstance(_dp_preproc, FittedPreprocessor):
                    _selected = list(X.columns)
                    _unknown = [c for c in _selected if c not in set(_dp_preproc.feature_columns)]
                    if _unknown:
                        self._logger.warning(
                            "Bundle-Preprocessor: %d selektierte Features sind dem DataPrep-"
                            "Preprocessor unbekannt (%s%s) — aus Rohdaten nicht enkodierbar. "
                            "Fallback auf Schema-only-Preprocessor.",
                            len(_unknown), _unknown[:5], "..." if len(_unknown) > 5 else "",
                        )
                    else:
                        preproc = restrict_fitted_preprocessor(_dp_preproc, _selected)
                        self._logger.info(
                            "Bundle-Preprocessor: DataPrep-FittedPreprocessor übernommen "
                            "(rohdaten-fähig: Encoding-Maps + NA-Fill für %d Features).",
                            len(_selected),
                        )
                        # Anreicherungs-Plan (Geo-Anspielung/Datetime-Ableitung) reist mit:
                        # sichtbar machen, was das Scoring aus Rohspalten selbst erzeugt.
                        from rubin.enrichment_replay import produced_columns, required_input_columns
                        _enr_made = produced_columns(preproc.enrichment_plan, preproc.feature_columns)
                        if _enr_made:
                            self._logger.info(
                                "Bundle-Preprocessor: Anreicherungs-Plan übernommen — das Scoring erzeugt "
                                "%d Feature(s) selbst (Geo/Datetime) und braucht dafür im Input: %s.",
                                len(_enr_made),
                                required_input_columns(preproc.enrichment_plan, preproc.feature_columns)
                                or "keine Rohspalten (Batch-Zeitfeatures aus dem Laufdatum)",
                            )
                        elif getattr(preproc, "enrichment_plan", None) is None:
                            # Datenvorbereitung lief mit einem rubin-Stand VOR dem Anreicherungs-
                            # Plan: Das Bundle nutzt dann ggf. Geo-/Zeit-Features, die das Scoring
                            # nicht aus Rohspalten erzeugen kann — sichtbar machen statt später NaN.
                            try:
                                import yaml as _yaml
                                from rubin.enrichment_replay import enriched_features_from_dataprep_config
                                _dpc = _dp_pp.parent / "dataprep_config.yml"
                                if _dpc.is_file():
                                    with open(_dpc, encoding="utf-8") as _fy:
                                        _enr = set(enriched_features_from_dataprep_config(_yaml.safe_load(_fy)))
                                    _hit = [c for c in _selected if c in _enr]
                                    if _hit:
                                        self._logger.warning(
                                            "Bundle-Preprocessor: Das Modell nutzt %d Geo-/Zeit-Feature(s) der "
                                            "Datenvorbereitung (z. B. %s), der Preprocessor trägt aber KEINEN "
                                            "Anreicherungs-Plan — die Datenvorbereitung lief mit einem älteren "
                                            "rubin-Stand. Das Scoring kann diese Features nicht aus Rohspalten "
                                            "(Schlüssel, Zeitstempel) erzeugen: Sie müssten fertig im Input stehen, "
                                            "sonst werden sie als NaN ergänzt. Abhilfe: Datenvorbereitung und "
                                            "Analyse mit dem aktuellen Stand neu laufen lassen.",
                                            len(_hit), _hit[:5],
                                        )
                            except Exception:
                                pass
        except Exception:
            self._logger.warning(
                "Bundle-Preprocessor: DataPrep-Preprocessor konnte nicht geladen werden.",
                exc_info=True,
            )
        if preproc is None:
            preproc = build_simple_preprocessor_from_dataframe(X)
            self._logger.warning(
                "Bundle-Preprocessor: Schema-only (SimpleCSVPreprocessor). Production-Input "
                "MUSS bereits DataPrep-enkodiert sein — Rohdaten werden NICHT korrekt enkodiert."
            )
        bundler.write_preprocessor(paths, preproc)

        # Champion-Auswahl: SurrogateTree wird nicht als Kandidat berücksichtigt.
        _surr_names = {SURROGATE_MODEL_NAME}
        cate_model_names = [n for n in models.keys() if n not in _surr_names]
        entries = [
            ModelEntry(name=mname, artifact_path=f"models/{mname}.pkl", metrics=float_metrics(eval_summary.get(mname, {}) or {}))
            for mname in cate_model_names
        ]
        manual_champion = (getattr(cfg.selection, "manual_champion", None) or "").strip() or None
        selection_cfg = {"metric": cfg.selection.metric, "higher_is_better": cfg.selection.higher_is_better, "manual_champion": manual_champion}
        if manual_champion is not None:
            champion = manual_champion
        else:
            champion = choose_champion(entries, metric=cfg.selection.metric, higher_is_better=cfg.selection.higher_is_better)
            if champion is None and entries:
                available_metrics = sorted(set(k for e in entries for k in e.metrics.keys()))
                self._logger.warning("Champion-Auswahl: Metrik '%s' nicht gefunden. Verfügbar: %s. Fallback auf erstes Modell.", cfg.selection.metric, available_metrics)
                champion = entries[0].name

        # ── Export-Set bestimmen ───────────────────────────────────────────────
        # ALLE trainierten Modelle werden gebündelt und (außerhalb des Holdout-
        # Modus) auf vollen Daten refittet, damit in Production frei gewählt
        # werden kann, welches Modell eingesetzt wird. Es gibt bewusst keine
        # Optionen für Champion-only-Bundles oder Export ohne Refit.
        _ensemble_name = "Ensemble"
        _ensemble_is_champion = champion == _ensemble_name
        _all_cate_models = {n: m for n, m in models.items() if n not in _surr_names}

        models_to_export = dict(_all_cate_models)
        registry_entries = list(entries)

        champion_refit_on_full_data = False
        champion_refit_rows = None
        champion_fitted_obj = None
        X_refit = X_full.loc[:, selected_feature_columns].copy()
        _refit_rows = int(len(X_refit))
        # Full-Data-Refit nur AUSSERHALB des Holdout-Modus: im Holdout sind die Modelle
        # bereits auf Train gefittet, und ein Refit auf "voll" würde die Holdout-Zeilen
        # ins Produktionsmodell ziehen und die Evaluation entwerten.
        _do_full_refit = not holdout_data

        def _refit_one(_name, _src):
            """Liefert eine fit-fähige, möglichst auf vollen Daten refittete Kopie von _src."""
            try:
                _obj = copy.deepcopy(_src)
            except Exception:
                self._logger.warning("deepcopy von %s fehlgeschlagen, verwende Original.", _name, exc_info=True)
                _obj = _src
            try:
                _g_re = getattr(self, "_groups", None)
                if _do_full_refit:
                    fit_estimator(_obj, Y_full, T_full, X_refit,
                                  groups=(_g_re if _g_re is not None and len(_g_re) == len(X_refit) else None))
                    self._logger.info("Full-Data-Refit: %s auf %d Zeilen refittet.", _name, _refit_rows)
                elif not holdout_data:
                    # Refit-All deaktiviert, CV-Modus: auf Trainingsdaten fitten.
                    fit_estimator(_obj, Y, T, X.loc[:, selected_feature_columns],
                                  groups=(_g_re if _g_re is not None and len(_g_re) == len(X) else None))
                else:
                    # Holdout-Modus: kein Refit — _src ist bereits auf Train gefittet.
                    _obj = _src
            except Exception:
                self._logger.warning("Refit von %s fehlgeschlagen, verwende ursprüngliche Instanz.", _name, exc_info=True)
                _obj = _src
            return _obj

        # ── Schritt 1: Alle Einzelmodelle refitten und schreiben ────────────────
        # Das Ensemble hat kein fit() und wird in Schritt 2 aus den refitteten
        # Mitgliedern neu zusammengesetzt.
        refit_members = {}
        for mname, mobj in list(models_to_export.items()):
            if mname == _ensemble_name:
                continue
            obj_to_write = _refit_one(mname, mobj)
            models_to_export[mname] = obj_to_write
            refit_members[mname] = obj_to_write
            bundler.write_model(paths, mname, obj_to_write)
            if mname == champion:
                champion_fitted_obj = obj_to_write
                champion_refit_on_full_data = _do_full_refit
                champion_refit_rows = _refit_rows if _do_full_refit else None

        # ── Schritt 2: Ensemble self-contained aus refitteten Mitgliedern bauen ──
        # ShapeSafeEnsembleCate serialisiert seine Mitglieder in die eigene Pickle-
        # Datei. Das Ensemble funktioniert in Production damit unabhängig davon, welche
        # Einzelmodelle als Standalone-Datei im Bundle liegen — und vor allem mit
        # GARANTIERT gefitteten Mitgliedern (behebt den fehlenden _d_t_in-Fehler).
        if _ensemble_name in models_to_export:
            try:
                from rubin.training import ShapeSafeEnsembleCate
                # Mitgliedschaft: Single Source of Truth ist das EVALUIERTE Ensemble
                # (member_names, Pflichtattribut von ShapeSafeEnsembleCate). Nur so
                # ist garantiert, dass das exportierte Bundle-Ensemble exakt dem
                # Objekt entspricht, dessen Metriken im Report stehen.
                _member_src = models[_ensemble_name].member_names
                _member_iter = [n for n in _member_src if n in _all_cate_models]
                _missing = [n for n in _member_src if n not in _all_cate_models]
                if _missing:
                    self._logger.warning(
                        "Ensemble-Rebuild: evaluierte Mitglieder %s nicht mehr in models — "
                        "Export-Ensemble weicht vom evaluierten ab.", _missing,
                    )
                _members, _used = [], []
                for n in _member_iter:
                    m = refit_members.get(n)
                    if m is None:
                        # Mitglied war nicht im Export-Set → jetzt fürs Ensemble refitten.
                        m = _refit_one(n, models[n])
                    if hasattr(m, "const_marginal_effect") or hasattr(m, "effect"):
                        _members.append(m)
                        _used.append(n)
                    else:
                        self._logger.warning("Ensemble: Mitglied %s ist nicht fit-fähig und wird ausgelassen.", n)
                if len(_members) >= 2:
                    _w = np.ones(len(_members)) / len(_members)
                    ensemble_refitted = ShapeSafeEnsembleCate(
                        cate_models=_members, weights=_w, member_names=list(_used),
                    )
                    models_to_export[_ensemble_name] = ensemble_refitted
                    bundler.write_model(paths, _ensemble_name, ensemble_refitted)
                    self._logger.info(
                        "Ensemble neu gebaut: %d refittete Mitglieder gleichgewichtet (%s), self-contained.",
                        len(_members), ", ".join(_used),
                    )
                    if _ensemble_is_champion:
                        champion_fitted_obj = ensemble_refitted
                        champion_refit_on_full_data = _do_full_refit
                        champion_refit_rows = _refit_rows if _do_full_refit else champion_refit_rows
                else:
                    self._logger.warning(
                        "Ensemble-Rebuild übersprungen: nur %d fit-fähige Mitglieder (<2).", len(_members),
                    )
                    models_to_export.pop(_ensemble_name, None)
                    registry_entries = [e for e in registry_entries if e.name != _ensemble_name]
            except Exception:
                self._logger.warning("Ensemble-Rebuild fehlgeschlagen.", exc_info=True)
                models_to_export.pop(_ensemble_name, None)
                registry_entries = [e for e in registry_entries if e.name != _ensemble_name]

        # Surrogate-Einzelbaum für das Bundle:
        # Wird auf den (ggf. refitteten) Champion-Predictions trainiert.
        # Bei MT wird pro Treatment-Arm ein separater Baum trainiert.
        surrogate_exported = False
        if cfg.surrogate_tree.enabled and champion_fitted_obj is not None:
            try:
                if champion_refit_on_full_data:
                    X_surr = X_full.loc[:, selected_feature_columns].copy()
                else:
                    X_surr = X.loc[:, selected_feature_columns].copy()

                # champion_fitted_obj ist für das Ensemble jetzt der self-contained,
                # refittete ShapeSafeEnsembleCate → const_marginal_effect liefert exakt
                # das gleichgewichtete Mitglieder-Mittel. Einheitlicher Aufruf für alle
                # Champion-Typen (robust auch im Lean-Fall, in dem keine Mitglieder als
                # Standalone-Eintrag in models_to_export liegen).
                # ── Konsistenz Report ↔ Produktion ──
                # Der Analyse-Schritt hat den Surrogate bereits trainiert und
                # evaluiert (models[SURROGATE_MODEL_NAME]); ALLE Report-
                # Kennzahlen (Qini, Tiefe, Blätter, Regeln) beziehen sich auf
                # genau diesen Baum. Der Bundle-Export übernimmt daher dieses
                # Objekt, statt (wie früher) einen ZWEITEN Baum auf anderen
                # Targets zu fitten — sonst scored die Produktion einen Baum,
                # den kein Report je beschrieben hat. Neubau nur als Fallback,
                # wenn der Analyse-Surrogate nicht vorliegt.
                _analysis_surr = (models or {}).get(SURROGATE_MODEL_NAME)
                if _analysis_surr is not None and getattr(_analysis_surr, "_is_surrogate", False):
                    bundle_surrogate = _analysis_surr
                    log_tree = _analysis_surr.tree if _analysis_surr.tree is not None else (_analysis_surr.trees or {}).get(0)
                    champion_preds_for_surr = None
                    self._logger.info(
                        "Surrogate-Bundle: Analyse-Baum übernommen (identisch zu den Report-Kennzahlen), kein Neubau."
                    )
                else:
                    self._logger.info(
                        "Surrogate-Bundle: Kein Analyse-Surrogate verfügbar — Fallback-Neubau auf Champion-Predictions."
                    )
                    champion_preds_for_surr = np.asarray(_predict_effect(champion_fitted_obj, X_surr))

                if champion_preds_for_surr is not None and champion_preds_for_surr.ndim == 2 and champion_preds_for_surr.shape[1] > 1:
                    # MT: pro Arm einen Baum trainieren
                    n_effects = champion_preds_for_surr.shape[1]
                    bundle_trees = {}
                    for k in range(n_effects):
                        tree_k = self._build_surrogate_regressor(cfg)
                        tree_k.fit(X_surr, champion_preds_for_surr[:, k])
                        bundle_trees[k] = tree_k
                    bundle_surrogate = SurrogateTreeWrapper(trees=bundle_trees, champion_name=champion)
                    log_tree = bundle_trees.get(0)
                elif champion_preds_for_surr is not None:
                    bundle_tree = self._build_surrogate_regressor(cfg)
                    bundle_tree.fit(X_surr, champion_preds_for_surr.reshape(-1))
                    bundle_surrogate = SurrogateTreeWrapper(tree=bundle_tree, champion_name=champion)
                    log_tree = bundle_tree

                bundler.write_model(paths, SURROGATE_MODEL_NAME, bundle_surrogate)
                surrogate_exported = True

                # Surrogate in Registry aufnehmen (ohne Champion-Konkurrenz)
                surrogate_entry = ModelEntry(
                    name=SURROGATE_MODEL_NAME,
                    artifact_path=f"models/{SURROGATE_MODEL_NAME}.pkl",
                    metrics=float_metrics(eval_summary.get(SURROGATE_MODEL_NAME, {}) or {}),
                )
                registry_entries.append(surrogate_entry)

                # Surrogate wurde mit Fallback "both"→"catboost" trainiert; gleiche Logik hier.
                _surr_bt = cfg.base_learner.type if (cfg.base_learner.type or "").lower() != "both" else "catboost"
                depth, n_leaves = self._log_surrogate_tree_info(log_tree, _surr_bt) if log_tree else (None, None)
                _surr_origin = "Analyse-Schritt (Report-Baum)" if champion_preds_for_surr is None else f"Bundle-Neubau auf {len(X_surr)} Zeilen"
                self._logger.info(
                    "Surrogate-Einzelbaum exportiert (Typ=%s, Tiefe=%s, Blätter=%s, Quelle: %s).",
                    _surr_bt, depth, n_leaves, _surr_origin,
                )
            except Exception:
                self._logger.warning("Surrogate-Tree Bundle-Export fehlgeschlagen.", exc_info=True)

        # Surrogate-Modelle: nur Champion-Surrogate im Bundle
        all_surrogate_names = []
        if surrogate_exported:
            all_surrogate_names.append(SURROGATE_MODEL_NAME)

        write_registry(paths.root, entries=registry_entries, champion=champion, selection=selection_cfg)

        bundler.write_metadata(paths, {
            "models": list(models_to_export.keys()) + all_surrogate_names,
            "champion": champion,
            "treatment_type": cfg.treatment.type,
            "n_treatment_arms": int(len(np.unique(T_full))),
            "reference_group": cfg.treatment.reference_group,
            "selection_metric": cfg.selection.metric, "selection_manual_champion": manual_champion,
            "created_from_run": True, "champion_refit_on_full_data": champion_refit_on_full_data,
            "champion_refit_rows": champion_refit_rows, "refit_all_on_full_data": _do_full_refit,
            "selected_feature_columns": selected_feature_columns,
            "surrogate_tree_enabled": surrogate_exported,
            # Base-Learner-Wahl: bei type='both' inkl. des von Optuna pro
            # Modell/Rolle gewählten Learners (siehe _collect_base_learner_info).
            "base_learner": self._collect_base_learner_info(cfg, tuned_params_by_model),
            # Lesbare Kurzfassung des Anreicherungs-Plans (der Plan selbst steckt im
            # preprocessor.pkl): was das Scoring aus Rohspalten erzeugt, welche
            # Spalten der Input dafür braucht, welche Referenzdateien erwartet werden.
            "enrichment": _describe_enrichment(
                getattr(preproc, "enrichment_plan", None),
                list(getattr(preproc, "feature_columns", []) or []),
            ),
        })
        if bundle_log_to_mlflow:
            mlflow.log_artifacts(str(paths.root), artifact_path=f"bundle_{paths.root.name}")
        self._logger.info("Bundle gespeichert: %s (%d Modelle, Champion=%s)", paths.root, len(models_to_export), champion)

    def _run_optional_output(self, cfg, eval_summary, removed, preds):
        """Optionale lokale Ausgaben (zusätzlich zu MLflow)."""
        if not cfg.optional_output.output_dir:
            return
        out_dir = cfg.optional_output.output_dir
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "eval_summary.json"), "w", encoding="utf-8") as f:
            json.dump(eval_summary, f, ensure_ascii=False, indent=2)
        with open(os.path.join(out_dir, "removed_features.json"), "w", encoding="utf-8") as f:
            json.dump(removed, f, ensure_ascii=False, indent=2)
        if cfg.optional_output.save_predictions:
            fmt = (cfg.optional_output.predictions_format or "parquet").lower()
            max_rows = cfg.optional_output.max_prediction_rows
            for model_name, df_pred in preds.items():
                df_out = df_pred if max_rows is None or len(df_pred) <= max_rows else df_pred.iloc[:max_rows].copy()
                # df.attrs trägt interne Beiprodukte des Trainings (z. B.
                # fold_aligned_preds als numpy-Arrays). Neuere pandas-Versionen
                # serialisieren attrs beim to_parquet als JSON-Metadaten —
                # ndarray ist nicht JSON-serialisierbar, der Export fiel damit
                # IMMER still auf CSV zurück (predictions_format: parquet war
                # wirkungslos). Export-Kopie ohne attrs schreiben.
                if getattr(df_out, "attrs", None):
                    df_out = df_out.copy(deep=False)
                    df_out.attrs = {}
                if fmt == "parquet":
                    try:
                        df_out.to_parquet(os.path.join(out_dir, f"predictions_{model_name}.parquet"), index=False)
                    except Exception:
                        self._logger.warning("Parquet-Export fehlgeschlagen, Fallback auf CSV.", exc_info=True)
                        df_out.to_csv(os.path.join(out_dir, f"predictions_{model_name}.csv"), index=False, float_format="%.10g")
                else:
                    df_out.to_csv(os.path.join(out_dir, f"predictions_{model_name}.csv"), index=False, float_format="%.10g")

    # ------------------------------------------------------------------
    # Explainability (SHAP)
    # ------------------------------------------------------------------

    def _run_explainability(self, cfg, X, T, Y, models, eval_summary, mlflow, report, holdout_data=None, fold_models=None):
        """SHAP-Analyse für den Champion.

        Out-of-Sample: SHAP-Werte werden immer auf Daten berechnet, die das
        Modell nie gesehen hat:
        - CV-Modus: Nutzt das letzte CV-Fold-Modell (bereits trainiert auf K-1
          Folds) und sampelt aus dessen Validation-Indices.
        - External/Mask-Modus: Nutzt das gefittete Modell und Eval-Daten.
        """
        shap_cfg = cfg.shap_values

        if not shap_cfg.calculate_shap_values:
            self._logger.info("Explainability: Deaktiviert (calculate_shap_values=false).")
            return

        # Champion bestimmen
        champion_name = self._determine_champion(cfg, eval_summary, models)
        if not champion_name or champion_name not in models:
            self._logger.warning("Explainability: Kein Champion-Modell gefunden, überspringe.")
            return

        # Ensemble-Fallback: SHAP auf dem besten Einzelmodell statt dem Ensemble.
        # Das Ensemble (ShapeSafeEnsembleCate) hat kein natives SHAP — KernelSHAP wäre langsam und
        # verrauscht. Das beste Einzelmodell liefert klarere, interpretierbare Erklärungen.
        if champion_name == "Ensemble" and eval_summary:
            sel_met = cfg.selection.metric
            higher = cfg.selection.higher_is_better
            _individual = [
                (n, eval_summary[n].get(sel_met, float("-inf") if higher else float("inf")))
                for n in eval_summary
                if n not in ("Ensemble", SURROGATE_MODEL_NAME) and n in models
                and isinstance(eval_summary[n].get(sel_met), (int, float))
            ]
            if _individual:
                _individual.sort(key=lambda x: x[1], reverse=higher)
                best_individual = _individual[0][0]
                self._logger.info(
                    "Explainability: Ensemble ist Champion → verwende bestes Einzelmodell '%s' "
                    "(Metrik %s = %.6g) für SHAP-Analyse.",
                    best_individual, sel_met, _individual[0][1],
                )
                champion_name = best_individual

        seed = cfg.constants.random_seed
        from rubin.training import _predict_effect
        fold_models = fold_models or {}

        # ── Modell + Out-of-Sample-Daten bestimmen ──
        if champion_name in fold_models:
            model, val_idx = fold_models[champion_name]
            if val_idx is not None:
                # CV-Modus: Letztes Fold-Modell, OOF-Samples
                X_expl = X.iloc[val_idx].copy()
                self._logger.info(
                    "Explainability für Champion '%s': CV-Fold-Modell (bereits trainiert), "
                    "%d out-of-fold Samples verfügbar.",
                    champion_name, len(X_expl),
                )
            else:
                # Fallback: Fold-Modell ohne val_idx → alle Daten verwenden
                X_expl = X.copy()
                self._logger.info(
                    "Explainability für Champion '%s': Fold-Modell ohne val_idx, "
                    "alle %d Samples verfügbar.",
                    champion_name, len(X_expl),
                )
        elif holdout_data is not None:
            # External / Eval-Mask: Eval-Daten als Explain-Set
            model = models[champion_name]
            X_expl = holdout_data[0]  # X_eval
            # Modell fitten falls nötig (im External-Modus schon gefittet)
            try:
                _predict_effect(model, X.iloc[:1])
            except (AttributeError, Exception):
                _g_ex = getattr(self, "_groups", None)
                fit_estimator(model, Y, T, X, groups=(_g_ex if _g_ex is not None and len(_g_ex) == len(X) else None))
            self._logger.info(
                "Explainability für Champion '%s': %d Eval-Samples (out-of-sample).",
                champion_name, len(X_expl),
            )
        else:
            # Fallback: kein Fold-Modell, kein Holdout → Fit + stratifizierter Split
            model = models[champion_name]
            strat = np.asarray(T).astype(int) * 10 + np.asarray(Y).astype(int)
            _g_sp = getattr(self, "_groups", None)
            if _g_sp is not None and len(_g_sp) == len(X):
                # Gruppen-Split: Zwillinge derselben Gruppe nicht in Train UND Explain-Set
                from sklearn.model_selection import GroupShuffleSplit
                splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                train_idx, expl_idx = next(splitter.split(X, strat, groups=_g_sp))
            else:
                from sklearn.model_selection import StratifiedShuffleSplit
                splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                train_idx, expl_idx = next(splitter.split(X, strat))
            try:
                fit_estimator(model, Y[train_idx], T[train_idx], X.iloc[train_idx],
                              groups=(_g_sp[train_idx] if _g_sp is not None and len(_g_sp) == len(X) else None))
            except TypeError:
                model.fit(Y[train_idx], T[train_idx], X.iloc[train_idx])
            X_expl = X.iloc[expl_idx].copy()
            self._logger.info(
                "Explainability für Champion '%s': Fallback 80/20-Split, "
                "%d out-of-sample Samples.",
                champion_name, len(X_expl),
            )

        # Sampling auf n_shap_values
        if shap_cfg.n_shap_values and len(X_expl) > shap_cfg.n_shap_values:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(X_expl), size=shap_cfg.n_shap_values, replace=False)
            X_expl = X_expl.iloc[idx].copy()

        self._logger.info("Explainability: %d Samples für SHAP.", len(X_expl))
        mlflow.log_param("explainability_model", champion_name)
        report.explainability_info["model_name"] = champion_name

        # Uplift-Predictions (out-of-sample)
        raw_uplift = np.asarray(_predict_effect(model, X_expl))
        if raw_uplift.ndim == 2 and raw_uplift.shape[1] > 1:
            uplift = np.max(raw_uplift, axis=1)
        else:
            uplift = raw_uplift.reshape(-1)

        top_n = shap_cfg.top_n_features
        num_bins = shap_cfg.num_bins

        # Rückbeschriftung kodierter Kategorien: encoding.obj aus der
        # Datenaufbereitung (liegt neben X.parquet) liefert Code→Originallabel
        # automatisch; manuell gesetzte shap.value_labels gewinnen je Code.
        from pathlib import Path as _ExplPath
        from rubin.explainability.shap_uplift import (
            augment_datetime_value_labels, load_value_labels_from_encoding,
        )
        _expl_value_labels = load_value_labels_from_encoding(
            _ExplPath(self.cfg.data_files.x_file).parent / "encoding.obj",
            manual=getattr(shap_cfg, "value_labels", None),
            logger=self._logger,
        )
        # Datetime-Ableitungen (eigene Konstruktion → Bedeutung bekannt):
        # _DAY_OF_WEEK → Mo…So, _IS_WEEKEND → Werktag/Wochenende, _MONTH →
        # Jan…Dez, _QUARTER → Q1…Q4. Vorhandene Labels gewinnen.
        _expl_value_labels = augment_datetime_value_labels(list(X.columns), _expl_value_labels)

        # ── SHAP-Analyse ──
        try:
            from rubin.explainability import (
                shap_available, build_shap_plots, compute_shap_for_uplift,
            )
            from rubin.explainability.reporting import save_importance_barplot

            if not shap_available():
                raise ImportError("SHAP nicht installiert")

            try:
                # Vollständiger EconML-kompatibler SHAP-Plot-Satz
                shap_result = build_shap_plots(
                    model=model, X=X_expl, data=X_expl, cate=uplift,
                    top_n=top_n, num_bins=num_bins,
                    bin_strategy=getattr(shap_cfg, "bin_strategy", "quantile"),
                    value_labels=_expl_value_labels,
                )
                for plot_key, display_name, fig in [
                    ("summary", "SHAP Summary", shap_result.summary),
                    ("cate_profiles", "CATE-Profile", shap_result.cate_profiles),
                    ("dependence", "SHAP Dependence", shap_result.shap_dependence),
                    ("scatter", "SHAP Scatter", shap_result.shap_scatter),
                ]:
                    report.add_explainability_plot(display_name, fig)
                    def _save_plot(p, _fig=fig):
                        _fig.savefig(p, dpi=160, bbox_inches="tight")
                        import matplotlib.pyplot as plt
                        plt.close(_fig)
                    _log_temp_artifact(mlflow, _save_plot, f"SHAP_{plot_key}_{champion_name}.png")

                def _save_imp(p, _imp=shap_result.importance):
                    _imp.to_csv(p)  # CSV-Artefakt vollständig; nur der Plot zeigt Top-N
                _log_temp_artifact(mlflow, _save_imp, f"shap_importance_{champion_name}.csv")

                mlflow.log_param("explainability_method", "shap_plots")
                self._logger.info("SHAP-Plots für '%s' berechnet (%d Features).", champion_name, top_n)

            except Exception:
                if hasattr(model, "shap_values"):
                    # Modell unterstützt den nativen EconML-SHAP-Pfad grundsätzlich → echter Fehler (mit Traceback).
                    self._logger.info("SHAP-Plot-Satz fehlgeschlagen, Fallback auf generische SHAP-Werte.", exc_info=True)
                else:
                    # Erwartet: Modelle ohne native 'shap_values' (z.B. CausalForest-Adapter) nutzen direkt den generischen Pfad.
                    self._logger.info("Champion '%s' stellt keine native 'shap_values'-Methode bereit → generischer SHAP-Pfad.", champion_name)
                from rubin.explainability import build_generic_shap_plots
                res = compute_shap_for_uplift(model=model, X=X_expl, seed=seed)
                imp = res.mean_abs_importance()

                def _save_imp2(p, _imp=imp):
                    _imp.to_csv(p)  # CSV-Artefakt vollständig; nur der Plot zeigt Top-N
                _log_temp_artifact(mlflow, _save_imp2, f"shap_importance_{champion_name}.csv")

                try:
                    # Generischer SHAP-Plot-Satz (funktioniert auch mit CausalForestDML)
                    shap_result = build_generic_shap_plots(
                        shap_result=res, X=X_expl, cate=uplift,
                        top_n=top_n, num_bins=num_bins,
                        bin_strategy=getattr(shap_cfg, "bin_strategy", "quantile"),
                        value_labels=_expl_value_labels,
                    )
                    for plot_key, display_name, fig in [
                        ("summary", "SHAP Summary", shap_result.summary),
                        ("cate_profiles", "CATE-Profile", shap_result.cate_profiles),
                        ("dependence", "SHAP Dependence", shap_result.shap_dependence),
                        ("scatter", "SHAP Scatter", shap_result.shap_scatter),
                    ]:
                        report.add_explainability_plot(display_name, fig)
                        def _save_plot2(p, _fig=fig):
                            _fig.savefig(p, dpi=160, bbox_inches="tight")
                            import matplotlib.pyplot as plt
                            plt.close(_fig)
                        _log_temp_artifact(mlflow, _save_plot2, f"SHAP_{plot_key}_{champion_name}.png")
                    self._logger.info("Generische SHAP-Plots für '%s' berechnet (%d Features).", champion_name, top_n)

                except Exception:
                    self._logger.info("Generischer SHAP-Plot-Satz fehlgeschlagen, nur Barplot.", exc_info=True)
                    def _save_bar2(p, _imp=imp):
                        save_importance_barplot(_imp, p, top_n=top_n, title=f"SHAP-Importance – {champion_name}")
                    _log_temp_artifact(mlflow, _save_bar2, f"shap_importance_{champion_name}.png")

                    # Barplot für HTML-Report
                    import matplotlib.pyplot as plt
                    _imp_plot = imp.head(top_n)[::-1]
                    _fig_bar, _ax = plt.subplots(figsize=(10, max(4, 0.25 * len(_imp_plot) + 2)))
                    _ax.barh(_imp_plot.index.astype(str), _imp_plot.values)
                    _ax.set_xlabel("Wichtigkeit")
                    _ax.set_title(f"SHAP-Importance – {champion_name} (Top {len(_imp_plot)} von {len(imp)})")
                    _fig_bar.tight_layout()
                    report.add_explainability_plot("SHAP-Importance", _fig_bar)
                    plt.close(_fig_bar)

                mlflow.log_param("explainability_method", "shap_generic")
                self._logger.info("Generische SHAP-Importance für '%s' berechnet.", champion_name)

        except Exception:
            self._logger.warning("SHAP-Analyse fehlgeschlagen.", exc_info=True)

    # ------------------------------------------------------------------
    # Hauptmethode
    # ------------------------------------------------------------------

    def run(self, export_bundle: bool | None = None, bundle_dir: str | None = None, bundle_id: str | None = None) -> AnalysisResult:
        """Startet den Analyselauf."""
        cfg = self.cfg

        # ── Fail-fast: Bundle-Zielkonflikt VOR dem teuren Lauf melden ──
        # Mit festem bundle_id bricht der Export sonst erst nach Training +
        # Evaluation ab (Überschreib-Schutz in create_bundle_dir). Ohne
        # bundle_id vergibt jeder Lauf eine Zeitstempel-ID — kein Konflikt.
        _b_enabled = export_bundle if export_bundle is not None else bool(getattr(cfg.bundle, "enabled", False))
        _b_id = bundle_id or getattr(cfg.bundle, "bundle_id", None)
        if _b_enabled and _b_id:
            from pathlib import Path as _BP
            _b_root = _BP(str(bundle_dir or cfg.bundle.base_dir)) / str(_b_id)
            if _b_root.exists():
                raise ValueError(
                    f"Bundle-Verzeichnis '{_b_root}' existiert bereits — der Lauf würde sonst erst "
                    "NACH Training und Evaluation am Überschreib-Schutz scheitern. Bestehende Bundles "
                    "werden nie überschrieben (können bereits deployt sein). Optionen: anderes "
                    "bundle.bundle_id wählen, das Verzeichnis löschen/verschieben, oder bundle_id "
                    "weglassen (Zeitstempel-ID je Lauf)."
                )

        # ── Harmlose sklearn-Warnung unterdrücken ──
        # EconML übergibt X intern mal als DataFrame (mit Spaltennamen), mal als
        # numpy-Array (ohne Namen). sklearn warnt dann bei predict(), obwohl die
        # Feature-Reihenfolge garantiert ist. Die Warnung ist rein kosmetisch und
        # würde das Log mit hunderten identischen Zeilen fluten.
        import warnings
        warnings.filterwarnings(
            "ignore",
            message="X does not have valid feature names",
            category=UserWarning,
            module=r"sklearn\.utils\.validation",
        )
        # MLflow filesystem-backend Deprecation-Warnung unterdrücken.
        # Die Migration zu SQLite/DB-Backend ist eine Infrastrukturentscheidung
        # und kein Handlungsbedarf für den einzelnen Analyselauf.
        warnings.filterwarnings(
            "ignore",
            message=".*filesystem tracking backend.*is deprecated",
            category=FutureWarning,
            module=r"mlflow",
        )
        # EconML nutzt intern den in sklearn veralteten Parameter 'force_all_finite',
        # der in sklearn 1.6 zu 'ensure_all_finite' umbenannt wurde. Die Warnung
        # ist rein kosmetisch — EconML wird das in einer zukünftigen Version
        # aktualisieren. Bis dahin unterdrücken wir die hundertfache Wiederholung.
        warnings.filterwarnings(
            "ignore",
            message=".*force_all_finite.*was renamed to.*ensure_all_finite",
            category=FutureWarning,
            module=r"sklearn",
        )
        # sklearn DataConversionWarning: "A column-vector y was passed when a 1d array
        # was expected." Tritt bei EconML-internen fit()-Aufrufen hundertfach auf.
        # Harmlos: ravel() wird automatisch angewendet.
        warnings.filterwarnings(
            "ignore",
            message=".*column-vector y was passed.*",
            category=UserWarning,
            module=r"sklearn",
        )
        warnings.filterwarnings(
            "ignore",
            message=".*column-vector y was passed.*",
            category=FutureWarning,
        )
        try:
            from sklearn.exceptions import DataConversionWarning
            warnings.filterwarnings("ignore", category=DataConversionWarning)
        except ImportError:
            pass
        # Optuna ExperimentalWarning: multivariate und constant_liar sind als
        # "experimental" markiert, aber seit Optuna 2.x stabil. Die Warnung
        # erscheint pro Study und flutet das Log unnötig.
        warnings.filterwarnings(
            "ignore",
            category=FutureWarning,
            module=r"optuna",
        )
        try:
            from optuna.exceptions import ExperimentalWarning
            warnings.filterwarnings("ignore", category=ExperimentalWarning)
        except ImportError:
            pass
        # EconML DRTester: Division-by-Zero und Invalid-Value Warnungen aus internen
        # Statistik-Berechnungen (cal_r_squared, TOC-Bootstrap, BLP p-values).
        # Numerisch harmlos: NaN/Inf werden von unserer _sanitize_dr abgefangen.
        warnings.filterwarnings(
            "ignore",
            category=RuntimeWarning,
            module=r"econml\.validate",
        )

        try:
            import mlflow
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError("MLflow ist nicht installiert. Für Analyseläufe wird MLflow benötigt (pip install mlflow).") from e

        # ── Globale Seeds setzen für maximale Reproduzierbarkeit ──
        # Neben den Konstruktor-Seeds (random_state=...) nutzen einige Bibliotheken
        # (EconML GRF, sklearn, numpy) den globalen Random-State. Ohne diese Zeilen
        # können Feature-Importances und Subsampling bei gleichen Daten variieren.
        # Hinweis: Bei parallel_level > 1 (n_jobs > 1) bleibt Thread-Scheduling
        # nicht-deterministisch — volle Reproduzierbarkeit nur mit parallel_level=1.
        _seed = cfg.constants.random_seed
        np.random.seed(_seed)
        import random
        random.seed(_seed)

        # ── Schritte zählen ──
        total = 4  # load, fs, train, eval
        if cfg.tuning.enabled:
            total += 1  # BLT
        if getattr(cfg, "final_model_tuning", None) is not None and cfg.final_model_tuning.enabled:
            total += 1  # fmt
        # CausalForest-Tuning als eigene Phase (vor dem Haupt-Training), wenn aktiviert
        _grf_tune_active = (
            any(n in (cfg.models.models_to_train or []) for n in ("CausalForestDML", "CausalForest"))
            and getattr(cfg.causal_forest, "tune_enabled", False)
        )
        if _grf_tune_active:
            total += 1  # grf
        if cfg.surrogate_tree.enabled:
            total += 1
        bundle_enabled = export_bundle if export_bundle is not None else cfg.bundle.enabled
        if bundle_enabled:
            total += 1
        if cfg.shap_values.calculate_shap_values:
            total += 1
        total += 1  # report
        step = [0]
        step_times = {}
        _last_step_start = [time.perf_counter()]
        _last_step_label = [None]

        def _progress(label: str):
            now = time.perf_counter()
            if _last_step_label[0] is not None:
                step_times[_last_step_label[0]] = now - _last_step_start[0]
            _last_step_start[0] = now
            _last_step_label[0] = label
            step[0] += 1
            msg = f"[rubin] Step {step[0]}/{total}: {label}"
            print(msg, flush=True)

        # ── Arbeitsverzeichnis (work_dir) auflösen ──
        # Alle erzeugten Artefakte (MLflow, Report, Cache) landen hier.
        # Priorität: RUBIN_WORK_DIR (Env) > constants.work_dir (Config) > ./runs
        work_dir = cfg.constants.resolved_work_dir
        os.makedirs(work_dir, exist_ok=True)
        self._work_dir = work_dir
        self._logger.info("Arbeitsverzeichnis: %s", work_dir)

        # MLflow Tracking: Alle Artefakte landen konsolidiert unter work_dir.
        # Falls MLFLOW_TRACKING_URI gesetzt ist, hat diese Vorrang (z.B. Remote-Server).
        # Sonst: lokales Tracking unter {work_dir}/mlruns.
        # File-Store-Opt-in BEDINGUNGSLOS — auch eine extern gesetzte
        # MLFLOW_TRACKING_URI kann auf einen File-Pfad zeigen; hinge das
        # Opt-in am if unten, crashte set_experiment genau dann.
        from rubin.utils.mlflow_compat import allow_file_store
        allow_file_store()
        if not os.environ.get("MLFLOW_TRACKING_URI"):
            # Lokaler File-Store ist hier der gewollte Betriebsmodus (Single-User-
            # Tracking, Artefakte konsolidiert unter work_dir; MLflow >=3.14
            # verlangt dafuer das Opt-in — bedingungslos gesetzt, s. u.).
            mlflow_dir = os.path.join(work_dir, "mlruns")
            mlflow.set_tracking_uri(f"file://{os.path.abspath(mlflow_dir)}")

        from rubin.utils.mlflow_compat import set_experiment_robust
        set_experiment_robust(mlflow, cfg.mlflow.experiment_name, logger=self._logger)

        # Prüfe ob DataPrep ein Experiment gespeichert hat (im Verzeichnis von x_file).
        # Falls ja und die Config noch den Default "rubin" verwendet, übernimm den
        # DataPrep-Experimentnamen, damit DataPrep- und Analyse-Runs im gleichen
        # Experiment landen.
        from pathlib import Path
        try:
            x_dir = Path(cfg.data_files.x_file).resolve().parent
            dp_exp_file = x_dir / ".mlflow_experiment"
            if dp_exp_file.is_file():
                dp_exp = dp_exp_file.read_text(encoding="utf-8").strip()
                if dp_exp and dp_exp == cfg.mlflow.experiment_name:
                    self._logger.info("MLflow-Experiment '%s' (identisch mit DataPrep).", dp_exp)
                elif dp_exp and cfg.mlflow.experiment_name == "rubin":
                    # Config hat den Default → DataPrep-Experiment übernehmen
                    set_experiment_robust(mlflow, dp_exp, logger=self._logger)
                    self._logger.info(
                        "MLflow-Experiment '%s' aus DataPrep übernommen (Config hatte Default 'rubin').",
                        dp_exp,
                    )
                elif dp_exp:
                    self._logger.info(
                        "DataPrep-Experiment '%s', Config nutzt '%s'. Verwende Config-Wert.",
                        dp_exp, cfg.mlflow.experiment_name,
                    )
        except Exception:
            pass

        # Run-Name: Wenn DataPrep einen Run-Namen erzeugt hat, denselben Suffix
        # verwenden (z.B. DataPrep "Datenaufbereitung – roter-falke" → Analyse "Analyse – roter-falke").
        # Bei User-eingegebenen Namen (z.B. "mein-test") wird dieser als Suffix übernommen.
        # So sind zusammengehörige Runs sofort erkennbar.
        from rubin.utils.run_names import generate_run_name
        _run_name = generate_run_name("Analyse")
        try:
            dp_run_file = x_dir / ".mlflow_run_name"
            if dp_run_file.is_file():
                dp_run = dp_run_file.read_text(encoding="utf-8").strip()
                if dp_run:
                    # Auto-generiert: "Datenaufbereitung – roter-falke" → Suffix "roter-falke"
                    # User-eingegeben: "mein-test" → Suffix "mein-test"
                    suffix = dp_run.split(" – ", 1)[1] if " – " in dp_run else dp_run
                    _run_name = f"Analyse – {suffix}"
                    self._logger.info("Run-Name-Suffix '%s' aus DataPrep übernommen.", suffix)
        except Exception:
            pass

        with mlflow.start_run(run_name=_run_name):
            mlflow.log_param("seed", cfg.constants.random_seed)
            mlflow.log_param("base_learner", cfg.base_learner.type)
            mlflow.log_param("parallel_level", cfg.constants.parallel_level)
            mlflow.log_param("study_type", getattr(cfg, "study_type", "rct"))
            mlflow.log_param("cross_validation_splits", cfg.data_processing.cross_validation_splits)
            mlflow.log_param("dml_crossfit_folds", cfg.data_processing.dml_crossfit_folds)

            # ── Config-YAML nach MLflow loggen ──
            if cfg.source_config_path and os.path.isfile(cfg.source_config_path):
                try:
                    mlflow.log_artifact(cfg.source_config_path)
                except Exception:
                    self._logger.warning("Config-YAML konnte nicht nach MLflow geloggt werden.", exc_info=True)
            else:
                # Kein Datei-Pfad (z.B. UI-generiert) → Config als YAML-Text loggen
                try:
                    import yaml
                    cfg_dict = cfg.model_dump(mode="json", exclude_none=True)
                    _log_temp_artifact(mlflow, lambda p: open(p, "w", encoding="utf-8").write(yaml.dump(cfg_dict, allow_unicode=True, sort_keys=False)), "config.yml")
                except Exception:
                    self._logger.warning("Config konnte nicht als Artefakt geloggt werden.", exc_info=True)

            # ── DataPrep-Config mitloggen (falls vorhanden) ──
            # Die DataPrep-Pipeline speichert ihre Konfiguration als dataprep_config.yml
            # im Output-Verzeichnis. Da x_file typischerweise im selben Verzeichnis liegt,
            # suchen wir dort nach der Datei.
            try:
                from pathlib import Path
                x_dir = Path(cfg.data_files.x_file).resolve().parent
                dp_cfg_path = x_dir / "dataprep_config.yml"
                if dp_cfg_path.is_file():
                    mlflow.log_artifact(str(dp_cfg_path))
                    self._logger.info("DataPrep-Config nach MLflow geloggt: %s", dp_cfg_path)
                # TMES-Maske + Datei-Zuordnung auch am ANALYSE-Lauf ablegen: Die
                # geloggten Predictions enthalten ALLE Zeilen — erst diese beiden
                # Artefakte machen den Lauf selbsterklärend (Eval-Subset = preds[mask],
                # Wellen-Schnitte via file_source).
                # Maske: vom KONFIGURIERTEN Pfad loggen — das ist die Datei, mit der
                # die Analyse wirklich rechnet (bei eigenem x_file-Pfad könnte in
                # dirname(x_file) eine fremde/alte Maske liegen).
                _mask_cfg_path = str(getattr(cfg.data_files, "eval_mask_file", "") or "")
                if _mask_cfg_path and Path(_mask_cfg_path).is_file():
                    mlflow.log_artifact(_mask_cfg_path)
                    self._logger.info("eval_mask.npy nach MLflow geloggt (Analyse-Lauf): %s", _mask_cfg_path)
                # file_source: neben x_file; Fallback neben der konfigurierten Maske
                # (deckt verschobene Artefakte, solange die Maske korrekt zeigt).
                _fs_candidates = [x_dir / "file_source.parquet"]
                if _mask_cfg_path:
                    _fs_candidates.append(Path(_mask_cfg_path).parent / "file_source.parquet")
                for _p in _fs_candidates:
                    if _p.is_file():
                        mlflow.log_artifact(str(_p))
                        self._logger.info("file_source.parquet nach MLflow geloggt (Analyse-Lauf): %s", _p)
                        break
                # Zeilen-Provenienz (welche Original-Zeilen überlebten Dedup/Balance)
                # ebenfalls an den Analyse-Lauf hängen — gleiche Fallback-Reihenfolge.
                _rp_candidates = [x_dir / "row_provenance.parquet"]
                if _mask_cfg_path:
                    _rp_candidates.append(Path(_mask_cfg_path).parent / "row_provenance.parquet")
                for _p in _rp_candidates:
                    if _p.is_file():
                        mlflow.log_artifact(str(_p))
                        self._logger.info("row_provenance.parquet nach MLflow geloggt (Analyse-Lauf): %s", _p)
                        break
                # Gruppen-Datei (Gruppen-CV): vom KONFIGURIERTEN Pfad, sonst neben x_file —
                # macht am Lauf nachvollziehbar, mit welcher Gruppenstruktur gefoldet wurde.
                _grp_cfg_path = str(getattr(cfg.data_files, "groups_file", "") or "")
                _grp_candidates = ([Path(_grp_cfg_path)] if _grp_cfg_path else []) + [x_dir / "groups.parquet"]
                for _p in _grp_candidates:
                    if _p.is_file():
                        mlflow.log_artifact(str(_p))
                        self._logger.info("groups.parquet nach MLflow geloggt (Analyse-Lauf): %s", _p)
                        break
            except Exception:
                pass  # Kein DataPrep-Output → kein Log, kein Fehler

            # Report-Collector initialisieren
            report = ReportCollector()
            report.add_config(cfg)
            report.run_name = _run_name
            try:
                report.add_dataprep_info(x_dir)
            except Exception:
                pass
            self._report = report

            import time as _time_mod
            _pipeline_start = _time_mod.perf_counter()

            # ── Pipeline Start ──
            self._logger.info("═" * 60)
            self._logger.info("rubin Pipeline Start")
            self._logger.info("═" * 60)
            _models_list = cfg.models.models_to_train
            self._logger.info(
                "Config: %d Modelle (%s), %s, %d-Fold CV, Parallel-Level %d",
                len(_models_list), ", ".join(_models_list),
                cfg.base_learner.type.upper(),
                cfg.data_processing.cross_validation_splits,
                cfg.constants.parallel_level,
            )
            # Internes Cross-Fitting Info (gilt für DML UND DRLearner)
            _dml_cv = cfg.data_processing.dml_crossfit_folds
            _mc = cfg.data_processing.mc_iters
            if _dml_cv != 2 or _mc:
                _mc_str = f", mc_iters={_mc}" if _mc else ""
                self._logger.info("Nuisance Cross-Fitting (DML + DR): %d interne Folds%s", _dml_cv, _mc_str)

            _tuning_parts = []
            if cfg.tuning.enabled:
                _tuning_parts.append(f"BL-Tuning ({cfg.tuning.n_trials} Trials)")
            if getattr(cfg, "final_model_tuning", None) and cfg.final_model_tuning.enabled:
                _tuning_parts.append(f"FMT ({cfg.final_model_tuning.n_trials} Trials)")
            if getattr(cfg.causal_forest, "tune_enabled", False):
                _cf_trials = getattr(cfg.causal_forest, "n_trials", 50)
                _tuning_parts.append(f"CFT ({_cf_trials} Trials)")
            if getattr(cfg.models, "ensemble", False):
                _tuning_parts.append("Ensemble")
            if _tuning_parts:
                self._logger.info("Aktiv: %s", " | ".join(_tuning_parts))

            # Validierungsmodus explizit loggen
            _val_mode = str(getattr(cfg.data_processing, "validate_on", "cross")).lower()
            _has_mask = getattr(cfg.data_files, "eval_mask_file", None)
            if _val_mode == "external":
                self._logger.info("Validierungsmodus: External Eval (separate Eval-Daten)")
            elif _has_mask:
                self._logger.info("Validierungsmodus: Train Many, Evaluate Some (eval_mask)")
            else:
                self._logger.info("Validierungsmodus: Cross-Validation (%d Folds, Seed=%d, Tuning-Seed=%d)",
                    cfg.data_processing.cross_validation_splits, cfg.constants.random_seed, cfg.constants.tuning_seed)

            _progress("Daten laden & Preprocessing")
            X, T, Y, S, eval_mask = self._load_inputs()
            # Gruppen-CV am Lauf dokumentieren (erst NACH _load_inputs bekannt)
            if getattr(self, "_groups", None) is not None:
                try:
                    mlflow.log_param("group_cv", "aktiv")
                    mlflow.log_metric("group_cv_n_groups", float(len(pd.unique(pd.Series(self._groups).astype(str)))))
                except Exception:
                    pass
                # Report: Gruppen-CV-Kachel in der Datenaufbereitungs-Sektion
                try:
                    _gs = pd.Series(self._groups).astype(str)
                    _src, _auto = getattr(self, "_groups_source", ("groups.parquet", True))
                    _gmode = ("external" if getattr(self.cfg.data_files, "eval_x_file", None)
                              else ("tmes" if eval_mask is not None else "cross"))
                    report.group_cv_info = {
                        "n_rows": int(len(_gs)),
                        "n_groups": int(_gs.nunique()),
                        "max_size": int(_gs.value_counts().max()),
                        "mean_size": float(len(_gs) / max(1, _gs.nunique())),
                        "source": str(_src).rsplit("/", 1)[-1],
                        "auto": bool(_auto),
                        "mode": _gmode,
                    }
                except Exception:
                    pass

            if eval_mask is not None:
                mlflow.log_param("eval_mask_mode", "train_many_evaluate_one")
                mlflow.log_metric("eval_mask_n_eval", int(eval_mask.sum()))
                mlflow.log_metric("eval_mask_n_total", len(eval_mask))

            use_external = str(getattr(cfg.data_processing, "validate_on", "cross")).lower() == "external"
            holdout_data = None

            # ── TMES (Train Many, Evaluate Some): Mask für Post-Training-Evaluation ──
            # TMES trainiert und cross-predictet auf ALLEN Daten (maximale statistische Power).
            # Die eval_mask wird erst bei der Evaluation angewendet: Uplift-Metriken,
            # DRTester-Plots und Policy Values werden nur auf dem Mask-Subset berechnet.
            # Kein Holdout-Split — alle Daten fließen ins Training und Cross-Prediction.
            if eval_mask is not None and not use_external:
                import numpy as _np
                _mask = _np.asarray(eval_mask).astype(bool)
                if _mask.any() and not _mask.all():
                    _n_eval = int(_mask.sum())
                    self._logger.info(
                        "TMES aktiviert: Training + Cross-Prediction auf allen %d Zeilen. "
                        "Evaluation (Metriken, Plots) nur auf %d Mask-Zeilen (%.1f%%).",
                        len(_mask), _n_eval, _n_eval / len(_mask) * 100,
                    )
                    mlflow.log_param("tmes_total_n", len(_mask))
                    mlflow.log_param("tmes_eval_n", _n_eval)
                else:
                    self._logger.warning(
                        "eval_mask ist leer oder umfasst alle Zeilen — TMES wird ignoriert."
                    )
                    eval_mask = None

            # X_full/T_full/Y_full werden nur für Bundle-Refit benötigt.
            # Kopie erst erstellen wenn nötig, spart ~2 GB bei normalen Läufen.
            if bundle_enabled:
                X_full, T_full, Y_full = X.copy(), np.asarray(T).copy(), np.asarray(Y).copy()
            else:
                X_full, T_full, Y_full = X, T, Y  # Referenz, keine Kopie

            if use_external:
                # Externe Evaluationsdaten laden
                self._logger.info("Validierungsmodus: external – lade separate Eval-Daten.")
                try:
                    X_eval = self._read_table(cfg.data_files.eval_x_file)
                    # Konsistenz mit Trainings-Repräsentation: bytes → str, NaN-Kategorien → "fehlend"
                    from rubin.utils.data_utils import decode_bytes_categories, fill_missing_categories
                    decode_bytes_categories(X_eval, logger=self._logger)
                    fill_missing_categories(X_eval, logger=self._logger)
                    T_eval = self._read_table(cfg.data_files.eval_t_file)["T"].to_numpy()
                    Y_eval = self._read_table(cfg.data_files.eval_y_file)["Y"].to_numpy()
                except FileNotFoundError as e:
                    self._logger.warning(
                        "Externe Eval-Dateien nicht gefunden: %s. "
                        "Fallback auf Cross-Validation.", e,
                    )
                    use_external = False
                    X_eval, T_eval, Y_eval = None, None, None

            if use_external and X_eval is not None:
                # Längen-Alignment prüfen
                n_eval = len(X_eval)
                if len(T_eval) != n_eval or len(Y_eval) != n_eval:
                    self._logger.warning(
                        "Eval-Dateien haben unterschiedliche Längen: X=%d, T=%d, Y=%d. "
                        "Fallback auf Cross-Validation.",
                        n_eval, len(T_eval), len(Y_eval),
                    )
                    use_external = False
                    X_eval, T_eval, Y_eval = None, None, None

            if use_external and X_eval is not None:
                # Feature-Alignment: X_eval muss dieselben Spalten wie X haben
                missing_cols = set(X.columns) - set(X_eval.columns)
                extra_cols = set(X_eval.columns) - set(X.columns)
                if missing_cols:
                    self._logger.warning(
                        "Eval-Daten: %d Features fehlen (in X aber nicht in X_eval): %s. "
                        "Fehlende Spalten werden mit 0 aufgefüllt.",
                        len(missing_cols), sorted(missing_cols)[:10],
                    )
                    for c in missing_cols:
                        X_eval[c] = 0
                if extra_cols:
                    self._logger.info("Eval-Daten: %d extra Spalten ignoriert.", len(extra_cols))
                    X_eval = X_eval[[c for c in X.columns if c in X_eval.columns] + list(missing_cols)]
                # Spaltenreihenfolge an X angleichen
                X_eval = X_eval[X.columns]

                S_eval = None
                if cfg.data_files.eval_s_file:
                    try:
                        col = cfg.historical_score.column
                        S_eval = self._read_table(cfg.data_files.eval_s_file)[col].to_numpy(dtype=float)
                        S_eval = np.nan_to_num(S_eval, nan=0.0, posinf=0.0, neginf=0.0)
                        if len(S_eval) != n_eval:
                            self._logger.warning(
                                "Eval S-Länge (%d) ≠ X_eval-Länge (%d). Score wird ignoriert.",
                                len(S_eval), n_eval,
                            )
                            S_eval = None
                    except Exception:
                        S_eval = None
                # Dtype-Konsistenz: Eval-Daten an Train-Dtypes angleichen,
                # damit es bei der Evaluation keine Dtype-Mismatches gibt.
                # Übernimmt ALLE Dtypes (int8, float32, category, ...) — nicht nur category.
                _n_dtype_aligned = 0
                for c in X_eval.columns:
                    if c in X.columns and str(X_eval[c].dtype) != str(X[c].dtype):
                        try:
                            X_eval[c] = X_eval[c].astype(X[c].dtype)
                            _n_dtype_aligned += 1
                        except Exception:
                            pass
                if _n_dtype_aligned:
                    self._logger.info(
                        "Eval-Daten: %d Spalten-Dtypes an Trainings-Dtypes angeglichen.",
                        _n_dtype_aligned,
                    )
                # Fail-fast: Auch die externen Eval-Daten müssen zur konfigurierten
                # Treatment-Struktur passen (gleiche Prüfung wie für Trainingsdaten).
                self._validate_treatment_arms(T_eval, context="externe Eval-Daten (eval_t_file)")
                holdout_data = (X_eval, T_eval, Y_eval, S_eval)
                mlflow.log_param("validation_mode", "external")
                mlflow.log_param("eval_n_rows", len(X_eval))
                self._logger.info("Eval-Daten: %d Zeilen, %d Features.", len(X_eval), X_eval.shape[1])
            else:
                mlflow.log_param("validation_mode", "cross")

            report.add_data_stats(X, T, Y, S)
            try:
                ate_fig = generate_ate_barplot(T, Y)
                if ate_fig is not None:
                    import matplotlib.pyplot as plt
                    from rubin.reporting.html_report import fig_to_base64
                    report.ate_barplot = fig_to_base64(ate_fig)
                    _log_figure_fast(mlflow, ate_fig, "barplot_Y_against_T.png")
                    plt.close(ate_fig)
            except Exception:
                self._logger.debug("ATE-Barplot konnte nicht erzeugt werden.", exc_info=True)
            if holdout_data is not None:
                # External Eval: Stats des separaten Eval-Datensatzes
                report.add_eval_data_stats(*holdout_data)
            elif eval_mask is not None:
                # TMES: holdout_data bleibt None (kein Holdout-Split) — die
                # Eval-Statistiken beschreiben das eval_mask-Subset, damit der
                # Report Umfang und Verteilung des bewerteten Subsets zeigt.
                _m = np.asarray(eval_mask, dtype=bool)
                report.add_eval_data_stats(
                    X[_m], np.asarray(T)[_m], np.asarray(Y)[_m],
                    (np.asarray(S)[_m] if S is not None else None),
                )

            # ── Segment-Benchmark-Spalten VOR der Feature-Selektion sichern ──
            # Der Benchmark braucht die Spalten nur zum Segmentieren, nicht als
            # Modell-Feature: Entfernt die Selektion sie aus X (und beim
            # External-Alignment aus dem Eval-X), bleiben sie hier für den
            # Benchmark erhalten (realer Vorfall: explizit deklarierte
            # FEATURES_FEHLEN_FLG flog aus X → Benchmark entfiel still).
            self._bench_seg_train_df = None
            self._bench_seg_eval_df = None
            try:
                _ev_cfg_b = getattr(cfg, "evaluation", None)
                _bcols_req = list(getattr(_ev_cfg_b, "benchmark_segments", None) or []) if _ev_cfg_b is not None else []
                if _bcols_req:
                    _by_up = {str(c).upper(): c for c in X.columns}
                    _found = [_by_up[str(n).upper()] for n in _bcols_req if str(n).upper() in _by_up]
                    if _found:
                        self._bench_seg_train_df = X[_found].copy()
                    if holdout_data is not None:
                        _xh_b = holdout_data[0]
                        _by_up_h = {str(c).upper(): c for c in _xh_b.columns}
                        _found_h = [_by_up_h[str(n).upper()] for n in _bcols_req if str(n).upper() in _by_up_h]
                        if _found_h:
                            self._bench_seg_eval_df = _xh_b[_found_h].copy()
                    # Fehlende Benchmark-Spalten zusätzlich aus analysis_columns.parquet
                    # auflösen (DataPrep-Seitenkanal für reine Analyse-Spalten, z. B.
                    # Datetime-Ableitungen wie Kohorte/Jahr — bewusst nie in X).
                    # Ausrichtung über den Zeilen-Index (df_frac-sicher: .reindex).
                    _miss_tr = [n for n in _bcols_req
                                if str(n).upper() not in {str(c).upper() for c in (
                                    list(self._bench_seg_train_df.columns) if self._bench_seg_train_df is not None else []) + list(X.columns)}]
                    if _miss_tr:
                        from pathlib import Path as _AP
                        _adir = _AP(str(self.cfg.data_files.x_file)).parent
                        _af = _adir / "analysis_columns.parquet"
                        if _af.exists():
                            _adf = pd.read_parquet(_af)
                            _by_a = {str(c).upper(): c for c in _adf.columns}
                            _hit = [_by_a[str(n).upper()] for n in _miss_tr if str(n).upper() in _by_a]
                            if _hit:
                                _aligned = _adf[_hit].reindex(X.index)
                                self._bench_seg_train_df = (_aligned if self._bench_seg_train_df is None
                                                            else pd.concat([self._bench_seg_train_df, _aligned], axis=1))
                                self._logger.info(
                                    "Segment-Benchmark: %d Spalte(n) aus analysis_columns.parquet aufgelöst "
                                    "(reine Analyse-Spalten, kein Modell-Feature): %s", len(_hit), _hit,
                                )
                            if holdout_data is not None:
                                _afe = _adir / "analysis_columns_eval.parquet"
                                if _afe.exists():
                                    _adfe = pd.read_parquet(_afe)
                                    _by_ae = {str(c).upper(): c for c in _adfe.columns}
                                    _hit_e = [_by_ae[str(n).upper()] for n in _miss_tr if str(n).upper() in _by_ae]
                                    if _hit_e:
                                        _aligned_e = _adfe[_hit_e].reindex(holdout_data[0].index)
                                        self._bench_seg_eval_df = (_aligned_e if self._bench_seg_eval_df is None
                                                                   else pd.concat([self._bench_seg_eval_df, _aligned_e], axis=1))
            except Exception:
                self._logger.warning("Segment-Benchmark-Spalten-Puffer fehlgeschlagen.", exc_info=True)

            _progress("Feature-Selektion")
            # Kategorischer Patch für Feature-Selektion: IMMER "both" weil
            # lgbm_importance IMMER LGBMRegressor nutzt (unabhängig vom Base-Learner)
            # und das Tuning danach den konfigurierten Base-Learner-Typ verwendet.
            with patch_categorical_features(X, base_learner_type="both"):
                X, removed = self._run_feature_selection(cfg, X, T, Y, mlflow)
            if removed.get("importance") or removed.get("high_correlation"):
                report.feature_selection_info["n_before"] = report.data_stats.get("n_features", 0)
                report.feature_selection_info["n_after"] = len(X.columns)
                # Vollständige Namenslisten für den Report (nicht nur Zählungen):
                # welche Features es ins Modell geschafft haben und welche warum
                # entfernt wurden — Nachvollziehbarkeit der Selektion.
                report.feature_selection_info["selected_features"] = [str(c) for c in X.columns]
                report.feature_selection_info["removed_correlation"] = [str(c) for c in removed.get("high_correlation", [])]
                report.feature_selection_info["removed_importance"] = [str(c) for c in removed.get("importance", [])]
                report.feature_selection_info["n_removed_correlation"] = len(removed.get("high_correlation", []))
                report.feature_selection_info["n_removed_importance"] = len(removed.get("importance", []))
                n_corr = len(removed.get("high_correlation", []))
                report.feature_selection_info["n_after_correlation"] = report.data_stats.get("n_features", 0) - n_corr

            # Feature-Alignment: external Eval-Daten auf selektierte Features reduzieren
            if holdout_data is not None:
                X_h, T_h, Y_h, S_h = holdout_data
                if list(X_h.columns) != list(X.columns):
                    X_h = X_h.reindex(columns=X.columns)
                    self._logger.info(
                        "Eval-Daten: Feature-Alignment auf %d selektierte Spalten angewendet.",
                        len(X.columns),
                    )
                    holdout_data = (X_h, T_h, Y_h, S_h)

            if removed:
                total_removed = sum(len(v) for v in removed.values() if isinstance(v, list))
                if total_removed:
                    self._logger.info(
                        "Feature-Selektion: %d → %d Features (-%d entfernt)",
                        X.shape[1] + total_removed, X.shape[1], total_removed,
                    )
            elif cfg.feature_selection.enabled:
                self._logger.info("Feature-Selektion: Alle %d Features beibehalten.", X.shape[1])

            if cfg.tuning.enabled:
                _progress("Base-Learner-Tuning")
            # Zweiter Patch mit post-FS Spaltenindizes (Spalten haben sich geändert).
            with patch_categorical_features(X, base_learner_type=cfg.base_learner.type) as cat_indices:
                if cat_indices:
                    mlflow.log_param("n_categorical_features", len(cat_indices))

                _log_ram(self._logger, "vor Tuning")
                tuned_params_by_model = self._run_tuning(cfg, X, T, Y, mlflow, _progress_cb=_progress)
                gc.collect()  # Tuner-Internals freigeben (Optuna Studies, Trial-Daten)
                _log_ram(self._logger, "nach BLT-Tuning")

                # _run_training emittiert Progress-Labels "CausalForest-Tuning" bzw.
                # "Training & Cross-Predictions" pro Modell-Phase (siehe dort).
                models, preds, fold_models = self._run_training(cfg, X, T, Y, tuned_params_by_model, holdout_data, mlflow, _progress_cb=_progress)
                selected_feature_columns = list(X.columns)
                gc.collect()  # Cross-Prediction: Fold-Modelle, deepcopy-Reste, OOF-Arrays freigeben
                _log_ram(self._logger, "nach Training")

                # ── Ensemble (optional): Gleichgewichtetes Mittel aller trainierten Modelle ──
                ENSEMBLE_NAME = "Ensemble"
                if getattr(cfg.models, "ensemble", False) and len(models) >= 2:
                    try:
                        from rubin.training import ShapeSafeEnsembleCate
                        is_mt = is_multi_treatment(T)
                        # Cross-Predictions mitteln
                        model_names = [n for n in models if n != ENSEMBLE_NAME]
                        # Y und T aus dem ersten Modell übernehmen (identisch für alle)
                        first_df = preds[model_names[0]]
                        # Index-Rahmen an den Prediction-Frames ausrichten — NICHT an len(X):
                        # im CV-Modus sind das len(X) OOF-Zeilen (identisch), im External-/
                        # Holdout-Modus aber die len(Eval) Holdout-Zeilen. Ein len(X)-Rahmen
                        # würde dort mit "Length of values (n_eval) does not match
                        # length of index (n_train)" crashen → Ensemble fehlte still.
                        ensemble_df = pd.DataFrame(index=pd.RangeIndex(len(first_df)))
                        if "Y" in first_df.columns:
                            ensemble_df["Y"] = first_df["Y"].values
                        if "T" in first_df.columns:
                            ensemble_df["T"] = first_df["T"].values

                        # ── Mitgliedschaft: Evaluation und Objekt MÜSSEN identisch sein ──
                        # Nur Modelle, die vollständige Predictions liefern, werden Mitglied:
                        # BT: Predictions_{n} vorhanden; MT: ALLE Arm-Spalten vorhanden.
                        if is_mt:
                            n_arms = int(T.max()) if hasattr(T, 'max') else int(np.max(T))
                            contributing = [
                                n for n in model_names
                                if all(f"Predictions_{n}_T{k}" in preds[n].columns for k in range(1, n_arms + 1))
                            ]
                        else:
                            contributing = [n for n in model_names if f"Predictions_{n}" in preds[n].columns]
                        _excluded = [n for n in model_names if n not in contributing]
                        if _excluded:
                            self._logger.warning(
                                "Ensemble: %s ohne (vollständige) Prediction-Spalten — von Evaluation "
                                "UND Objekt ausgeschlossen (Konsistenz evaluiert == exportiert).",
                                _excluded,
                            )
                        model_names = contributing
                        if len(model_names) < 2:
                            raise ValueError(
                                f"Ensemble übersprungen: nur {len(model_names)} Modell(e) mit "
                                f"vollständigen Predictions (mindestens 2 erforderlich)."
                            )

                        if is_mt:
                            for k in range(1, n_arms + 1):
                                arm_cols = [preds[n][f"Predictions_{n}_T{k}"] for n in model_names]
                                if arm_cols:
                                    ensemble_df[f"Predictions_{ENSEMBLE_NAME}_T{k}"] = np.mean(arm_cols, axis=0)
                                    ensemble_df[f"Train_{ENSEMBLE_NAME}_T{k}"] = np.nan
                            # OptimalTreatment
                            arm_pred_cols = [c for c in ensemble_df.columns if c.startswith(f"Predictions_{ENSEMBLE_NAME}_T")]
                            if arm_pred_cols:
                                vals = ensemble_df[arm_pred_cols].values
                                best_eff = np.nanmax(vals, axis=1)
                                best_arm = np.nanargmax(vals, axis=1) + 1
                                ensemble_df[f"OptimalTreatment_{ENSEMBLE_NAME}"] = np.where(best_eff > 0, best_arm, 0)
                        else:
                            pred_cols = [preds[n][f"Predictions_{n}"] for n in model_names]
                            if pred_cols:
                                ensemble_df[f"Predictions_{ENSEMBLE_NAME}"] = np.mean(pred_cols, axis=0)
                                ensemble_df[f"Train_{ENSEMBLE_NAME}"] = np.nan

                        # ShapeSafeEnsembleCate: Gleichgewichtung, Mitglieder-Outputs shape-normalisiert.
                        # member_names persistiert die Zusammensetzung für den Export-Rebuild.
                        model_list = [models[n] for n in model_names]
                        weights = np.ones(len(model_list)) / len(model_list)
                        ensemble_model = ShapeSafeEnsembleCate(
                            cate_models=model_list,
                            weights=weights,
                            member_names=list(model_names),
                        )
                        preds[ENSEMBLE_NAME] = ensemble_df
                        models[ENSEMBLE_NAME] = ensemble_model

                        # Fold-Aligned Predictions für Ensemble aus Einzelmodellen bauen.
                        # Jedes Einzelmodell hat fold_aligned_preds[k] = Champion_k.predict(X_all).
                        # Der Ensemble-Durchschnitt pro Fold ist ebenfalls leakage-frei,
                        # weil jeder Champion_k Fold k nie gesehen hat.
                        try:
                            _ens_fold_aligned = {}
                            _ens_fold_splits = None
                            _n_with_folds = 0
                            for _mn in model_names:
                                _mdf = preds.get(_mn)
                                if _mdf is not None:
                                    _mfa, _mfs = get_fold_aligned_data(_mdf)
                                    if _mfa and _mfs:
                                        if not _ens_fold_splits:
                                            _ens_fold_splits = _mfs
                                            _ens_fold_aligned = {k: np.array(v, dtype=float) for k, v in _mfa.items()}
                                        else:
                                            for k in _mfa:
                                                if k in _ens_fold_aligned:
                                                    _ens_fold_aligned[k] = _ens_fold_aligned[k] + np.array(_mfa[k], dtype=float)
                                        _n_with_folds += 1
                            if _n_with_folds >= 2 and _ens_fold_splits:
                                _ens_fold_aligned = {k: v / _n_with_folds for k, v in _ens_fold_aligned.items()}
                                store_fold_aligned_data(ensemble_df, _ens_fold_aligned, _ens_fold_splits)
                                self._logger.info(
                                    "Ensemble: Fold-Aligned Predictions aus %d Einzelmodellen gemittelt (leakage-frei).",
                                    _n_with_folds,
                                )
                        except Exception:
                            self._logger.debug("Ensemble: Fold-Aligned Predictions konnten nicht gebaut werden.", exc_info=True)
                        _log_temp_artifact(mlflow, lambda p, _df=ensemble_df: _df.to_csv(p, index=False, float_format="%.10g"), f"predictions_{ENSEMBLE_NAME}.csv")
                        mlflow.log_param("ensemble_enabled", True)
                        mlflow.log_param("ensemble_models", ",".join(model_names))
                        self._logger.info(
                            "Ensemble erstellt (ShapeSafeEnsembleCate, shape-normalisiert): %d Modelle gleichgewichtet (%s).",
                            len(model_names), ", ".join(model_names),
                        )
                    except Exception:
                        self._logger.warning("Ensemble-Erstellung fehlgeschlagen.", exc_info=True)

                _progress("Evaluation & Metriken")
                eval_summary: Dict[str, Dict[str, float]] = {}
                fitted_tester_bt = None
                try:
                    eval_summary, _, fitted_tester_bt = self._run_evaluation(cfg, X, T, Y, S, holdout_data, preds, models, tuned_params_by_model, mlflow, eval_mask=eval_mask)
                except Exception:
                    self._logger.warning("Uplift-Evaluation fehlgeschlagen.", exc_info=True)

                # ── Evaluations-Übersicht + Champion ──
                if eval_summary:
                    _sel_met = cfg.selection.metric
                    self._logger.info("─" * 60)
                    self._logger.info("Evaluation (%s):", _sel_met)
                    for _mn, _ms in sorted(eval_summary.items(), key=lambda x: x[1].get(_sel_met, 0), reverse=cfg.selection.higher_is_better):
                        _score = _ms.get(_sel_met)
                        _extra = " | ".join(f"{k}={v:.5g}" for k, v in _ms.items() if isinstance(v, (int, float)) and k != _sel_met and k in ("qini", "auuc", "policy_value"))
                        self._logger.info("  %-22s %s=%.6g  %s", _mn, _sel_met, _score if _score is not None else 0, _extra)
                    _champ = self._determine_champion(cfg, eval_summary, models)
                    if _champ:
                        _champ_score = eval_summary.get(_champ, {}).get(_sel_met, 0)
                        self._logger.info("═" * 60)
                        self._logger.info("Champion: %s (%s=%.6g)", _champ, _sel_met, _champ_score or 0)
                        self._logger.info("═" * 60)

                        # ── Dedizierte Top-Level-Metriken + Tags für MLflow-Overview ──
                        # Damit in der Experiment-Übersicht sofort sichtbar, welcher
                        # Run wie performt hat, ohne in den Run reinzuklicken.
                        # Columns müssen einmalig in der MLflow-UI als sichtbar ausgewählt
                        # werden (localStorage-persistiert, kein Server-Side-Default).
                        if _champ_score is not None:
                            mlflow.log_metric("champion_score", float(_champ_score))
                        mlflow.set_tag("rubin.champion_model", _champ)
                        mlflow.set_tag("rubin.selection_metric", _sel_met)
                        mlflow.set_tag("rubin.learner", cfg.base_learner.type or "catboost")
                        _val_mode = "external" if use_external else ("TMES" if eval_mask is not None else "cross")
                        mlflow.set_tag("rubin.validation_mode", _val_mode)
                        # Zusätzliche Champion-Metriken für Schnellvergleich
                        _champ_metrics = eval_summary.get(_champ, {})
                        for _extra_key in ("qini", "auuc", "policy_value"):
                            _ev = _champ_metrics.get(_extra_key)
                            if isinstance(_ev, (int, float)):
                                mlflow.log_metric(f"champion_{_extra_key}", float(_ev))

                # ── Surrogate-Einzelbaum (nur Champion) ──
                gc.collect()  # Evaluation: DRTester-Nuisance, Matplotlib-Figures, Metriken-DataFrames freigeben
                _log_ram(self._logger, "nach Evaluation")
                if eval_summary and cfg.surrogate_tree.enabled:
                    _progress("Surrogate-Tree")
                    champion_name = self._determine_champion(cfg, eval_summary, models)

                    if champion_name and champion_name in preds:
                        try:
                            self._logger.info("Trainiere Surrogate auf Champion %s (volle Evaluation inkl. DRTester).", champion_name)
                            surrogate_wrapper, surrogate_df = self._train_and_evaluate_surrogate(
                                cfg, X, T, Y, champion_name, preds, holdout_data,
                                models, eval_summary, mlflow,
                                surrogate_name=SURROGATE_MODEL_NAME,
                                run_drtester=True,
                                fitted_tester=fitted_tester_bt,
                                eval_mask=eval_mask,
                                S=S,
                            )
                            preds[SURROGATE_MODEL_NAME] = surrogate_df
                            models[SURROGATE_MODEL_NAME] = surrogate_wrapper
                        except Exception:
                            self._logger.warning("SurrogateTree (Champion) fehlgeschlagen.", exc_info=True)
                    else:
                        self._logger.warning("Surrogate-Tree: Kein Champion ermittelt, überspringe.")

                gc.collect()  # Nach Surrogate freigeben
                _log_ram(self._logger, "nach Surrogate")

                if bundle_enabled:
                    _progress("Bundle-Export")
                self._run_bundle_export(cfg, models, eval_summary, X, T, Y, X_full, T_full, Y_full, selected_feature_columns, holdout_data, export_bundle, bundle_dir, bundle_id, mlflow,
                                        tuned_params_by_model=tuned_params_by_model)
                self._run_optional_output(cfg, eval_summary, removed, preds)

                # ── Explainability (SHAP) ──
                if cfg.shap_values.calculate_shap_values:
                    _progress("Explainability")
                    try:
                        self._run_explainability(cfg, X, T, Y, models, eval_summary, mlflow, report, holdout_data=holdout_data, fold_models=fold_models)
                    except Exception:
                        self._logger.warning("Explainability-Schritt fehlgeschlagen.", exc_info=True)
                gc.collect()  # SHAP-Values (n_samples × n_features) + TreeExplainer freigeben
                _log_ram(self._logger, "nach Explainability")
            # ── Ende categorical patch — originale Methoden wiederhergestellt ──

            # ── RAM-Optimierung: Nicht mehr benötigte Objekte freigeben ──
            # Nach Bundle-Export und Prediction-Output werden nur noch
            # eval_summary und report für den HTML-Report benötigt.
            _champ = self._determine_champion(cfg, eval_summary, models) if eval_summary else None
            _keep = {_champ, SURROGATE_MODEL_NAME}
            for mname in list(models.keys()):
                if mname not in _keep:
                    del models[mname]
            preds.clear()
            del X_full, T_full, Y_full
            gc.collect()
            self._logger.info("RAM-Optimierung: Modelle, Predictions und X_full freigegeben.")

            # ── .rubin_cache: Immer schreiben, damit der Server den Report finden kann ──
            cache_dir = os.path.join(self._work_dir, ".rubin_cache")
            os.makedirs(cache_dir, exist_ok=True)

            # ── eval_summary.json → .rubin_cache + MLflow + output_dir ──
            try:
                cache_summary = os.path.join(cache_dir, "uplift_eval_summary.json")
                with open(cache_summary, "w", encoding="utf-8") as f:
                    json.dump(eval_summary, f, ensure_ascii=False, indent=2, default=float)
                _log_temp_artifact(mlflow, lambda p: open(p, "w", encoding="utf-8").write(
                    json.dumps(eval_summary, ensure_ascii=False, indent=2, default=float)
                ), "uplift_eval_summary.json")
                if cfg.optional_output.output_dir:
                    summary_path = os.path.join(cfg.optional_output.output_dir, "uplift_eval_summary.json")
                    os.makedirs(os.path.dirname(summary_path) or ".", exist_ok=True)
                    import shutil
                    shutil.copy2(cache_summary, summary_path)
            except Exception:
                self._logger.warning("eval_summary.json konnte nicht gespeichert werden.", exc_info=True)

            # ── HTML-Report generieren ──
            _progress("HTML-Report")
            try:
                # Modell-Metriken + Champion
                for mname, metrics in eval_summary.items():
                    report.model_metrics[mname] = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
                if eval_summary:
                    try:
                        report.champion_name = self._determine_champion(cfg, eval_summary, models) or ""
                    except Exception:
                        pass

                # ── Qini je Quelldatei (Champion) — Diagnose gepoolter Experimente ──
                if report.champion_name:
                    try:
                        _pfq = self._compute_per_file_qini(cfg, report.champion_name)
                        if _pfq:
                            report.per_file_qini = _pfq["rows"]
                            report.per_file_qini_models = _pfq["models"]
                            report.per_file_qini_hist_name = _pfq["hist_name"]
                            report.per_file_qini_champion = _pfq["champion"]
                    except Exception as _e:
                        self._logger.info("Je-Datei-Qini übersprungen: %s", _e)
                # ── Heterogeneity Assessment ──
                if eval_summary and report.champion_name:
                    try:
                        report.heterogeneity_assessment = self._compute_heterogeneity_assessment(
                            cfg, eval_summary, report.champion_name,
                        )
                    except Exception:
                        self._logger.warning("Heterogeneity-Assessment fehlgeschlagen.", exc_info=True)

                # Surrogate-Info
                if SURROGATE_MODEL_NAME in eval_summary:
                    report.surrogate_info = {
                        "champion": report.champion_name,
                        "metrics": {k: v for k, v in eval_summary[SURROGATE_MODEL_NAME].items() if isinstance(v, (int, float))},
                    }

                # Letzten Schritt abschließen + Timing (nach Setup, vor Generate)
                if _last_step_label[0] is not None:
                    step_times[_last_step_label[0]] = time.perf_counter() - _last_step_start[0]
                report.step_durations = step_times
                report.total_elapsed = sum(step_times.values())

                # Report generieren → .rubin_cache (immer) + MLflow + output_dir
                cache_report = os.path.join(cache_dir, "analysis_report.html")
                generate_html_report(report, cache_report)
                mlflow.log_artifact(cache_report)
                if cfg.optional_output.output_dir:
                    os.makedirs(cfg.optional_output.output_dir, exist_ok=True)
                    import shutil
                    shutil.copy2(cache_report, os.path.join(cfg.optional_output.output_dir, "analysis_report.html"))
                self._logger.info("HTML-Report geschrieben: %s", cache_report)
            except Exception:
                self._logger.warning("HTML-Report-Generierung fehlgeschlagen.", exc_info=True)

            _pipeline_elapsed = _time_mod.perf_counter() - _pipeline_start
            _mins = int(_pipeline_elapsed // 60)
            _secs = int(_pipeline_elapsed % 60)
            self._logger.info("═" * 60)
            self._logger.info("Pipeline abgeschlossen in %dm %ds", _mins, _secs)
            # Step-Zeiten
            for _step_name, _step_dur in step_times.items():
                self._logger.info("  %-28s %5.1fs", _step_name, _step_dur)
            self._logger.info("═" * 60)
            print(f"[rubin] Step {total}/{total}: Fertig", flush=True)
            return AnalysisResult(models=models, predictions=preds, removed_features=removed, eval_summary=eval_summary)
