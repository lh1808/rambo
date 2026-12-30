from __future__ import annotations

"""HTML-Report-Generator für rubin-Analyseläufe.

Erzeugt einen selbstständigen HTML-Report mit eingebetteten Plots (base64)
und rubinrotem Design (abgestimmt auf die Web-UI). Der Report wird
am Ende des Analyselaufs generiert und enthält alle relevanten Informationen
zu Input, Training und Output.
"""

import base64
import io
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List
from html import escape

import numpy as np
import pandas as pd

from rubin.utils.number_format import decimals_for, fmt_diff, fmt_num

_logger = logging.getLogger("rubin.reporting")


# ---------------------------------------------------------------------------
# Plot-Konvertierung
# ---------------------------------------------------------------------------

def fig_to_base64(fig) -> str:
    """Konvertiert eine Matplotlib-Figure in einen base64-PNG-String.

    Cached: Wenn die Figure bereits von mlflow.log_figure() gerendert wurde,
    wird der Cache genutzt statt erneut savefig() aufzurufen. Das spart bei
    großen Datensätzen mehrere Sekunden pro Plot."""
    # Cache prüfen: _rubin_png_cache wird von _log_figure_cached gesetzt
    cached = getattr(fig, "_rubin_png_cache", None)
    if cached is not None:
        return base64.b64encode(cached).decode("utf-8")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    png_bytes = buf.read()
    buf.close()
    encoded = base64.b64encode(png_bytes).decode("utf-8")
    try:
        import matplotlib.pyplot as plt
        plt.close(fig)
    except Exception:
        pass
    return encoded


def df_to_html(df: pd.DataFrame, max_rows: int = 50) -> str:
    """Konvertiert ein DataFrame in eine HTML-Tabelle.

    Kürzt bei Überlänge auf max_rows — dann mit sichtbarem Hinweis statt
    still (eine kommentarlos abgeschnittene Tabelle wirkt vollständig)."""
    total = len(df)
    if total > max_rows:
        df = df.head(max_rows)
    html = df.to_html(
        classes="dt", index=False, border=0,
        float_format=lambda x: f"{x:.6f}" if abs(x) < 1 else f"{x:.4f}",
    )
    if total > max_rows:
        html += (f'<p style="font-size:11.5px;color:#856404;margin:4px 0 0">'
                 f'Gekürzt: {max_rows} von {total} Zeilen angezeigt.</p>')
    return html


# ---------------------------------------------------------------------------
# Report-Collector
# ---------------------------------------------------------------------------

@dataclass
class ReportCollector:
    """Sammelt Daten während des Analyselaufs für den HTML-Report."""

    config_summary: Dict[str, Any] = field(default_factory=dict)
    config_raw: Dict[str, Any] = field(default_factory=dict)
    data_stats: Dict[str, Any] = field(default_factory=dict)
    eval_data_stats: Dict[str, Any] = field(default_factory=dict)  # Stats des externen Eval-Datensatzes
    feature_selection_info: Dict[str, Any] = field(default_factory=dict)
    tuning_scores: Dict[str, float] = field(default_factory=dict)
    tuning_skill_scores: Dict[str, float] = field(default_factory=dict)
    fmt_info: Dict[str, Any] = field(default_factory=dict)
    cft_results: List[Dict[str, Any]] = field(default_factory=list)
    model_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    model_plots: Dict[str, Dict[str, str]] = field(default_factory=dict)
    champion_name: str = ""
    champion_info: Dict[str, Any] = field(default_factory=dict)
    surrogate_info: Dict[str, Any] = field(default_factory=dict)
    explainability_plots: Dict[str, str] = field(default_factory=dict)
    explainability_info: Dict[str, Any] = field(default_factory=dict)
    ate_barplot: str = ""  # Base64-encoded ATE Barplot
    heterogeneity_assessment: Dict[str, Any] = field(default_factory=dict)
    qini_noise_info: Dict[str, Any] = field(default_factory=dict)
    segment_benchmark_info: Dict[str, Any] = field(default_factory=dict)
    per_file_qini: List[Dict[str, Any]] = field(default_factory=list)
    per_file_qini_models: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    per_file_qini_hist_name: str = ""
    per_file_qini_champion: str = ""
    step_durations: Dict[str, float] = field(default_factory=dict)
    total_elapsed: float = 0.0
    dataprep_info: Dict[str, Any] = field(default_factory=dict)
    # Gruppen-CV (Zwillings-Leakage-Prävention): von der Analyse gefüllt, wenn
    # eine Gruppen-Datei (groups.parquet / data_files.groups_file) aktiv war.
    group_cv_info: Dict[str, Any] = field(default_factory=dict)
    run_name: str = ""

    # Tuning plan (task-sharing details)
    tuning_plan: List[Dict[str, Any]] = field(default_factory=list)
    # FMT plan (per-model method details)
    fmt_plan: List[Dict[str, Any]] = field(default_factory=list)
    # Best hyperparameters found
    best_params: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    fmt_best_params: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    cft_best_params: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # Combined Loss Diagnostic (Bach et al., 2024)

    def add_config(self, cfg) -> None:
        """Extrahiert Config-Zusammenfassung."""
        self.config_summary = {
            "experiment_name": cfg.mlflow.experiment_name,
            "study_type": getattr(cfg, "study_type", "rct"),
            "seed": cfg.constants.random_seed,
            "tuning_seed": cfg.constants.tuning_seed,
            "parallel_level": cfg.constants.parallel_level,
            "base_learner": cfg.base_learner.type,
            "validate_on": cfg.data_processing.validate_on,
            "cv_splits": cfg.data_processing.cross_validation_splits,
            "dml_crossfit_folds": getattr(cfg.data_processing, "dml_crossfit_folds", 5),
            "tuning_cv_splits": getattr(cfg.tuning, "cv_splits", 5),
            "eval_mask_file": getattr(cfg.data_files, "eval_mask_file", None) or None,
            "treatment_type": cfg.treatment.type,
            "models": list(cfg.models.models_to_train or []),
            "tuning_enabled": cfg.tuning.enabled,
            "tuning_trials": cfg.tuning.n_trials if cfg.tuning.enabled else 0,
            "tuning_metric": "log_loss (Klassifikation) / neg_mse (Regression)",
            "tuning_skill_metric": "Skill Score (Klassifikation) / R² (Regression)",
            "tuning_single_fold": getattr(cfg.tuning, "single_fold", False),
            "tuning_overfit_penalty": getattr(cfg.tuning, "overfit_penalty", 0.0),
            "tuning_overfit_tolerance": getattr(cfg.tuning, "overfit_tolerance", 0.20),
            "tuning_overfit_max_penalized_gap": getattr(cfg.tuning, "overfit_max_penalized_gap", 1.0),
            "final_tuning_enabled": cfg.final_model_tuning.enabled,
            "final_tuning_trials": cfg.final_model_tuning.n_trials if cfg.final_model_tuning.enabled else 0,
            "final_tuning_models": getattr(cfg.final_model_tuning, "models", None),
            "final_tuning_single_fold": getattr(cfg.final_model_tuning, "single_fold", False),
            "final_tuning_cv_splits": getattr(cfg.final_model_tuning, "cv_splits", 5),
            "final_tuning_overfit_penalty": getattr(cfg.final_model_tuning, "overfit_penalty", 0.0),
            "final_tuning_overfit_tolerance": getattr(cfg.final_model_tuning, "overfit_tolerance", 0.10),
            "final_tuning_overfit_max_penalized_gap": getattr(cfg.final_model_tuning, "overfit_max_penalized_gap", 1.0),
            "final_tuning_scorer": getattr(cfg.final_model_tuning, "scorer", "auto"),
            "feature_selection_enabled": cfg.feature_selection.enabled,
            "feature_selection_methods": list(cfg.feature_selection.methods) if cfg.feature_selection.enabled else [],
            "feature_selection_max_features": cfg.feature_selection.max_features,
            "feature_selection_always_keep": list(getattr(cfg.feature_selection, "always_keep", None) or []),
            "feature_selection_corr_threshold": cfg.feature_selection.correlation_threshold,
            "surrogate_enabled": cfg.surrogate_tree.enabled,
            "selection_metric": cfg.selection.metric,
            "higher_is_better": cfg.selection.higher_is_better,
            "bundle_enabled": cfg.bundle.enabled,
            "causal_forest_tune": getattr(cfg.causal_forest, "tune_enabled", False),
            "causal_forest_scorer": getattr(cfg.causal_forest, "scorer", "auto"),
            "causal_forest_overfit_penalty": getattr(cfg.causal_forest, "overfit_penalty", 0.0),
            "causal_forest_overfit_tolerance": getattr(cfg.causal_forest, "overfit_tolerance", 0.10),
            "causal_forest_overfit_max_penalized_gap": getattr(cfg.causal_forest, "overfit_max_penalized_gap", 1.0),
            "reduce_memory": getattr(cfg.data_processing, "reduce_memory", True),
            "fill_na_method": getattr(cfg.data_processing, "fill_na_method", None),
            "mc_iters": cfg.data_processing.mc_iters,
            "mc_agg": getattr(cfg.data_processing, "mc_agg", "mean"),
        }

    def add_dataprep_info(self, x_dir) -> None:
        """Liest DataPrep-Konfiguration aus dem Datenverzeichnis."""
        from pathlib import Path
        p = Path(x_dir)
        try:
            import yaml
            dp_cfg_path = p / "dataprep_config.yml"
            if dp_cfg_path.is_file():
                raw = yaml.safe_load(dp_cfg_path.read_text(encoding="utf-8"))
                dp = raw.get("data_prep", raw) if isinstance(raw, dict) else {}
                self.dataprep_info = {
                    "data_files": dp.get("data_path", []),
                    "eval_files": dp.get("eval_data_path", []),
                    "eval_file_index": dp.get("eval_file_index", None),
                    "exclude_features": dp.get("exclude_features", None),
                    "exclude_features_applied": dp.get("exclude_features_applied", None),
                    "target": dp.get("target", "Y"),
                    "treatment": dp.get("treatment", "T"),
                    "score_name": dp.get("score_name", ""),
                    "fill_na_method": dp.get("fill_na_method", None),
                    "binary_target": dp.get("binary_target", False),
                    "deduplicate": dp.get("deduplicate", False),
                    "deduplicate_id_column": dp.get("deduplicate_id_column", None),
                    "group_column": dp.get("group_column", None),
                    "balance_treatments": dp.get("balance_treatments", False),
                    "kgs8_enrich": dp.get("kgs8_enrich", False),
                    "kgs8_file": dp.get("kgs8_file", None),
                    "kgs8_info": dp.get("kgs8_info", None),
                    "plz_enrich": dp.get("plz_enrich", False),
                    "plz_file": dp.get("plz_file", None),
                    "plz_info": dp.get("plz_info", None),
                    "geo_info": dp.get("geo_info", None),
                    "datetime_features": dp.get("datetime_features", False),
                    "datetime_info": dp.get("datetime_info", None),
                    "score_as_feature": dp.get("score_as_feature", False),
                    "feature_path": dp.get("feature_path", ""),
                    "multiple_files_option": dp.get("multiple_files_option", "merge"),
                    "delimiter": dp.get("delimiter", ","),
                    "output_path": dp.get("output_path", ""),
                    "log_to_mlflow": dp.get("log_to_mlflow", False),
                    "mlflow_experiment_name": dp.get("mlflow_experiment_name", ""),
                    "treatment_replacement": dp.get("treatment_replacement", {}),
                    "categorical_columns": dp.get("categorical_columns", []),
                }
        except Exception:
            pass

    def add_data_stats(self, X, T, Y, S=None) -> None:
        """Berechnet Datenstatistiken."""
        t_arr = np.asarray(T).ravel()
        y_arr = np.asarray(Y).ravel()
        groups = sorted(np.unique(t_arr).tolist())
        treatment_dist = {f"T={int(g)}": int(np.sum(t_arr == g)) for g in groups}
        outcome_rates = {f"T={int(g)}": float(np.mean(y_arr[t_arr == g])) for g in groups}
        ate = float(np.mean(y_arr[t_arr == 1]) - np.mean(y_arr[t_arr == 0])) if len(groups) == 2 else None
        n_numeric = sum(1 for c in X.columns if pd.api.types.is_numeric_dtype(X[c]))
        self.data_stats = {
            "n_rows": len(X), "n_features": X.shape[1],
            "n_numeric": n_numeric, "n_categorical": X.shape[1] - n_numeric,
            "n_treatment_groups": len(groups),
            "treatment_distribution": treatment_dist, "outcome_rates": outcome_rates,
            "ate_diff_in_means": ate, "outcome_rate_overall": float(np.mean(y_arr)),
            "has_historical_score": S is not None,
        }

    def add_plot(self, model_name: str, plot_name: str, fig) -> None:
        try:
            self.model_plots.setdefault(model_name, {})[plot_name] = fig_to_base64(fig)
        except Exception:
            _logger.debug("Plot %s für %s konnte nicht konvertiert werden.", plot_name, model_name)

    def add_eval_data_stats(self, X_eval, T_eval, Y_eval, S_eval=None) -> None:
        """Berechnet Statistiken des externen Eval-Datensatzes."""
        t_arr = np.asarray(T_eval).ravel()
        y_arr = np.asarray(Y_eval).ravel()
        groups = sorted(np.unique(t_arr).tolist())
        treatment_dist = {f"T={int(g)}": int(np.sum(t_arr == g)) for g in groups}
        outcome_rates = {f"T={int(g)}": float(np.mean(y_arr[t_arr == g])) for g in groups}
        ate = float(np.mean(y_arr[t_arr == 1]) - np.mean(y_arr[t_arr == 0])) if len(groups) == 2 else None
        n_features = X_eval.shape[1] if hasattr(X_eval, "shape") else 0
        self.eval_data_stats = {
            "n_rows": len(X_eval), "n_features": n_features,
            "n_treatment_groups": len(groups),
            "treatment_distribution": treatment_dist, "outcome_rates": outcome_rates,
            "ate_diff_in_means": ate, "outcome_rate_overall": float(np.mean(y_arr)),
            "has_historical_score": S_eval is not None,
        }

    def add_explainability_plot(self, name: str, fig) -> None:
        try:
            self.explainability_plots[name] = fig_to_base64(fig)
        except Exception:
            _logger.debug("Explainability-Plot %s konnte nicht konvertiert werden.", name)

    def add_step_duration(self, step: str, seconds: float) -> None:
        self.step_durations[step] = seconds

    def add_fmt_info(self, info: Dict[str, Any]) -> None:
        self.fmt_info = info

    def add_tuning_plan(self, plan: List[Dict[str, Any]]) -> None:
        """Speichert den Tuning-Plan (Task-Sharing-Details).
        Jeder Eintrag: {task_key, role, models, signature, objective}.
        """
        self.tuning_plan = plan

    def add_fmt_plan(self, plan: List[Dict[str, Any]]) -> None:
        """Speichert den FMT-Plan (pro-Modell Methode).
        Jeder Eintrag: {model, method, studies, trials, fits_per_trial, total_fits, note}.
        """
        self.fmt_plan = plan

    def add_best_params(self, task_key: str, params: Dict[str, Any]) -> None:
        """Speichert die besten Hyperparameter für einen Tuning-Task."""
        self.best_params[task_key] = params

    def add_fmt_best_params(self, model: str, params: Dict[str, Any]) -> None:
        """Speichert die besten Hyperparameter für ein FMT-Modell."""
        self.fmt_best_params[model] = params

    def add_cft_info(self, info: Dict[str, Any]) -> None:
        """Speichert CFT-Ergebnisse je Modell (best_score, n_trials, model_type, …).

        Wird pro getuntem CausalForest-Modell (CausalForest, CausalForestDML)
        aufgerufen und sammelt alle Ergebnisse in ``cft_results`` (einzige
        Quelle), damit der Report — wie FMT — beide Modelle zeigt.
        """
        # Doppelte Einträge desselben Modells ersetzen (nicht anhäufen).
        self.cft_results = [r for r in self.cft_results
                            if r.get("model_type") != info.get("model_type")]
        self.cft_results.append(info)

    def add_cft_best_params(self, model: str, params: Dict[str, Any]) -> None:
        """Speichert die besten Forest-Parameter für ein CFT-Modell."""
        self.cft_best_params[model] = params


# ---------------------------------------------------------------------------
# Explanations
# ---------------------------------------------------------------------------

_PLOT_EXPLANATIONS = {
    "cate_distribution": ("CATE-Verteilung", "Histogramm der vorhergesagten Treatment-Effekte (Out-of-Fold Cross-Predictions). Zeigt, ob das Modell heterogene Effekte erkennt oder zum Intercept kollabiert."),
    "cal_plot": ("Calibration Plot", "Prüft, ob die vorhergesagten Treatment-Effekte kalibriert sind. Punkte nahe der Diagonale = gute Kalibrierung."),
    "qini_plot": ("Qini Plot (DRTester)", "Kumulierter Uplift bei absteigender Sortierung nach CATE. Je weiter über Random, desto besser."),
    "toc_plot": ("TOC Plot", "Durchschnittlicher Treatment-Effekt für die Top-k% der am höchsten bewerteten Kunden."),
    "uplift_qini": ("Qini-Kurve", "Qini-Darstellung: Q(k) = Y_t − Y_c · N_t/N_c. Abstand zur Random-Linie = Qini-Koeffizient."),
    "uplift_percentile": ("Uplift by Percentile", "Durchschnittlicher Uplift pro Score-Dezil. Positive Balken links, null/negativ rechts = gute Sortierung."),
    "treatment_balance": ("Treatment Balance", "Treatment/Control-Verteilung über Score-Dezile. Starke Abweichungen → Propensity-Probleme."),
    "score_redistribution": ("Score-Redistribution", "Zeigt pro Dezil des CATE-Scores, welcher Anteil der Samples aus welchem Dezil des historischen Scores stammt. Starke Diagonale = hohe Übereinstimmung."),
}
_PLOT_PREFIX_EXPLANATIONS = {
    "qini_vs_": ("Qini-Vergleich", "Gegenüberstellung der Qini-Kurven: Modell vs. Referenzscore. Abstand = Mehrwert des kausalen Modells."),
    "policy_compare_vs_": ("Policy-Value-Vergleich", "Inkrementeller Nutzen (Policy Value) des Modells vs. Referenzscore für verschiedene Treat-Anteile."),
}
_METRIC_EXPLANATIONS = {
    "qini": "Fläche unter der Uplift-Kurve ggü. Random – je höher, desto besser.",
    "auuc": "Area Under Uplift Curve – normierte Version des Qini.",
    "uplift_at_10pct": "Uplift bei Top-10% Targeting.",
    "uplift_at_20pct": "Uplift bei Top-20% Targeting.",
    "uplift_at_50pct": "Uplift bei Top-50% Targeting.",
    "policy_value": "Gesamtnutzen der Policy: Uplift bei CATE ≥ 0 + vermiedener Schaden bei CATE < 0, gewichtet nach Gruppenanteil. Bei MT: Optimale Zuweisung über alle Arme vs. Control (IPW).",
}
_METRIC_PREFIX_EXPLANATIONS = {
    "qini_T": "Qini für Treatment-Arm {arm} vs. Control.",
    "auuc_T": "AUUC für Treatment-Arm {arm} vs. Control.",
    "uplift10_T": "Uplift bei Top-10% für Arm {arm}.",
    "uplift20_T": "Uplift bei Top-20% für Arm {arm}.",
    "uplift50_T": "Uplift bei Top-50% für Arm {arm}.",
    "policy_value_T": "Gesamtnutzen bei Arm {arm}: Uplift + vermiedener Schaden, gewichtet.",
}


def _get_metric_explanation(met: str) -> str:
    expl = _METRIC_EXPLANATIONS.get(met, "")
    if expl:
        return expl
    for prefix, template in _METRIC_PREFIX_EXPLANATIONS.items():
        if met.startswith(prefix):
            return template.format(arm=met[len(prefix):])
    return ""


def _fmt_dur(s: float) -> str:
    if s < 60:
        return f"{s:.1f}s"
    return f"{int(s // 60)}:{s % 60:04.1f}"


# ---------------------------------------------------------------------------
# HTML-Generator
# ---------------------------------------------------------------------------

_HET_SYM = {"strong": "✓", "moderate": "◐", "weak": "△", "none": "✗",
            "beats_both": "✓", "beats_qini": "◐", "hist_negative": "△", "behind": "✗"}


def _assessment_card(data, metrics_list, title_override=None):
    """Rendert eine Assessment-Karte im modernen Design."""
    color = data["color"]
    lvl = data.get("level", "none")
    label = title_override or data.get("label", "")
    sym = _HET_SYM.get(lvl, "●")

    # Dezenter linker Akzent-Streifen statt vollflächiger Hintergrundfarbe
    card = '<div style="margin:14px 28px;background:#fff;border-radius:var(--r);box-shadow:var(--sh);overflow:hidden;display:flex">'
    # Akzent-Streifen links
    card += f'<div style="width:5px;flex-shrink:0;background:{color}"></div>'
    card += '<div style="flex:1;padding:20px 24px">'

    # Header: Symbol + Label + Level-Badge
    _badge_bg = {"strong": "#e8f5ec", "moderate": "#fffbeb", "weak": "#fff3e6", "none": "#fef2f2",
                 "beats_both": "#e8f5ec", "beats_qini": "#fffbeb", "hist_negative": "#fff3e6", "behind": "#fef2f2",
                 "bench_captured": "#e8f5ec", "bench_gap": "#fffbeb", "bench_nothing": "#fff3e6"}.get(lvl, "#f5f5f5")
    card += '<div style="display:flex;align-items:center;gap:14px;margin-bottom:14px">'
    card += f'<span style="font-size:24px;color:{color};line-height:1">{sym}</span>'
    card += f'<div style="font-size:17px;font-weight:700;color:var(--text)">{escape(label)}</div>'
    _badge_text = {"strong": "stark", "moderate": "moderat", "weak": "schwach", "none": "keine",
                  "beats_both": "übertrifft", "beats_qini": "partiell", "hist_negative": "kein Uplift", "behind": "unterlegen",
                  "bench_captured": "eingefangen", "bench_gap": "Lücke", "bench_nothing": "nichts zu holen"}.get(lvl, lvl)
    card += f'<span style="font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:.8px;color:{color};background:{_badge_bg};padding:3px 10px;border-radius:20px">{_badge_text}</span>'
    card += '</div>'

    # Details
    for d in data.get("details", []):
        card += f'<div style="font-size:13px;color:var(--text-l);line-height:1.7;margin-bottom:2px">{escape(d)}</div>'

    # Metriken als Pill-Grid
    if metrics_list:
        card += '<div style="display:flex;gap:12px;margin-top:14px;flex-wrap:wrap">'
        for m_lbl, m_val in metrics_list:
            card += '<div style="background:var(--ruby-bg);border:1px solid var(--border);border-radius:8px;padding:8px 14px;min-width:80px">'
            card += f'<div style="font-size:10px;text-transform:uppercase;letter-spacing:.5px;color:var(--text-f);margin-bottom:3px">{m_lbl}</div>'
            card += f'<div style="font-size:15px;font-weight:700;color:var(--text);font-family:var(--mono)">{m_val}</div>'
            card += '</div>'
        card += '</div>'

    card += '</div></div>'
    return card


def _render_per_file_qini(collector) -> str:
    """Qini + Raten je Quelldatei (Champion) — Diagnose gepoolter Experimente.

    v3: Kernaussage-Banner mit mittlerem Delta, automatische Interpretation
    (Basisraten-Spreizung, Qini-Spannweite, Groessen-Dominanz, Training/Eval),
    Spalte "Uplift beob. (pp)", N mit Anteil, Header-Tooltips, sortierbare
    Spalten (GESAMT unten fixiert), Qini-Balken, Zebra, Overflow-Container."""
    pfq = collector.per_file_qini
    if not pfq:
        return ""
    def _esc(x):
        return str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    def _fmt_rate(v):
        return "\u2013" if v is None else f"{v:.2%}"
    def _fmt_qini(v):
        return ("<span title='unter 50 Beobachtungen je Arm in dieser Datei'>\u2013</span>"
                if v is None else fmt_num(v, _qd))
    def _uplift_pp(r):
        if r.get("y_rate_t") is None or r.get("y_rate_c") is None:
            return None
        return (r["y_rate_t"] - r["y_rate_c"]) * 100.0
    _role_badge = {
        "Training": '<span style="font-size:10.5px;padding:1px 8px;border-radius:10px;background:#eef2f7;color:#3b556e;white-space:nowrap">Training</span>',
        "Evaluation": '<span style="font-size:10.5px;padding:1px 8px;border-radius:10px;background:#fff3cd;color:#856404;white-space:nowrap">Evaluation</span>',
    }
    models = collector.per_file_qini_models or {}
    hist = collector.per_file_qini_hist_name or ""
    champ = collector.per_file_qini_champion or ""
    hist_map = models.get(hist, {}) if hist else {}
    has_role = any(r.get("role") for r in pfq)
    file_rows = [r for r in pfq if r["file"] != "GESAMT"]
    total_rows = [r for r in pfq if r["file"] == "GESAMT"]
    n_sum = sum(r["n"] for r in file_rows) or 1
    # Gemeinsame Nachkommastellen für ALLE Qini-Werte dieser Sektion (Champion, historischer
    # Score, übrige Modelle): bündig untereinander und fein genug, dass Unterschiede zwischen
    # Modellen sichtbar sind (bei seltenen Zielereignissen liegt Qini um 1e-4).
    _qd = decimals_for([r.get("qini") for r in pfq] + [q for mq in models.values() for q in (mq or {}).values()])

    # ── Kernaussage-Banner (Eval-Basis) + mittleres Delta ──
    banner = ""
    deltas = []
    if hist:
        _cmp_rows = [r for r in file_rows if not has_role or r.get("role") != "Training"]
        comp = [(r["qini"], hist_map.get(r["file"])) for r in _cmp_rows]
        comp = [(q, h) for q, h in comp if q is not None and h is not None]
        deltas = [q - h for q, h in comp]
        wins = sum(1 for d in deltas if d > 0)
        if comp:
            tone = ("#e8f5ec", "#1a7f37") if wins == len(comp) else (("#fef2f2", "#cf222e") if wins == 0 else ("#fffbeb", "#856404"))
            suffix = " (Evaluation)" if has_role else ""
            avg_d = sum(deltas) / len(deltas)
            banner = (
                f"<div style='display:inline-block;margin-bottom:10px;padding:6px 14px;border-radius:8px;"
                f"background:{tone[0]};color:{tone[1]};font-weight:600'>"
                f"{_esc(champ)} schl\u00e4gt {_esc(hist)} auf {wins} von {len(comp)} Dateien{suffix}"
                f" &nbsp;\u00b7&nbsp; \u00d8 \u0394 Qini = {fmt_diff(avg_d, _qd)}</div>"
            )

    # ── Automatische Interpretation (datengetrieben, 2-4 Punkte) ──
    notes = []
    rates_c = [(r["file"], r["y_rate_c"]) for r in file_rows if r.get("y_rate_c") is not None]
    if len(rates_c) >= 2:
        lo = min(rates_c, key=lambda x: x[1]); hi = max(rates_c, key=lambda x: x[1])
        spread_pp = (hi[1] - lo[1]) * 100.0
        if spread_pp >= 2.0:
            notes.append(
                f"Die Basisraten (Control) spreizen um <strong>{spread_pp:.1f} pp</strong>"
                f" ({_esc(lo[0])}: {_fmt_rate(lo[1])} bis {_esc(hi[0])}: {_fmt_rate(hi[1])})"
                " \u2014 deutliches Zeichen heterogener Experimente (Perioden/Populationen)."
            )
    qinis = [(r["file"], r["qini"]) for r in file_rows if r.get("qini") is not None]
    if len(qinis) >= 2:
        qlo = min(qinis, key=lambda x: x[1]); qhi = max(qinis, key=lambda x: x[1])
        notes.append(
            f"Qini-Spannweite des Champions: <strong>{fmt_num(qlo[1], _qd)}</strong> ({_esc(qlo[0])})"
            f" bis <strong>{fmt_num(qhi[1], _qd)}</strong> ({_esc(qhi[0])})."
            + (" Der Score funktioniert nicht auf allen Dateien gleich gut \u2014 Kandidaten f\u00fcr getrennte Modelle oder Regime-Features pr\u00fcfen." if (qhi[1] > 0 and qlo[1] < 0.5 * qhi[1]) else "")
        )
    big = max(file_rows, key=lambda r: r["n"]) if file_rows else None
    if big is not None and big["n"] / n_sum >= 0.45 and len(file_rows) >= 3:
        notes.append(
            f"<strong>{_esc(big['file'])}</strong> stellt {big['n'] / n_sum:.0%} der Zeilen"
            " \u2014 gepoolte Kennzahlen und das Training werden von dieser Datei dominiert."
        )
    if has_role and deltas:
        tr_cmp = [(r["qini"], hist_map.get(r["file"])) for r in file_rows if r.get("role") == "Training"]
        tr_deltas = [q - h for q, h in tr_cmp if q is not None and h is not None]
        if tr_deltas and deltas:
            avg_tr = sum(tr_deltas) / len(tr_deltas); avg_ev = sum(deltas) / len(deltas)
            if avg_tr - avg_ev > 0.005:
                notes.append(
                    "Auf den Trainings-Dateien liegt der Champion deutlich weiter vor dem historischen Score"
                    f" (\u00d8 \u0394 {fmt_diff(avg_tr, _qd)}) als auf der Evaluation ({fmt_diff(avg_ev, _qd)})"
                    " \u2014 Hinweis auf zeitliche Drift oder Regime-Unterschiede Richtung Eval-Periode."
                )
    interp = ""
    if notes:
        interp = ("<div style='max-width:900px;margin:4px 0 10px 0;padding:10px 14px;border-left:3px solid #6B0D15;"
                  "background:#faf6f6;border-radius:0 8px 8px 0'><strong>Lesart dieser Tabelle:</strong><ul style='margin:6px 0 0 18px;padding:0'>"
                  + "".join(f"<li style='margin:3px 0'>{n}</li>" for n in notes) + "</ul></div>")

    def _delta_cell(q, h):
        if q is None or h is None:
            return "<td style='text-align:right' data-v='-inf'>\u2013</td>"
        d = q - h
        color = "#1a7f37" if d > 0 else ("#cf222e" if d < 0 else "#57606a")
        return f"<td style='text-align:right;color:{color};font-weight:600' data-v='{d}'>{fmt_diff(d, _qd)}</td>"

    def _num_td(v, fmt, extra=""):
        dv = "-inf" if v is None else str(v)
        return f"<td style='text-align:right' data-v='{dv}'>{fmt(v)}{extra}</td>"

    def _row_html(r, total=False):
        cls = " class='pfq-total'" if total else ""
        if total:
            name_cell = ("<strong>GESAMT" + (" (Evaluation)" if has_role else "") + "</strong>")
        else:
            fn = _esc(r["file"])
            name_cell = f"<span style='display:inline-block;max-width:260px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;vertical-align:bottom' title='{fn}'>{fn}</span>"
        role_cell = ""
        if has_role:
            role_cell = "<td>" + ("" if total else _role_badge.get(r.get("role", ""), "")) + "</td>"
        n_txt = (lambda v: f"{v:,}" + ("" if total else f" <span style='color:#8a8a8a;font-size:11px'>({v / n_sum:.0%})</span>"))
        up = _uplift_pp(r)
        up_td = ("<td style='text-align:right' data-v='-inf'>\u2013</td>" if up is None
                 else f"<td style='text-align:right' data-v='{up}'>{up:+.2f}</td>")
        h_q = hist_map.get(r["file"])
        hist_cells = (_num_td(h_q, _fmt_qini) + _delta_cell(r["qini"], h_q)) if hist else ""
        return (
            f"<tr{cls}><td data-v='{_esc(r['file'])}'>{name_cell}</td>{role_cell}"
            + _num_td(r["n"], n_txt)
            + _num_td(r["treat_rate"], _fmt_rate)
            + _num_td(r["y_rate_t"], _fmt_rate)
            + _num_td(r["y_rate_c"], _fmt_rate)
            + up_td
            + _num_td(r["qini"], _fmt_qini)
            + hist_cells + "</tr>"
        )

    body = "".join(_row_html(r) for r in file_rows) + "".join(_row_html(r, total=True) for r in total_rows)
    role_head = "<th title='Evaluation: Zeilen der Eval-Maske (Report-Hauptmetrik). Training: leakage-freie OOF-Predictions dieser Datei.'>Rolle</th>" if has_role else ""
    hist_head = ((f"<th class='pfq-s' title='Qini des historischen Scores auf derselben Datei'>Qini {_esc(hist)}</th>"
                  f"<th class='pfq-s' title='Qini-Differenz Champion minus historischer Score: gr\u00fcn = Champion vorn'>\u0394 Champion \u2212 {_esc(hist)}</th>") if hist else "")
    champ_label = _esc(champ) if champ else "Champion"
    html = (
        "<style>"
        "#pfq-wrap{overflow-x:auto}"
        "#pfq-tbl{font-variant-numeric:tabular-nums}"
        "#pfq-tbl thead th{position:sticky;top:0;background:#fff;z-index:1}"
        "#pfq-tbl thead th.pfq-s{cursor:pointer;user-select:none}"
        "#pfq-tbl thead th.pfq-s:hover{color:#6B0D15}"
        "#pfq-tbl tbody tr:nth-child(even):not(.pfq-total){background:#fcfafa}"
        "#pfq-tbl tbody tr:hover{background:#faf6f6}"
        "#pfq-tbl tbody tr.pfq-total{background:#faf6f6;font-weight:600;border-top:2px solid #d0c8c9}"
        "#pfq-tbl tbody tr.pfq-total:hover{background:#f3ecec}"
        "</style>"
        + banner + interp +
        "<p class='muted' style='max-width:900px'>Jede Zeile bewertet den Champion-Score NUR auf den Zeilen"
        " einer Quelldatei \u2014 so wird sichtbar, ob der gepoolte Qini von einzelnen Experimenten getragen"
        " wird. \u2013 bei Qini: zu wenige Beobachtungen je Arm (Tooltip). Spalten mit \u21c5 sind per Klick"
        " sortierbar; die GESAMT-Zeile bleibt unten."
        + (" Zeilen mit Rolle <em>Training</em> sind auf den leakage-freien OOF-Predictions der jeweiligen"
           " Datei gerechnet; GESAMT und die Report-Hauptmetriken beziehen sich auf die Evaluation." if has_role else "")
        + (" Die Detail-Matrix \u201ealle Modelle\u201c enth\u00e4lt auch die Referenz-Scores (historischer"
           " Score, Segment-Benchmark) \u2014 mit identischer Qini-Mechanik auf denselben Zeilen bewertet."
           if any(k in models for k in ((hist,) if hist else ()) ) or any("benchmark" in str(k) for k in models) else "")
        + "</p>"
        f"<div id='pfq-wrap'><table id='pfq-tbl'><thead><tr>"
        f"<th class='pfq-s'>Datei</th>{role_head}"
        f"<th class='pfq-s' title='Zeilen dieser Datei (Anteil an allen Tabellen-Zeilen)'>N</th>"
        f"<th class='pfq-s' title='Anteil Treatment-Zeilen in dieser Datei'>Treatment-Rate</th>"
        f"<th class='pfq-s' title='Outcome-Rate der Treatment-Gruppe'>Y-Rate (Treatment)</th>"
        f"<th class='pfq-s' title='Outcome-Rate der Control-Gruppe (Basisrate)'>Y-Rate (Control)</th>"
        f"<th class='pfq-s' title='Beobachteter Roh-Uplift: Y-Rate Treatment minus Control, in Prozentpunkten'>Uplift beob. (pp)</th>"
        f"<th class='pfq-s' title='Qini-Koeffizient des Champion-Scores, gerechnet nur auf dieser Datei'>Qini {champ_label}</th>{hist_head}"
        f"</tr></thead><tbody>{body}</tbody></table></div>"
        "<p class='muted' style='font-size:11px;margin-top:6px'>Die GESAMT-Zeile entspricht exakt der"
        " Qini-Hauptmetrik des Champions im Modellvergleich (identische Rechnung, identische Datenbasis).</p>"
        "<script>(function(){var t=document.getElementById('pfq-tbl');if(!t)return;"
        "var dir={};t.querySelectorAll('thead th.pfq-s').forEach(function(th){"
        "th.innerHTML+=' \u21c5';"
        "th.addEventListener('click',function(){"
        "var idx=Array.prototype.indexOf.call(th.parentNode.children,th);"
        "var tb=t.tBodies[0];var rows=Array.prototype.slice.call(tb.rows);"
        "var tot=rows.filter(function(r){return r.classList.contains('pfq-total')});"
        "rows=rows.filter(function(r){return !r.classList.contains('pfq-total')});"
        "dir[idx]=!dir[idx];var asc=dir[idx];"
        "rows.sort(function(a,b){var av=a.cells[idx].getAttribute('data-v'),bv=b.cells[idx].getAttribute('data-v');"
        "var an=av==='-inf'?-Infinity:parseFloat(av),bn=bv==='-inf'?-Infinity:parseFloat(bv);"
        "if(!isNaN(an)&&!isNaN(bn))return asc?an-bn:bn-an;"
        "return asc?String(av).localeCompare(String(bv)):String(bv).localeCompare(String(av));});"
        "rows.concat(tot).forEach(function(r){tb.appendChild(r)});});});})();</script>"
    )
    other = {m: q for m, q in models.items() if m not in (champ,)}
    if other:
        files = [r["file"] for r in pfq]
        mnames = sorted(other.keys())
        head = "".join(f"<th>{_esc(m)}{' (historisch)' if m == hist else ''}</th>" for m in mnames)
        dash = "\u2013"  # außerhalb des f-Strings: Backslash im f-String erst ab Python 3.12
        obody = "".join(
            "<tr><td>" + (_esc(f) if f != "GESAMT" else "<strong>GESAMT</strong>") + "</td>"
            + "".join(f"<td style='text-align:right'>{(dash if other[m].get(f) is None else fmt_num(other[m].get(f), _qd))}</td>" for m in mnames)
            + "</tr>"
            for f in files
        )
        html += (
            f"<details style='margin-top:12px'><summary style='cursor:pointer;font-weight:600'>Qini je Datei"
            f" \u2014 alle Modelle ({len(mnames)})</summary>"
            f"<table style='margin-top:8px;font-variant-numeric:tabular-nums'><thead><tr><th>Datei</th>{head}</tr></thead>"
            f"<tbody>{obody}</tbody></table></details>"
        )
    return html


def _render_heterogeneity(collector) -> str:
    """Baut den Inhalt der Heterogenitäts-Sektion (leerer String, wenn keine Daten)."""
    ha = collector.heterogeneity_assessment
    qn = getattr(collector, "qini_noise_info", {}) or {}
    sb = getattr(collector, "segment_benchmark_info", {}) or {}
    if not ha and not qn and not sb:
        return ""
    ha = ha or {}
    het = ha.get("heterogeneity")
    hc = ha.get("hist_comparison")
    bc = ha.get("benchmark_comparison")

    h2 = ''
    # Karte 1: Heterogenität
    if het:
        h2 += _assessment_card(het, [
            ("Champion", escape(het.get("champion", ""))),
            ("Qini", fmt_num(het.get("champion_qini", 0))),
            ("Policy Value", fmt_num(het.get("champion_pv", 0))),
            ("Konzentration", f'{het.get("concentration",0):.1f}×'),
            ("Konsens", f'{het.get("n_positive_qini",0)}/{het.get("n_models",0)}'),
        ])

    # Karte 2: Historischer Score-Vergleich (nur wenn vorhanden)
    if hc:
        # Champion und historischer Score stehen nebeneinander: gleiche Stellenzahl je
        # Kennzahl, die Differenz mit Vorzeichen und mindestens einer sichtbaren Ziffer.
        _dq = decimals_for([hc["champion_qini"], hc["hist_qini"]])
        _dp = decimals_for([hc["champion_pv"], hc["hist_pv"]])
        hist_details = [
            f'Qini: Champion {fmt_num(hc["champion_qini"], _dq)} vs. {hc["hist_name"]} '
            f'{fmt_num(hc["hist_qini"], _dq)} ({fmt_diff(hc["qini_diff"], _dq)}).',
            f'Policy Value: Champion {fmt_num(hc["champion_pv"], _dp)} vs. {hc["hist_name"]} '
            f'{fmt_num(hc["hist_pv"], _dp)} ({fmt_diff(hc["pv_diff"], _dp)}).',
        ]
        hc_with_details = {**hc, "details": hist_details}
        h2 += _assessment_card(hc_with_details, [
            ("Champion Qini", fmt_num(hc["champion_qini"], _dq)),
            (f'{escape(hc["hist_name"])} Qini', fmt_num(hc["hist_qini"], _dq)),
            ("Δ Qini", fmt_diff(hc["qini_diff"], _dq)),
            ("Δ Policy Value", fmt_diff(hc["pv_diff"], _dp)),
        ], title_override=hc["label"])

    # Karte 3: Segment-Benchmark-Vergleich (Drei-Stufen-Diagnose)
    if bc:
        h2 += _assessment_card(bc, [
            ("Benchmark Qini", fmt_num(bc.get("bench_qini", 0), decimals_for([bc.get("bench_qini", 0), bc.get("champion_qini", 0)]))),
            ("Champion Qini", fmt_num(bc.get("champion_qini", 0), decimals_for([bc.get("bench_qini", 0), bc.get("champion_qini", 0)]))),
            ("Segmente", f'{bc.get("n_segments", 0)}'),
            ("τ²", f'{bc.get("tau2", 0):.2e}'),
        ])

    # Karte 4: Qini-Rauschband (Permutations-Null) — Einordnung aller Qini-Werte
    if qn:
        _two = 2.0 * float(qn.get("sd", 0.0))
        # Stellenzahl wie der Champion-Qini, gegen den das Band gelesen wird.
        _dn = decimals_for([qn.get("lo", 0), qn.get("hi", 0), _two, (het or {}).get("champion_qini")])
        _g_txt = "gruppenweise permutiert" if qn.get("grouped") else "zeilenweise permutiert"
        h2 += '<div style="margin:14px 28px;background:#fff;border-radius:var(--r);box-shadow:var(--sh);padding:20px 24px">'
        h2 += '<div style="font-size:15px;font-weight:700;margin-bottom:8px">Qini-Rauschband (Permutations-Null)</div>'
        h2 += (f'<div style="font-size:13px;color:var(--text-l);line-height:1.7">Auf diesem Eval-Kontext '
               f'(n={qn.get("n", 0):,}) erreicht ein Score <strong>ohne jedes Signal</strong> Qini-Werte im Band '
               f'<strong>[{fmt_num(qn.get("lo", 0), _dn)}, {fmt_num(qn.get("hi", 0), _dn)}]</strong> (2σ = ±{fmt_num(_two, _dn)}; '
               f'{qn.get("n_permutations", 0)} Permutationen, {_g_txt}). '
               f'Qini-Werte innerhalb dieses Bands — egal ob Modell, historischer Score oder Benchmark — '
               f'sind von Zufall nicht unterscheidbar. In den Qini-Plots erscheint das Band als graue Zone.</div>')
        h2 += ('<details style="margin-top:10px"><summary style="font-size:12px;color:var(--text-f);cursor:pointer">'
               'Wie wird das Rauschband erzeugt — und warum braucht man es?</summary>'
               '<div style="font-size:12px;color:var(--text-l);line-height:1.7;margin-top:8px">'
               'Y und T bleiben fest, der Score wird viele Male rein zufällig vergeben; je Permutation wird die '
               'komplette Qini-Kurve berechnet. Das 95%-Envelope dieser Null-Kurven zeigt, wie viel Qini das '
               'Bernoulli-Rauschen der Outcomes allein erzeugt — bei niedrigen Response-Raten ist diese Zone oft '
               'so groß wie realistische Effekte. Bei Gruppen-Folds wird gruppenweise permutiert (jede Gruppe '
               'erbt EINEN Score), weil zeilenweises Permutieren das Band bei geclusterten Daten unterschätzt. '
               'Das Band hängt nur von (Y, T, n) ab und gilt daher für alle Scores dieses Laufs gleichermaßen. '
               'Wichtig: Trainings-/Tuning-OOF-Metriken sind zusätzlich selektionsverzerrt (Maximum über viele '
               'Trials, Gewinner-Fluch) und daher grundsätzlich NICHT mit den Eval-Werten hier vergleichbar.'
               '</div></details>')
        h2 += '</div>'

    # Segment-Benchmark: Methodik + ΔATE-Tabelle
    if sb:
        h2 += '<div style="margin:14px 28px;background:#fff;border-radius:var(--r);box-shadow:var(--sh);padding:20px 24px">'
        h2 += '<div style="font-size:15px;font-weight:700;margin-bottom:8px">Segment-Benchmark: Treatment-Effekte je deklariertem Segment</div>'
        _mode_txt = {"cross": "out-of-fold (GroupAware-KFold)", "tmes": "aus den Trainings-Zeilen (außerhalb der Eval-Maske)", "external": "aus den Trainingsdaten"}.get(sb.get("mode"), str(sb.get("mode", "")))
        _qp = sb.get("q_pvalue")
        _qp_txt = f" (Homogenitätstest p = {_qp:.3f})" if isinstance(_qp, (int, float)) else ""
        _het_txt = (f"Zwischen-Segment-Heterogenität belegbar{_qp_txt} — der Benchmark rankt die Segmente."
                    if sb.get("heterogeneity_detected") else
                    f"Zwischen-Segment-Heterogenität statistisch NICHT belegbar{_qp_txt} — der Score kollabiert (fast) auf den Gesamt-ATE; aus diesen Segmenten ist kein Qini zu holen.")
        h2 += (f'<div style="font-size:13px;color:var(--text-l);line-height:1.7">Spalten: <strong>{escape(", ".join(sb.get("columns", [])))}</strong> '
               f'({sb.get("n_segments", 0)} Segmente) · Schätzung {escape(_mode_txt)} · '
               f'{"Cluster-robuste SEs (Gruppen)" if sb.get("grouped") else "zeilenweise SEs"} · '
               f'Benchmark-Qini: <strong>{fmt_num(sb.get("qini", 0))}</strong><br>{_het_txt}</div>')
        _restored = sb.get("restored_after_fs") or []
        if _restored:
            h2 += ('<div style="font-size:12px;color:var(--text-l);margin-top:6px">ℹ ' + escape(", ".join(_restored)) +
                   ' wurde(n) von der Feature-Selektion aus X entfernt und für den Benchmark aus dem Original-X '
                   'wiederhergestellt (nur Segmentierung, kein Modell-Feature). Als Modell-Feature behalten → '
                   '<code>feature_selection.always_keep</code>.</div>')
        _skips = sb.get("skipped_columns") or []
        if _skips:
            h2 += '<div style="font-size:12px;color:#b35900;margin-top:6px">Übersprungen: ' + escape("; ".join(f'{x["column"]} ({x["reason"]})' for x in _skips)) + '</div>'
        rows = sb.get("table") or []
        if rows:
            # Zusammenfassungszeile: Priorisierung (BH-belegt ▲/▼) + absolute Einordnung
            _up = [r["segment"] for r in rows if r.get("direction") == "above"]
            _down = [r["segment"] for r in rows if r.get("direction") == "below"]
            _tend = [r["segment"] for r in rows if r.get("tendency")]
            _below = [r["segment"] for r in rows if r.get("verdict") == "below_threshold"]
            _eff = sum(1 for r in rows if r.get("verdict") == "effective")
            _inc = sum(1 for r in rows if r.get("verdict") == "inconclusive")
            _has_prio = any(r.get("p_contrast") is not None for r in rows)
            if _has_prio:
                _parts = []
                _fmt_names = lambda xs: ", ".join("\u201e" + escape(str(x)) + "\u201c" for x in xs)
                _parts.append("Priorisierung: " + (("belegt überdurchschnittlich: <strong>" + _fmt_names(_up) + "</strong>") if _up else "kein Segment belegt überdurchschnittlich"))
                if _down:
                    _parts.append("belegt unterdurchschnittlich: <strong>" + _fmt_names(_down) + "</strong>")
                if _tend:
                    _parts.append("Tendenzen (unkorrigiert auffällig): " + _fmt_names(_tend))
                _parts.append("Depriorisierung: " + (("<strong>unter Schwelle belegt: " + _fmt_names(_below) + "</strong>") if _below else "kein Segment unter der Schwelle belegt"))
                _parts.append(f"wirksam belegt: {_eff} · unentscheidbar: {_inc} von {len(rows)}")
                h2 += ('<div style="font-size:12.5px;color:var(--text);background:var(--ruby-bg);border:1px solid var(--border);'
                       'border-radius:8px;padding:10px 14px;margin-top:12px;line-height:1.6">' + " · ".join(_parts) + "</div>")
            _dirm = {"above": "▲", "below": "▼"}
            _verd = {
                "effective": '<span style="font-size:10px;font-weight:700;color:#1a7f37;background:#e8f5ec;padding:2px 8px;border-radius:10px;white-space:nowrap">wirksam belegt</span>',
                "below_threshold": '<span style="font-size:10px;font-weight:700;color:#9B111E;background:#fef2f2;padding:2px 8px;border-radius:10px;white-space:nowrap">unter Schwelle</span>',
                "inconclusive": '<span style="font-size:10px;font-weight:600;color:#57606a;background:#eef2f7;padding:2px 8px;border-radius:10px;white-space:nowrap">unentscheidbar</span>',
            }
            h2 += ('<div class="tbl-scroll" style="margin-top:10px"><table class="dt"><thead><tr>'
                   '<th>Segment</th><th>n</th><th>T-Rate</th><th>ΔATE</th><th>CI 95%</th><th>z</th>'
                   '<th>Δ vs. Rest [CI]</th><th>p roh / adj.</th><th>Richtung</th><th>Einordnung</th>'
                   '<th>ATE (geshrunken)</th></tr></thead><tbody>')
            # Effekte je Segment liegen in der Größenordnung des ATE — gemeinsame Stellenzahl
            # für ΔATE, Konfidenzgrenzen, Kontraste und geshrunkenen ATE.
            _da = decimals_for([r.get(k) for r in rows for k in ("ate", "ci_lo", "ci_hi", "delta_vs_rest", "ate_shrunk")])
            _fa = lambda v: fmt_num(v, _da, sign=True) if isinstance(v, (int, float)) else "–"
            for r in rows:
                _f = lambda v, fmt: (fmt.format(v) if isinstance(v, (int, float)) else "–")
                _z = r.get("z")
                _z_style = ' style="font-weight:700"' if isinstance(_z, (int, float)) and abs(_z) >= 2 else ""
                _ci = ("[" + _fa(r.get("ci_lo")) + ", " + _fa(r.get("ci_hi")) + "]") if r.get("ci_lo") is not None else "–"
                if r.get("delta_vs_rest") is not None:
                    _vs = (_fa(r.get("delta_vs_rest")) + " [" + _fa(r.get("ci_contrast_lo")) + ", " + _fa(r.get("ci_contrast_hi")) + "]")
                else:
                    _vs = "–"
                _pp = (_f(r.get("p_contrast"), "{:.3f}") + " / " + _f(r.get("p_contrast_adj"), "{:.3f}")) if r.get("p_contrast") is not None else "–"
                if r.get("direction"):
                    _dcell = f'<strong>{_dirm[r["direction"]]}</strong>'
                elif r.get("tendency"):
                    _dcell = f'({_dirm[r["tendency"]]})'
                else:
                    _dcell = "·"
                _vcell = _verd.get(r.get("verdict") or "", "–") if r.get("ci_lo") is not None else "–"
                h2 += (f'<tr><td>{escape(str(r.get("segment", "")))}</td><td>{r.get("n", 0):,}</td>'
                       f'<td>{_f(r.get("t_rate"), "{:.3f}")}</td><td>{_fa(r.get("ate"))}</td>'
                       f'<td style="font-family:var(--mono);font-size:11px">{_ci}</td><td{_z_style}>{_f(_z, "{:+.2f}")}</td>'
                       f'<td style="font-family:var(--mono);font-size:11px">{_vs}</td>'
                       f'<td style="font-family:var(--mono);font-size:11px">{_pp}</td>'
                       f'<td style="text-align:center">{_dcell}</td><td>{_vcell}</td>'
                       f'<td>{_fa(r.get("ate_shrunk"))}</td></tr>')
            h2 += '</tbody></table></div>'
            h2 += ('<div style="font-size:11px;color:var(--text-f);margin-top:6px">|z| ≥ 2 fett (Effekt ≠ 0 im Segment). '
                   'Richtung vs. Rest: <strong>▲/▼</strong> = nach Benjamini-Hochberg belegt über-/unterdurchschnittlich · '
                   '(▲)/(▼) = Tendenz (roh p &lt; 0.05, nach Korrektur nicht) · „·" = nichts erkennbar. '
                   'Einordnung = absolute Lage des 95%-CI zur Relevanzschwelle'
                   + (f' ({sb.get("min_effect"):g})' if isinstance(sb.get("min_effect"), (int, float)) and sb.get("min_effect") else " (0 = wirkt überhaupt)")
                   + '. Segmente ohne beide Arme oder mit zu wenig Zeilen erhalten den Gesamt-ATE (kein eigenes z).</div>')
            if sb.get("forest_plot"):
                h2 += (f'<div style="margin:14px 0;text-align:center"><img src="data:image/png;base64,{sb["forest_plot"]}" '
                       f'alt="Segment-Forest-Plot" style="max-width:720px;width:100%;border-radius:8px;border:1px solid var(--border)" loading="lazy"></div>')
            _drift = sb.get("t_rate_drift")
            if isinstance(_drift, (int, float)) and _drift > 0.03:
                h2 += (f'<div style="font-size:12px;color:#b35900;margin-top:6px"><strong>Treatment-Raten-Drift über die Segmente: '
                       f'{_drift*100:.1f}pp.</strong> Kein einheitlich randomisiertes Design über diese Segmente — '
                       f'balance_treatments gleicht nur zwischen Dateien aus. Diff-in-Means je Segment bleibt intern valide; '
                       f'gepoolte Metriken (ATE, Qini) mischen Designs.</div>')
        h2 += ('<details style="margin-top:10px"><summary style="font-size:12px;color:var(--text-f);cursor:pointer">'
               'Wie lese ich Priorisierung &amp; Depriorisierung? (CI, vs. Rest, Benjamini-Hochberg)</summary>'
               '<div style="font-size:12px;color:var(--text-l);line-height:1.7;margin-top:8px">'
               'Die Tabelle beantwortet zwei GETRENNTE Fragen je Segment. <strong>Absolut (Einordnung):</strong> '
               'Liegt das 95%-CI des Segment-Effekts komplett über der Relevanzschwelle → „wirksam belegt"; komplett '
               'darunter → „unter Schwelle" — nur DIESER Zustand rechtfertigt Depriorisieren/Abschalten; sonst '
               '„unentscheidbar" = die Datenlage reicht nicht. Wichtig: <em>Nicht belegt wirksam ist NICHT dasselbe '
               'wie belegt unwirksam</em> — ein breites CI deckt oft beides ab. '
               '<strong>Relativ (Δ vs. Rest, für Priorisierung):</strong> Jedes Segment wird gegen alle übrigen Zeilen '
               'verglichen (Kontrast mit eigenem CI). Weil 11 Segmente implizit 55 Paarvergleiche bedeuten, wäre ohne '
               'Korrektur fast immer irgendetwas „signifikant" — die Richtung ▲/▼ wird deshalb erst nach '
               '<strong>Benjamini-Hochberg-Korrektur</strong> (FDR über alle Segmente) als belegt markiert. '
               'Beide p-Werte stehen daneben: Am Abstand zwischen roh und adjustiert sieht man, WIE knapp ein Segment '
               'an der Belegbarkeit ist. Eine (▲)/(▼)-<strong>Tendenz</strong> (roh auffällig, korrigiert nicht) ist '
               'kein Befund, aber die richtige Kandidatin für eine VORREGISTRIERTE Einzelhypothese in der nächsten '
               'Welle — dort entfällt die Multiplizitätsstrafe. Ein nachträglich aus der Tabelle gepicktes Paar ist '
               'dagegen kein Beleg. <strong>Forest-Plot:</strong> Punkt = ΔATE, Balken = 95%-CI; die durchgezogene '
               'Linie ist die Schwelle, die gestrichelte der Gesamt-ATE — ein Balken, der eine Linie nicht schneidet, '
               'ist die grafische Form von „belegt". Das Shrinkage für den Benchmark-SCORE bleibt davon unberührt: '
               'Diese Spalten sind Diagnose, kein Ranking.'
               '</div></details>')
        h2 += ('<details style="margin-top:10px"><summary style="font-size:12px;color:var(--text-f);cursor:pointer">'
               'Wie entsteht der Segment-Benchmark — und was sagt er aus?</summary>'
               '<div style="font-size:12px;color:var(--text-l);line-height:1.7;margin-top:8px">'
               'Der Benchmark-Score weist jeder Eval-Zeile den geschätzten Treatment-Effekt ihres Segments zu und '
               'läuft dann durch dieselbe Evaluation wie die Modelle. Er beantwortet: <em>Wie viel Qini wäre allein '
               'die Kenntnis dieser Segmente wert?</em> — der ehrliche Deckel, an dem die Modelle zu messen sind. '
               'Drei Ehrlichkeits-Regeln: (1) Segment-ATEs kommen nie aus den Eval-Zeilen (sonst Gewinner-Fluch), '
               '(2) Standardfehler sind bei Gruppen-Folds cluster-robust (zeilenweise SEs überverkaufen Signifikanz), '
               '(3) Empirical-Bayes-Shrinkage (DerSimonian-Laird) zieht unsichere Zell-ATEs Richtung Gesamt-ATE — '
               'kleine Segmente mit großen Zufalls-Effekten können den Benchmark nicht kapern; ohne belegbare '
               'Heterogenität wird der Score konstant und sein Qini ehrlich ≈ 0. '
               'Bewertet wird der Benchmark-Score mit exakt derselben Qini-Mechanik, denselben Eval-Zeilen und demselben Rauschband wie die Modelle (eigene Zeile im Modellvergleich). Innerhalb eines Segments ist die Reihenfolge bewusst zufällig (seed-fester Tie-Break) — die gesamte Ranking-Information steckt allein in der Reihenfolge der Segmente. Lesart: Benchmark im Rauschband → aus den Segmenten ist nichts zu holen; Benchmark deutlich darüber, '
               'Modell darunter → Lern-Problem; Modell ≈ Benchmark → bekannte Moderation eingefangen.'
               '</div></details>')
        h2 += '</div>'

    return h2


def _render_summary_bar(collector, cs, ds, eds, champ, champ_score, sel_met, n_models, is_external, _is_tmes) -> str:
    """Baut die Summary-Bar (oben im Body) inkl. optionalem Champion-Callout."""
    parts = [f'Champion: <strong>{escape(champ)}</strong>']
    if champ_score is not None:
        parts.append(f'{escape(sel_met)}: <strong>{fmt_num(champ_score)}</strong>')
    parts.append(f'{n_models} Modelle verglichen')
    if is_external and eds.get("n_rows"):
        _eval_label = "Eval (TMES)" if _is_tmes else "Eval"
        parts.append(f'{_eval_label}: {eds["n_rows"]:,} Beob.')
    if ds.get("ate_diff_in_means") is not None:
        parts.append(f'ATE: {fmt_num(ds["ate_diff_in_means"])}')
    if collector.total_elapsed > 0:
        parts.append(f'Laufzeit: {_fmt_dur(collector.total_elapsed)}')
    summary_html = '<div class="summary-bar"><div class="summary-items">' + ''.join(f'<div class="si">{p}</div>' for p in parts) + '</div></div>'

    # Champion callout
    if champ != "–" and champ_score is not None:
        higher = cs.get("higher_is_better", True)
        arrow = "▲" if higher else "▼"
        # Find runner-up (excluding SurrogateTree)
        runner_up = None
        runner_score = None
        _exclude_runner = {"SurrogateTree"}
        for mn, mx in collector.model_metrics.items():
            if mn == champ or mn in _exclude_runner:
                continue
            s = mx.get(sel_met)
            if s is not None and (runner_score is None or (higher and s > runner_score) or (not higher and s < runner_score)):
                runner_up = mn
                runner_score = s
        diff_html = ""
        if runner_up and runner_score is not None:
            # Vorzeichen-bewusst: positiv = Champion führt, negativ = Champion liegt
            # zurück (möglich bei manuellem Champion, der nicht das metrisch beste
            # Modell ist — dann ist runner_up das tatsächlich beste Modell).
            advantage = (champ_score - runner_score) if higher else (runner_score - champ_score)
            # Abstand in der Stellenzahl der beiden Scores; ein kleiner Abstand bleibt sichtbar.
            _adv = fmt_diff(advantage, decimals_for([champ_score, runner_score]))
            if advantage >= 0:
                diff_html = f'<div class="champ-diff">{_adv} vs. {escape(runner_up)} (Zweitplatziert)</div>'
            else:
                diff_html = f'<div class="champ-diff">{_adv} vs. {escape(runner_up)} (bestes Modell — manuell gewählter Champion)</div>'
        summary_html += (
            f'<div class="champ-callout">'
            f'<div class="champ-callout-inner">'
            f'<div class="champ-callout-label">Champion</div>'
            f'<div class="champ-callout-name">{escape(champ)}</div>'
            f'<div class="champ-callout-score">{escape(sel_met)} {arrow} {fmt_num(champ_score)}</div>'
            f'{diff_html}'
            f'</div></div>'
        )
    return summary_html


def _render_overview(collector, cs, ds, eds, champ, is_external, _is_tmes) -> str:
    """Baut den Inhalt der Übersichts-Sektion."""
    exp_name = cs.get("experiment_name", "–")
    run_name = collector.run_name or ""
    h = ''
    # Experiment-Name prominent als große Kachel
    h += '<div style="margin:14px 28px;padding:18px 24px;background:linear-gradient(135deg,#8a6d1b,var(--gold));border-radius:var(--r);color:#fff">'
    h += '<div style="font-size:11px;text-transform:uppercase;letter-spacing:1px;opacity:.7;margin-bottom:4px">Experiment</div>'
    h += f'<div style="font-size:24px;font-weight:700;letter-spacing:.3px;word-break:break-word">{escape(exp_name)}</div>'
    if run_name:
        h += f'<div style="font-size:13px;opacity:.65;margin-top:4px">Run: {escape(run_name)}</div>'
    h += '</div>'
    h += '<div class="cg">'
    for lbl, val in [
        ("Studientyp", "RCT" if cs.get("study_type") == "rct" else "Beobachtungsdaten"),
        ("Learner", {"both": "CatBoost & LGBM", "catboost": "CatBoost", "lgbm": "LightGBM"}.get(cs.get("base_learner", ""), cs.get("base_learner", "–"))),
        ("Validierung", (
            'TMES (Mask-Subset)' if _is_tmes
            else ('External' if cs.get("validate_on") == "external"
                  else 'Cross-Validation')
        )),
        ("Treatment", cs.get("treatment_type", "binary")),
        ("Features", f'{ds.get("n_features","–")} ({ds.get("n_numeric","?")}N / {ds.get("n_categorical","?")}K)'),
        ("Selektionsmetrik", cs.get("selection_metric", "–")),
        ("Äußere CV", f'{cs.get("cv_splits", 5)} Folds'),
        ("Innere CV", f'{cs.get("dml_crossfit_folds", 5)} Folds'),
        ("Seed", cs.get("seed", "–")),
        ("Tuning-Seed", cs.get("tuning_seed", "–")),
        ("Parallel", f'Level {cs.get("parallel_level", 2)}'),
    ] + ([("MC-Iterationen", f'{cs.get("mc_iters")}' + (f' (Agg: {cs.get("mc_agg","mean")})' if int(cs.get("mc_iters") or 1) > 1 else ''))] if cs.get("mc_iters") else []):
        v_str = str(val)
        v_cls = "cd-v sm" if len(v_str) > 12 else "cd-v"
        h += f'<div class="cd"><div class="cd-l">{escape(str(lbl))}</div><div class="{v_cls}">{escape(v_str)}</div></div>'
    # Beobachtungen-Kachel: bei external Train+Eval zusammen
    if is_external and eds.get("n_rows"):
        h += (
            '<div class="cd"><div class="cd-l">Beobachtungen</div><div class="cd-v sm">'
            f'<div style="line-height:1.6">{"Gesamt" if _is_tmes else "Train"}: <strong>{ds.get("n_rows",0):,}</strong></div>'
            f'<div style="line-height:1.6">Eval: <strong>{eds.get("n_rows",0):,}</strong></div>'
            '</div></div>'
        )
    else:
        n = ds.get("n_rows", 0)
        h += f'<div class="cd"><div class="cd-l">Beobachtungen</div><div class="cd-v">{n:,}</div></div>' if isinstance(n, int) else ''
    h += '</div>'
    if cs.get("models"):
        h += '<h3>Trainierte Modelle</h3><div class="tags">'
        for m in cs["models"]:
            cls = "tag champ" if m == champ else "tag"
            h += f'<span class="{cls}">{escape(m)}{"&thinsp;★" if m == champ else ""}</span>'
        h += '</div>'
    steps = []
    if cs.get("feature_selection_enabled"):
        steps.append("Feature-Selektion")
    if cs.get("tuning_enabled"):
        sf = " (SF)" if cs.get("tuning_single_fold") else ""
        steps.append(f'Tuning ({cs.get("tuning_trials",0)}T{sf})')
    if cs.get("final_tuning_enabled"):
        fm = cs.get("final_tuning_models")
        _ft_sc = cs.get("final_tuning_scorer", "auto")
        _ft_sc_lbl = "Qini" if _ft_sc == "qini" else "R-Score" if _ft_sc == "rscore" else "auto"
        steps.append(f'FMT ({", ".join(fm) if fm else "alle"}, {_ft_sc_lbl})')
    if cs.get("causal_forest_tune"):
        _cf_sc = cs.get("causal_forest_scorer", "auto")
        _cf_sc_lbl = "Qini" if _cf_sc == "qini" else "R-Score" if _cf_sc == "rscore" else "auto"
        steps.append(f"CFT (Optuna, {_cf_sc_lbl})")
    if cs.get("surrogate_enabled"):
        steps.append("Surrogate")
    if cs.get("bundle_enabled"):
        steps.append("Bundle")
    if steps:
        h += '<h3>Pipeline</h3><div class="tags">' + ''.join(f'<span class="tag step">{escape(s)}</span>' for s in steps) + '</div>'
    if _is_tmes:
        h += '<div style="margin-top:14px;padding:12px 16px;background:#fffbeb;border:1px solid #e8d49c;border-radius:8px;font-size:13px;line-height:1.5;color:#7a5a00"><strong>TMES-Validierung (Train Many, Evaluate Some):</strong> Training und Cross-Prediction laufen auf dem Gesamtdatensatz (Out-of-Fold-Predictions, maximale statistische Power). Uplift-Metriken, DRTester-Plots und Policy-Values werden ausschließlich auf dem per <code>eval_mask</code> markierten Subset ausgewertet. Hinweis: Die Eval-Zeilen sind je Fold out-of-fold, fließen aber in das Training der übrigen Folds ein — für eine strikte Holdout-/Out-of-Time-Validierung <code>validate_on: external</code> mit separatem Eval-Datensatz verwenden.</div>'
    elif is_external:
        h += '<div style="margin-top:14px;padding:12px 16px;background:#fffbeb;border:1px solid #e8d49c;border-radius:8px;font-size:13px;line-height:1.5;color:#7a5a00"><strong>Externe Validierung:</strong> Tuning und Feature-Selektion liefen intern auf den Trainingsdaten (CV). Alle Modelle wurden auf 100% der Trainingsdaten nachtrainiert und auf dem separaten Eval-Datensatz evaluiert. Metriken und Diagnose-Plots basieren ausschließlich auf den Eval-Daten.</div>'
    return h


def _render_data(collector, ds, eds, is_external, _is_tmes=False) -> str:
    """Baut den Inhalt der Datengrundlage-Sektion."""
    h = '<p class="expl">Statistische Grunddaten. Der ATE (Diff. in Means) ist ein erster, unbereinigter Hinweis auf den Gesamteffekt.</p>'
    if is_external:
        h += '<h3>Trainingsdaten</h3>'
    h += '<div class="cg">'
    if ds.get("ate_diff_in_means") is not None:
        h += f'<div class="cd hl"><div class="cd-l">ATE (Diff. in Means)</div><div class="cd-v">{ds["ate_diff_in_means"]:.6f}</div></div>'
    h += f'<div class="cd"><div class="cd-l">Outcome-Rate</div><div class="cd-v">{fmt_num(ds.get("outcome_rate_overall", 0))}</div></div>'
    if ds.get("has_historical_score"):
        h += '<div class="cd"><div class="cd-l">Hist. Score</div><div class="cd-v">vorhanden</div></div>'
    h += '</div>'
    if collector.ate_barplot:
        h += f'<div style="margin:16px 28px;text-align:center"><img src="data:image/png;base64,{collector.ate_barplot}" alt="Outcome Rate by Treatment Group" style="max-width:420px;border-radius:8px;border:1px solid var(--border)" loading="lazy"></div>'
    if ds.get("treatment_distribution"):
        total_n = ds.get("n_rows", 1)
        h += '<h3>Treatment-Verteilung' + (' (Gesamtdatensatz inkl. Eval-Subset)' if _is_tmes else (' (Train)' if is_external else '')) + '</h3><div class="tbl-scroll"><table class="dt"><thead><tr><th>Gruppe</th><th>Anzahl</th><th>Anteil</th><th>Outcome</th></tr></thead><tbody>'
        _dr = decimals_for(list((ds.get("outcome_rates") or {}).values()))
        for grp, n in ds["treatment_distribution"].items():
            rate = ds.get("outcome_rates", {}).get(grp, 0)
            h += f'<tr><td>{escape(grp)}</td><td>{n:,}</td><td>{n/total_n*100:.1f}%</td><td>{fmt_num(rate, _dr)}</td></tr>'
        h += '</tbody></table></div>'
    # Eval-Daten-Statistiken (nur bei external)
    if is_external and eds:
        h += ('<h3>Evaluationsdaten (TMES: eval_mask-Subset)</h3><div class="cg">' if _is_tmes
              else '<h3>Evaluationsdaten (separater Datensatz)</h3><div class="cg">')
        if eds.get("ate_diff_in_means") is not None:
            h += f'<div class="cd hl"><div class="cd-l">ATE (Diff. in Means)</div><div class="cd-v">{eds["ate_diff_in_means"]:.6f}</div></div>'
        h += f'<div class="cd"><div class="cd-l">Beobachtungen</div><div class="cd-v">{eds.get("n_rows",0):,}</div></div>'
        h += f'<div class="cd"><div class="cd-l">Outcome-Rate</div><div class="cd-v">{fmt_num(eds.get("outcome_rate_overall", 0))}</div></div>'
        if eds.get("has_historical_score"):
            h += '<div class="cd"><div class="cd-l">Hist. Score</div><div class="cd-v">vorhanden</div></div>'
        h += '</div>'
        if eds.get("treatment_distribution"):
            eval_n = eds.get("n_rows", 1)
            h += '<h3>Treatment-Verteilung (Eval)</h3><div class="tbl-scroll"><table class="dt"><thead><tr><th>Gruppe</th><th>Anzahl</th><th>Anteil</th><th>Outcome</th></tr></thead><tbody>'
            _der = decimals_for(list((eds.get("outcome_rates") or {}).values()))
            for grp, n in eds["treatment_distribution"].items():
                rate = eds.get("outcome_rates", {}).get(grp, 0)
                h += f'<tr><td>{escape(grp)}</td><td>{n:,}</td><td>{n/eval_n*100:.1f}%</td><td>{fmt_num(rate, _der)}</td></tr>'
            h += '</tbody></table></div>'
        # Train vs. Eval Vergleich
        if ds.get("outcome_rate_overall") and eds.get("outcome_rate_overall"):
            diff_rate = abs(ds["outcome_rate_overall"] - eds["outcome_rate_overall"])
            diff_ate = None
            if ds.get("ate_diff_in_means") is not None and eds.get("ate_diff_in_means") is not None:
                diff_ate = abs(ds["ate_diff_in_means"] - eds["ate_diff_in_means"])
            if diff_rate > 0.05 or (diff_ate is not None and diff_ate > 0.02):
                h += '<div style="margin-top:10px;padding:10px 14px;background:#fff3cd;border:1px solid #ffc107;border-radius:8px;font-size:12.5px;color:#856404;line-height:1.5"><strong>Hinweis:</strong> Die Outcome-Rate oder der ATE unterscheiden sich deutlich zwischen Train und Eval. Dies kann auf einen Covariate Shift oder zeitliche Veränderungen hindeuten. Die Eval-Metriken sind dennoch valide – sie spiegeln die Modellperformance auf den tatsächlichen Zieldaten wider.</div>'
    return h


def _render_dataprep(collector, cs) -> str:
    """Baut den Inhalt der Datenaufbereitungs-Sektion (leer, wenn keine DataPrep-Info)."""
    dpi = collector.dataprep_info
    _gci_early = getattr(collector, "group_cv_info", None) or {}
    # Sektion auch OHNE dataprep_config.yml rendern, wenn Gruppen-CV aktiv war
    # (eigene Pfade: die Analyse hat groups.parquet auto-erkannt — das gehört
    # sichtbar in den Report).
    if not dpi and not _gci_early:
        return ""
    if dpi:
        h = '<p class="expl">Einstellungen der Datenaufbereitung, die vor der Analyse durchgeführt wurde.</p>'
    else:
        h = '<p class="expl">Keine DataPrep-Konfiguration im Datenverzeichnis gefunden — die Angaben unten stammen aus der Analyse selbst.</p>'
    h += '<div class="cg">'
    # Quelldateien
    data_files = dpi.get("data_files", [])
    if isinstance(data_files, str):
        data_files = [data_files]
    eval_files = dpi.get("eval_files", []) or []
    if isinstance(eval_files, str):
        eval_files = [eval_files]
    # Rollen je Datei: eval_file_index markiert Dateien aus data_files als
    # TMES-Eval-Subset — diese Dateien sind Training UND Evaluation (ihre
    # Zeilen trainieren in den übrigen Folds mit). Bei validate_on: external
    # wird eine gesetzte Maske ignoriert (siehe Analyse-Log-Warnung) — dann
    # zählen alle data_files als reines Training und eval_files als
    # Evaluation. Ohne beides: alles Training.
    _efi = dpi.get("eval_file_index", None)
    _eval_idx = set([_efi] if isinstance(_efi, int) else list(_efi)) if _efi is not None else set()
    if str((cs or {}).get("validate_on") or "") == "external":
        _eval_idx = set()
    # external (separater Eval-Datensatz) hat Vorrang: ein evtl. klebender
    # eval_file_index wird ignoriert (Spiegel des Pipeline-Verhaltens).
    if eval_files:
        _eval_idx = set()
    _n_e = sum(1 for i in _eval_idx if 0 <= i < len(data_files))
    if _eval_idx:
        _n_t = len(data_files) - _n_e          # TMES: Training / Evaluation
        _n_te = 0
    else:
        _n_t = len(data_files) if eval_files else 0   # external: reine Trainingsdateien
        _n_te = 0 if eval_files else len(data_files)  # CV: alles Training + Evaluation
    if data_files or eval_files:
        _parts = []
        if _n_t:
            _parts.append(f"{_n_t} Training")
        if _n_te:
            _parts.append(f"{_n_te} Training + Evaluation")
        if _n_e:
            _parts.append(f"{_n_e} Evaluation")
        if eval_files:
            _parts.append(f"{len(eval_files)} Evaluation")
        _summary = f"{len(data_files) + len(eval_files)} Datei(en)" + (f" — {', '.join(_parts)}" if _parts else "")
        h += f'<div class="cd"><div class="cd-l">Quelldateien</div><div class="cd-v sm">{escape(_summary)}</div></div>'
    # Kachel zeigt die WIRKUNG (applied: real existierende Namen, ohne
    # Tippfehler); Fallback auf die Eingabeliste für ältere Lauf-Kopien.
    _uc_excl = (dpi.get("exclude_features_applied")
                if dpi.get("exclude_features_applied") is not None
                else (dpi.get("exclude_features") or []))
    if _uc_excl:
        h += (f'<div class="cd"><div class="cd-l">Use-Case-Ausschlüsse</div>'
              f'<div class="cd-v sm">{len(_uc_excl)}: {escape(", ".join(str(c) for c in _uc_excl))}</div></div>')
    target_val = dpi.get("target", "Y")
    if isinstance(target_val, list):
        target_display = " + ".join(str(t) for t in target_val)
        h += f'<div class="cd"><div class="cd-l">Zielspalten</div><div class="cd-v sm">{escape(target_display)}</div></div>'
    else:
        h += f'<div class="cd"><div class="cd-l">Zielspalte</div><div class="cd-v sm">{escape(str(target_val))}</div></div>'
    h += f'<div class="cd"><div class="cd-l">Treatment-Spalte</div><div class="cd-v sm">{escape(str(dpi.get("treatment", "T")))}</div></div>'
    if dpi.get("score_name"):
        h += f'<div class="cd"><div class="cd-l">Score-Spalte</div><div class="cd-v sm">{escape(str(dpi["score_name"]))}</div></div>'
    if dpi.get("feature_path"):
        h += f'<div class="cd"><div class="cd-l">Feature-Dictionary</div><div class="cd-v sm">{escape(str(dpi["feature_path"]).rsplit("/", 1)[-1])}</div></div>'
    if dpi.get("kgs8_enrich") and dpi.get("kgs8_file"):
        h += f'<div class="cd"><div class="cd-l">KGS8-Referenz</div><div class="cd-v sm">{escape(str(dpi["kgs8_file"]).rsplit("/", 1)[-1])}</div></div>'
    if dpi.get("plz_enrich") and dpi.get("plz_file"):
        h += f'<div class="cd"><div class="cd-l">PLZ-Referenz</div><div class="cd-v sm">{escape(str(dpi["plz_file"]).rsplit("/", 1)[-1])}</div></div>'
    if dpi.get("output_path"):
        h += f'<div class="cd"><div class="cd-l">Ausgabepfad</div><div class="cd-v sm">{escape(str(dpi["output_path"]))}</div></div>'
    cat_cols = dpi.get("categorical_columns") or []
    if cat_cols:
        h += f'<div class="cd"><div class="cd-l">Kategorische Spalten</div><div class="cd-v sm">{len(cat_cols)} Spalten</div></div>'
    h += '</div>'
    # Vollständige Quelldatei-Liste (ALLE Dateien, keine Kürzung) mit Rolle
    if data_files or eval_files:
        _b = {
            "t": '<span style="font-size:10.5px;padding:1px 8px;border-radius:10px;background:#eef2f7;color:#3b556e;white-space:nowrap">Training</span>',
            "te": '<span style="font-size:10.5px;padding:1px 8px;border-radius:10px;background:#efe7fb;color:#5b3a8e;white-space:nowrap">Training + Evaluation</span>',
            "e": '<span style="font-size:10.5px;padding:1px 8px;border-radius:10px;background:#fff3cd;color:#856404;white-space:nowrap">Evaluation</span>',
        }
        h += '<h3>Quelldateien nach Rolle</h3>'
        h += '<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:4px 18px;font-size:12.5px">'
        _has_tmes_idx = bool(_eval_idx)
        for i, f in enumerate(data_files):
            # Rollen-Semantik: TMES -> Eval-Index-Dateien sind "Evaluation"
            # (Metriken nur dort; konsistent zur Sektion "Qini je Quelldatei"),
            # uebrige "Training". OHNE Eval-Index (Cross-Validation) ist JEDE
            # Datei Training UND Evaluation (leakage-freie OOF-Predictions) --
            # ein reines "Training"-Badge waere falsch.
            if _has_tmes_idx:
                badge = _b["e"] if i in _eval_idx else _b["t"]
            elif eval_files:
                badge = _b["t"]   # external: data_files sind reine Trainingsdateien
            else:
                badge = _b["te"]  # Cross-Validation: Training UND Evaluation (OOF)
            h += ('<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;padding:2px 0">'
                  f'<span style="overflow-wrap:anywhere">{escape(str(f).rsplit("/", 1)[-1])}</span>{badge}</div>')
        for f in eval_files:
            h += ('<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;padding:2px 0">'
                  f'<span style="overflow-wrap:anywhere">{escape(str(f).rsplit("/", 1)[-1])}</span>{_b["e"]}</div>')
        h += '</div>'
        _leg = []
        if _has_tmes_idx:
            _leg.append("<strong>Evaluation</strong>: Alle Report-Metriken werden NUR auf diesen Dateien gerechnet; ihre Zeilen flie\u00dfen zus\u00e4tzlich leakage-frei (Out-of-Fold) ins Training ein.")
            _leg.append("<strong>Training</strong>: Zeilen dienen nur dem Lernen \u2014 keine Report-Metriken auf diesen Dateien (die Sektion \u201eQini je Quelldatei\u201c zeigt sie separat mit OOF-Qini).")
        elif eval_files:
            _leg.append("<strong>Training</strong>: Trainingsdaten. <strong>Evaluation</strong>: separater Eval-Datensatz \u2014 alle Report-Metriken werden dort gerechnet.")
        else:
            _leg.append("<strong>Training + Evaluation</strong>: Cross-Validation \u2014 jede Datei dient dem Training UND wird \u00fcber leakage-freie Out-of-Fold-Predictions evaluiert.")
        h += "<p class='muted' style='font-size:11.5px;margin-top:8px'>" + " ".join(_leg) + "</p>"
    # ── Gruppen-CV-Kachel (aus der Analyse selbst — greift auch ohne DataPrep-Config) ──
    gci = getattr(collector, "group_cv_info", None) or {}
    if gci:
        _src_lbl = escape(str(gci.get("source", "groups.parquet")))
        _src_note = " (auto-erkannt neben X)" if gci.get("auto") else " (explizit konfiguriert)"
        _gmode = str(gci.get("mode", "cross"))
        if _gmode == "external":
            # External: kein Cross-Prediction-OOF (Single-Fit) und kein DRTester-
            # Gruppen-CV (die Eval-Daten tragen keine Train-Gruppen) — nicht behaupten.
            _scope_txt = ('Gilt für: Tuning (BLT/FMT/CFT) und EconML-internes Cross-Fitting beim '
                          'Single-Fit auf den Trainingsdaten. Die Evaluation läuft auf separaten '
                          'Eval-Daten ohne Gruppen-Folds — DataPrep warnt, wenn Trainings-Gruppen '
                          'auch dort vorkommen (dieser Kanal ist per Fold nicht schließbar).')
        else:
            _scope_txt = ('Gilt durchgängig: Cross-Prediction (OOF-Metriken), Tuning (BLT/FMT/CFT), '
                          'EconML-internes Cross-Fitting und DRTester-Nuisances.')
            if _gmode == "tmes":
                _scope_txt += (' TMES: Eval-Zeilen und ihre Gruppen-Zwillinge aus den Train-Dateien '
                               'liegen im selben Fold — die OOF-Bewertung bleibt gruppenrein.')
        h += (
            '<div style="margin:12px 0;padding:11px 14px;background:#eef6ef;border:1px solid #b9d8bc;'
            'border-radius:8px;font-size:12.5px;color:#1e4620;line-height:1.55">'
            '<strong>Gruppen-CV aktiv</strong> — alle Zeilen einer Gruppe liegen im selben Fold '
            '(Zwillings-Leakage-Prävention bei Mehrfach-Samples je Einheit): '
            f'{gci.get("n_rows", 0):,} Zeilen in {gci.get("n_groups", 0):,} Gruppen '
            f'(Ø {gci.get("mean_size", 0):.2f} Zeilen/Gruppe, max. {gci.get("max_size", 0)}). '
            f'Quelle: <code>{_src_lbl}</code>{_src_note}. '
            + _scope_txt +
            '</div>'
        )

    # Verarbeitungsschritte
    processing_steps = []
    fill_na = dpi.get("fill_na_method")
    if fill_na and fill_na != "none" and fill_na != "(keine)":
        processing_steps.append(f'NaN-Behandlung: {fill_na}')
    if dpi.get("binary_target"):
        processing_steps.append("Binäres Target")
    if isinstance(target_val, list) and len(target_val) > 1:
        processing_steps.append(f'Multi-Target: {len(target_val)} Spalten aufsummiert')
    if dpi.get("deduplicate"):
        col = dpi.get("deduplicate_id_column")
        processing_steps.append('Deduplizierung' + (f' ({escape(str(col))})' if col else ''))
    if dpi.get("group_column"):
        processing_steps.append(f'Gruppen-Folds statt Deduplizierung ({escape(str(dpi.get("group_column")))})')
    if dpi.get("balance_treatments"):
        processing_steps.append("Treatment-Balance (Downsampling)")
    _gi = dpi.get("geo_info") or {}
    if _gi:
        _gparts = [f'{_gi.get("features_added", "?")} Spalten']
        _sc = _gi.get("source_counts") or {}
        if _sc:
            _gparts.append("Quelle je Sample: " + ", ".join(f"{k}={v}" for k, v in sorted(_sc.items())))
        if _gi.get("match_rate") is not None:
            _gparts.append(f'Trefferquote {100.0 * float(_gi["match_rate"]):.1f} %')
        processing_steps.append(f'Geo-Anreicherung — genauere Ebene je Sample ({", ".join(_gparts)})')
    if dpi.get("plz_enrich") and dpi.get("plz_info"):
        _pi = dpi.get("plz_info") or {}
        _pparts = []
        if _pi.get("features_added") is not None:
            _pparts.append(f'{_pi["features_added"]} Spalten angespielt')
        if _pi.get("match_rate") is not None:
            _pparts.append(f'Trefferquote {100.0 * float(_pi["match_rate"]):.1f} %')
        processing_steps.append("PLZ-Anreicherung" + (f' ({", ".join(_pparts)})' if _pparts else ""))
    if dpi.get("kgs8_enrich"):
        _ki = dpi.get("kgs8_info") or {}
        _kparts = []
        if _ki.get("features_added") is not None:
            _kparts.append(f'{_ki["features_added"]} Spalten angespielt')
        if _ki.get("match_rate") is not None:
            _kparts.append(f'Trefferquote {100.0 * float(_ki["match_rate"]):.1f} %')
        processing_steps.append("KGS8-Anreicherung" + (f' ({", ".join(_kparts)})' if _kparts else ""))
    if dpi.get("datetime_features"):
        _di = dpi.get("datetime_info") or {}
        _dparts = []
        if _di.get("production_features") is not None:
            _dparts.append(f'{len(_di.get("production_features") or [])} Produktions-Features')
        if _di.get("analysis_features"):
            _dparts.append(f'{len(_di["analysis_features"])} Analyse-Spalten')
        processing_steps.append("Datetime-Extraktion" + (f' ({", ".join(_dparts)})' if _dparts else ""))
    if dpi.get("score_as_feature"):
        processing_steps.append("Score als Feature")
    if dpi.get("treatment_replacement"):
        tr = dpi["treatment_replacement"]
        mapping = ", ".join(f'{escape(str(k))}→{escape(str(v))}' for k, v in tr.items()) if isinstance(tr, dict) else escape(str(tr))
        processing_steps.append(f'Treatment-Mapping: {mapping}')
    multi = dpi.get("multiple_files_option", "merge")
    if multi and multi != "merge" and len(data_files) > 1:
        processing_steps.append(f'Mehrere Dateien: {multi}')
    eval_files = dpi.get("eval_files") or []
    if isinstance(eval_files, list):
        eval_files = [f for f in eval_files if f]
    if eval_files:
        processing_steps.append(f'{len(eval_files)} Eval-Datei(en)')
    delim = dpi.get("delimiter", ",")
    if delim and delim != ",":
        label = {";" : "Semikolon", "|": "Pipe", "\t": "Tab"}.get(delim, repr(delim))
        processing_steps.append(f'Trennzeichen: {label}')
    if dpi.get("log_to_mlflow"):
        processing_steps.append("MLflow-Logging")
    if processing_steps:
        h += '<h3>Verarbeitungsschritte</h3><div class="tags">'
        for step in processing_steps:
            h += f'<span class="tag step">{escape(step)}</span>'
        h += '</div>'
    elif not dpi.get("data_files"):
        pass  # No data prep info at all
    else:
        h += '<h3>Verarbeitungsschritte</h3><div style="margin:8px 28px;font-size:13px;color:var(--text-l)">Standard-Verarbeitung (keine besonderen Schritte konfiguriert)</div>'

    # NaN-Handling aus der Analyse-Config (falls DataPrep keins hatte)
    analysis_fill = cs.get("fill_na_method")
    if analysis_fill and analysis_fill != "none" and not fill_na:
        h += f'<div style="margin:8px 28px;padding:10px 14px;background:#fffbeb;border:1px solid #e8d49c;border-radius:8px;font-size:12.5px;color:#7a5a00;line-height:1.5"><strong>Analyse-Pipeline:</strong> NaN-Behandlung via {escape(str(analysis_fill))}</div>'
    return h


def _render_feature_selection(collector, cs) -> str:
    """Baut den Inhalt der Feature-Selektions-Sektion."""
    fs = collector.feature_selection_info
    h = '<p class="expl">Vierstufiger Prozess: ① Importances auf allen Features berechnen → ② Korrelationsfilter (importance-gesteuert, Greedy über absteigende Wichtigkeit: jedes entfernte Feature korreliert über der Schwelle mit einem BEHALTENEN Feature — keine Ketten-Kaskaden) → ③ Importance-Umverteilung (die Importance des entfernten Features wird auf den Partner addiert) → ④ auf das exakte Feature-Budget bringen: Top-N pro Methode (garantierte Repräsentation) per Union, dann bei Überschreitung per Konsens-Rang kappen bzw. bei Unterschreitung mit den global bestbewerteten Features auffüllen.</p><div class="cg">'
    methods_html = "".join(f'<span class="cd-pill">{escape(m)}</span>' for m in cs.get("feature_selection_methods", []))
    h += f'<div class="cd"><div class="cd-l">Methoden</div><div class="cd-v pills">{methods_html}</div></div>'
    h += f'<div class="cd"><div class="cd-l">Ziel-Feature-Anzahl</div><div class="cd-v">{cs.get("feature_selection_max_features","77")} (exakt, sofern Pool groß genug)</div></div>'
    _ak_rep = cs.get("feature_selection_always_keep") or []
    if _ak_rep:
        _ak_pills = "".join(f'<span class="cd-pill">{escape(str(f))}</span>' for f in _ak_rep)
        h += f'<div class="cd"><div class="cd-l">Immer behalten (always_keep)</div><div class="cd-v pills">{_ak_pills}</div></div>'
    corr_thresh = cs.get("feature_selection_corr_threshold")
    if corr_thresh and float(corr_thresh) > 0:
        h += f'<div class="cd"><div class="cd-l">Korrelations-Schwelle</div><div class="cd-v">|r| &gt; {corr_thresh}</div></div>'
    if fs.get("n_before") and fs.get("n_after"):
        red = (1 - fs["n_after"] / fs["n_before"]) * 100 if fs["n_before"] > 0 else 0
        h += f'<div class="cd hl"><div class="cd-l">Features gesamt</div><div class="cd-v sm">{fs["n_before"]} → {fs["n_after"]} (−{red:.0f}%)</div></div>'
    n_corr = fs.get("n_removed_correlation", 0)
    n_imp = fs.get("n_removed_importance", 0)
    n_after_corr = fs.get("n_after_correlation")
    if n_corr > 0:
        h += f'<div class="cd"><div class="cd-l">① Korrelation</div><div class="cd-v">{n_corr} entfernt'
        h += '<div style="font-size:10px;color:var(--gold-text);margin-top:2px;font-weight:600">importance-gesteuert</div>'
        if n_after_corr is not None:
            h += f'<div style="font-size:11px;color:var(--text-l);margin-top:2px">{fs.get("n_before","?")} → {n_after_corr}</div>'
        h += '</div></div>'
    if n_corr > 0 and n_imp > 0:
        h += '<div class="cd"><div class="cd-l">Umverteilung</div><div class="cd-v sm">Importance der entfernten Features auf Partner addiert</div></div>'
    if n_imp > 0:
        h += f'<div class="cd"><div class="cd-l">② Importance</div><div class="cd-v">{n_imp} entfernt'
        h += '<div style="font-size:10px;color:var(--gold-text);margin-top:2px;font-weight:600">korrigierte Scores</div>'
        if n_after_corr is not None:
            h += f'<div style="font-size:11px;color:var(--text-l);margin-top:2px">{n_after_corr} → {fs.get("n_after","?")}</div>'
        h += '</div></div>'
    h += '</div>'

    # Vollständige Namenslisten (ALLE Features, keine Kürzung) — einklappbar,
    # damit die Sektion bei großen Feature-Räumen kompakt bleibt.
    def _feature_details(title, names):
        if not names:
            return ""
        body = ", ".join(escape(str(n)) for n in names)
        return ('<details style="margin-top:8px">'
                f'<summary style="cursor:pointer;font-size:12.5px;font-weight:600;color:var(--text-l)">{escape(title)} ({len(names)}) — vollständige Liste</summary>'
                f'<div style="font-size:12px;line-height:1.8;margin:6px 0 2px;overflow-wrap:anywhere">{body}</div></details>')

    h += _feature_details("Selektierte Features", fs.get("selected_features") or [])
    h += _feature_details("Entfernt durch Korrelationsfilter", fs.get("removed_correlation") or [])
    h += _feature_details("Entfernt durch Importance-Ranking", fs.get("removed_importance") or [])
    return h


# Rolle-Label → objective_family (invertiert die Map aus analysis_pipeline._render-Plan).
_BLT_ROLE_FAMILY = {
    "Outcome (Classifier)": "outcome",
    "Outcome (Regressor)": "outcome_regression",
    "Propensity (T)": "propensity",
    "Grouped Outcome (Regressor)": "grouped_outcome_regression",
    "Pseudo-Effekt": "pseudo_effect",
}


def _blt_fits_per_task(family: str, n_trials: int, cv: int, full_cv: int, K: int,
                       is_rct: bool, is_both: bool) -> tuple:
    """Fits eines einzelnen BLT-Tasks — exakt gespiegelt von base_learner.py.

    Pro Trial: cv Fits (Nuisance/SLearner) bzw. cv×K (TLearner grouped / XLearner
    pseudo_effect, K Modelle je Fold). Einmalig (trial-unabhängig, volle cv_splits):
    XLearner-Pseudo-Outcome-Nuisance ``full_cv×2 + 2`` Fallback-Fits. RCT-Propensity-
    Tasks laufen mit max. 20 Trials (Diagnose-Check); ``both`` verdoppelt die Trials.
    Gibt (trials, fits_per_trial, once, total) zurück.
    """
    trials = n_trials
    if is_rct and family == "propensity":
        trials = min(trials, 20)
    if is_both:
        trials *= 2
    fits_per_trial = cv * K if family in ("grouped_outcome_regression", "pseudo_effect") else cv
    # XLearner-Pseudo-Outcome-Nuisance (μ0, μ1): einmalig vor den Trials, cv_splits Folds
    # × 2 Modelle (Control + Treated). Der seltene Degenerations-Fallback ersetzt
    # übersprungene Folds und wird hier nicht aufaddiert (sonst Über-Zählung).
    once = (full_cv * 2) if family == "pseudo_effect" else 0
    return trials, fits_per_trial, once, trials * fits_per_trial + once


def _render_tuning(collector, cs) -> str:
    """Baut den Inhalt der Base-Learner-Tuning-Sektion."""
    n_studies = len(collector.tuning_scores)
    n_trials = cs.get("tuning_trials", 30)
    sf = cs.get("tuning_single_fold", False)
    full_cv = cs.get("tuning_cv_splits", 5)   # immer volle CV (Pseudo-Nuisance, trial-unabhängig)
    cv = 1 if sf else full_cv                 # Trial-CV (single_fold → 1)
    _is_rct = cs.get("study_type", "rct") == "rct"
    _is_both = (cs.get("base_learner", "") or "").lower() == "both"
    _K = 2  # Binary Treatment (TLearner/XLearner fitten K Gruppen-Modelle je Fold)

    # BLT-Fits task-abhängig aus dem echten Tuning-Plan summieren (statt flachem
    # studies×trials×cv): TLearner/XLearner fitten cv×K pro Trial, XLearner zusätzlich
    # eine einmalige Pseudo-Outcome-Nuisance, RCT-Propensity ist auf 20 Trials gedeckelt.
    _blt_rows = []  # (task_key, family, trials, fpt, once, task_total)
    if collector.tuning_plan:
        for t in collector.tuning_plan:
            fam = _BLT_ROLE_FAMILY.get(t.get("role", ""), t.get("role", ""))
            tr, fpt, once, tot = _blt_fits_per_task(fam, n_trials, cv, full_cv, _K, _is_rct, _is_both)
            _blt_rows.append((t.get("task_key", ""), fam, tr, fpt, once, tot))
        total_fits = sum(r[5] for r in _blt_rows)
    else:
        # Kein Plan verfügbar → grobe Schätzung (Nuisance-only-Annahme).
        total_fits = n_studies * n_trials * cv

    h = '<p class="expl">Optuna optimiert die Base-Learner aller Tuning-Tasks – sowohl die Nuisance-Modelle (Outcome, Propensity) der DML/DR-Verfahren als auch die Base-Models der Meta-Learner (SLearner, TLearner, XLearner), die direkt den CATE bilden. Die Best-Scores messen die Vorhersagegüte des jeweiligen Base-Models auf dem internen Validierungsset (Outcome- bzw. Treatment-Vorhersage, bei XLearner das Pseudo-Outcome) – nicht den kausalen Effekt selbst.</p>'
    h += '<div style="margin:8px 28px 14px;padding:10px 14px;background:#f0f4ff;border:1px solid #c7d2fe;border-radius:8px;font-size:12.5px;line-height:1.55;color:#3730a3"><strong>Hinweis:</strong> Bessere Nuisance-Scores (log_loss, neg_mse) bedeuten nicht automatisch bessere CATE-Schätzungen. Ein zu stark getuntes Nuisance-Modell kann kausales Signal absorbieren und den Treatment-Effekt nach Null verzerren (Regularization Bias). Die eigentliche kausale Modellqualität wird durch die Uplift-Metriken (Qini, AUUC) und ggf. den FMT-Score (neg. MSE) gemessen.</div>'

    # Summary cards (like App TuningPlanPreview)
    h += '<div class="cg">'
    h += f'<div class="cd"><div class="cd-l">Optuna-Studies</div><div class="cd-v">{n_studies}</div></div>'
    h += f'<div class="cd"><div class="cd-l">Trials / Study</div><div class="cd-v">{n_trials}</div></div>'
    h += f'<div class="cd"><div class="cd-l">CV-Folds / Trial</div><div class="cd-v sm">{cv}{"&ensp;(SF)" if sf else ""}</div></div>'
    h += f'<div class="cd hl"><div class="cd-l">BLT-Fits (alle Tasks)</div><div class="cd-v sm">{total_fits:,}</div></div>'
    h += '</div>'

    # Calculation formula (task-abhängig: nicht studies×trials×cv)
    sf_note = " (Single-Fold aktiv)" if sf else ""
    _rct_note = ", RCT-Propensity max. 20 Trials" if _is_rct else ""
    _both_note = ", both-Modus ×2 Trials" if _is_both else ""
    h += (f'<p style="font-size:13px;color:var(--text-l);margin:4px 28px 14px;font-family:var(--mono)">'
          f'Summe über {n_studies} Tuning-Tasks (Aufschlüsselung unten): '
          f'Nuisance/SLearner {cv} Fits/Trial, TLearner/XLearner {cv}×{_K} Fits/Trial '
          f'+ einmalige XLearner-Pseudo-Nuisance ({full_cv}×2+2){_rct_note}{_both_note} = '
          f'<strong style="color:var(--ruby)">{total_fits:,} Fits</strong>{sf_note}</p>')

    # ── Fit-Budget gesamt (Schätzung) ──
    # Die obige BLT-Zahl zählt nur Base-Learner-EINZELfits des Base-Learner-Tunings
    # (Nuisance + Meta-Learner-Base-Models). Sie ist NICHT die Pipeline-Gesamtheit.
    # Hier die ehrliche Übersicht in ZWEI Einheiten (nicht summierbar): Einzel-Fits
    # (BLT) vs. Top-Level-Modell-Fits (Training/Bundle, jeder DML-Fit ~fits_per_dml Sub-Fits).
    _fb_models = cs.get("models", []) or []
    _fb_n = len(_fb_models)
    _fb_K = int(cs.get("cv_splits", 5) or 5)
    _fb_external = (cs.get("validate_on") == "external")
    _fb_mc = int(cs.get("mc_iters", 1) or 1)
    _fb_xfit = int(cs.get("dml_crossfit_folds", 5) or 5)
    _fb_per_dml = _fb_mc * _fb_xfit * 2 + 1  # Nuisance(y,t) + model_final je DML-Fit
    # Training (Cross-Prediction): cross = K Fold-Fits + 1 Full-Fit (Train_-Spalte);
    # external = 1 Full-Fit pro Modell (keine Folds, Train_ = NaN).
    _fb_train = _fb_n * (1 if _fb_external else (_fb_K + 1))
    # Bundle-Refit (nur cross): bei aktivem Bundle-Export werden alle Modelle am Ende
    # auf vollen Daten refittet; ohne Bundle nur der Champion (1 Modell) — analog zur
    # Pipeline (_run_bundle_export) und der UI-Schätzung.
    _fb_bundle_enabled = bool(cs.get("bundle_enabled", False))
    _fb_bundle = 0 if _fb_external else (_fb_n if _fb_bundle_enabled else 1)
    _fb_refit_lbl = (f"{_fb_bundle} Bundle-Refit" if _fb_bundle_enabled else "1 Champion-Refit")
    _fb_toplevel = _fb_train + _fb_bundle
    h += (
        '<div style="margin:4px 28px 14px;padding:10px 14px;background:#fbf7f0;'
        'border:1px solid #e7d9c2;border-radius:8px;font-size:12.5px;line-height:1.6;color:#5b4a2f">'
        '<strong>Fit-Budget gesamt (Schätzung):</strong> Die BLT-Zahl oben sind '
        f'<strong>{total_fits:,}</strong> Base-Learner-Einzelfits (Nuisance + Meta-Learner-Base-Models). '
        f'Davon getrennt (andere Einheit): '
        f'<strong>{_fb_toplevel:,}</strong> Top-Level-Modell-Fits fürs eigentliche Training '
        f'({_fb_n} Modelle × {"1 Full-Fit" if _fb_external else f"({_fb_K} Folds + 1 Full-Fit)"}'
        f'{"" if _fb_external else f" + {_fb_refit_lbl}"}) — '
        f'jeder DML-Fit löst intern ~{_fb_per_dml} Sub-Fits aus (mc {_fb_mc} × xfit {_fb_xfit} × 2 + 1). '
        'FMT/CFT-Fits siehe unten. Einzel- und Top-Level-Fits sind nicht summierbar.'
        '</div>'
    )

    # Config info
    h += '<div class="cg">'
    h += '<div class="cd"><div class="cd-l">Metrik (Clf)</div><div class="cd-v">log_loss (fest) + Skill Score</div></div>'
    h += '<div class="cd"><div class="cd-l">Metrik (Reg)</div><div class="cd-v">neg_mse (fest) + R²</div></div>'
    h += f'<div class="cd"><div class="cd-l">Learner</div><div class="cd-v">{escape({"both": "CatBoost & LGBM", "catboost": "CatBoost", "lgbm": "LightGBM"}.get(cs.get("base_learner", ""), str(cs.get("base_learner","lgbm"))))}</div></div>'
    if sf:
        h += '<div class="cd"><div class="cd-l">Single-Fold</div><div class="cd-v sm">aktiv (1 Fold/Trial)</div></div>'
    _op = cs.get("tuning_overfit_penalty", 0.0)
    if _op and _op > 0:
        _ot = cs.get("tuning_overfit_tolerance", 0.20)
        _omg = cs.get("tuning_overfit_max_penalized_gap", 1.0)
        _cap_txt = f", Cap {_omg}" if _omg and _omg > 0 else ", kein Cap"
        h += f'<div class="cd"><div class="cd-l">Overfit-Penalty (Meta-Learner)</div><div class="cd-v">{_op} (Tol. {_ot}{_cap_txt})</div></div>'
    h += '</div>'

    # Task-sharing plan (if provided)
    if collector.tuning_plan:
        h += '<h3>Tuning-Tasks (Task-Sharing)</h3>'
        h += '<p class="expl">Tasks mit gleicher Signatur werden geteilt – identische Tuning-Aufgaben (Nuisance wie Meta-Learner-Base-Models) werden nur einmal optimiert.'
        total_roles = sum(len(t.get("models", [])) for t in collector.tuning_plan)
        if total_roles > n_studies:
            h += f' <strong>{total_roles - n_studies} Tuning-Läufe eingespart.</strong>'
        h += '</p>'
        h += '<div class="tbl-scroll"><table class="dt"><thead><tr><th>Task</th><th>Rolle</th><th>Geteilt von</th><th>Berechnung</th><th>Fits</th><th>Signatur</th></tr></thead><tbody>'
        _fits_by_task = {r[0]: r for r in _blt_rows}
        for t in collector.tuning_plan:
            models_str = ", ".join(t.get("models", []))
            _r = _fits_by_task.get(t.get("task_key", ""))
            if _r:
                _, _fam, _tr, _fpt, _once, _tot = _r
                _calc = f'{_tr}T × {_fpt}F' + (f' + {_once} (einmalig)' if _once else '')
                _fits_cell = f'{_tot:,}'
            else:
                _calc, _fits_cell = '—', '—'
            h += f'<tr><td><code>{escape(t.get("task_key",""))}</code></td>'
            h += f'<td>{escape(t.get("role",""))}</td>'
            h += f'<td>{escape(models_str)}</td>'
            h += f'<td style="font-family:var(--mono);font-size:11px;color:var(--text-l)">{escape(_calc)}</td>'
            h += f'<td>{_fits_cell}</td>'
            h += f'<td><code style="font-size:11px">{escape(t.get("signature",""))}</code></td></tr>'
        h += '</tbody></table></div>'

    # Best scores table
    # Bei base_learner.type="both" zeigt Optuna den gewählten Learner pro Task
    _is_both = (cs.get("base_learner", "") or "").lower() == "both"
    if _is_both:
        h += '<h3>Best Scores pro Task</h3><div class="tbl-scroll"><table class="dt"><thead><tr><th>Task</th><th>Learner</th><th>Best Score</th><th>Skill / R²</th></tr></thead><tbody>'
        _plan_task_order = [t.get("task_key", "") for t in collector.tuning_plan] if collector.tuning_plan else []
        _ordered_tasks_b = [(t, collector.tuning_scores[t]) for t in _plan_task_order if t in collector.tuning_scores]
        _ordered_tasks_b += [(t, s) for t, s in sorted(collector.tuning_scores.items()) if t not in _plan_task_order]
        for task, score in _ordered_tasks_b:
            # _learner_type aus best_params extrahieren
            _lt = (collector.best_params.get(task) or {}).get("_learner_type", "—")
            _lt_disp = {"lgbm": "LightGBM", "catboost": "CatBoost"}.get(_lt, _lt)
            _sk = collector.tuning_skill_scores.get(task)
            _sk_html = f'{_sk:.4f}' if _sk is not None else '—'
            h += f'<tr><td><code>{escape(task)}</code></td><td><strong>{escape(_lt_disp)}</strong></td><td>{score:.6f}</td><td>{_sk_html}</td></tr>'
        h += '</tbody></table></div>'
    else:
        h += '<h3>Best Scores pro Task</h3><div class="tbl-scroll"><table class="dt"><thead><tr><th>Task</th><th>Best Score</th><th>Skill / R²</th></tr></thead><tbody>'
        _plan_task_order = [t.get("task_key", "") for t in collector.tuning_plan] if collector.tuning_plan else []
        _ordered_tasks = [(t, collector.tuning_scores[t]) for t in _plan_task_order if t in collector.tuning_scores]
        _ordered_tasks += [(t, s) for t, s in sorted(collector.tuning_scores.items()) if t not in _plan_task_order]
        for task, score in _ordered_tasks:
            _sk = collector.tuning_skill_scores.get(task)
            _sk_html = f'{_sk:.4f}' if _sk is not None else '—'
            h += f'<tr><td><code>{escape(task)}</code></td><td>{score:.6f}</td><td>{_sk_html}</td></tr>'
        h += '</tbody></table></div>'

    # Best hyperparameters (if provided)
    if collector.best_params:
        h += '<details class="detail-box"><summary>Gefundene Hyperparameter</summary><div class="detail-content">'
        _plan_task_order_p = [t.get("task_key", "") for t in collector.tuning_plan] if collector.tuning_plan else []
        _ordered_bp = [(t, collector.best_params[t]) for t in _plan_task_order_p if t in collector.best_params]
        _ordered_bp += [(t, p) for t, p in sorted(collector.best_params.items()) if t not in _plan_task_order_p]
        for task_key, params in _ordered_bp:
            _lt = params.get("_learner_type") if isinstance(params, dict) else None
            _lt_badge = ""
            if _lt:
                _lt_disp = {"lgbm": "LightGBM", "catboost": "CatBoost"}.get(_lt, _lt)
                _lt_badge = f' <span style="font-size:11px;background:#fef2f2;color:#6B0D15;padding:2px 8px;border-radius:10px;border:1px solid #e8b4b8;font-weight:600;margin-left:8px">{escape(_lt_disp)}</span>'
            h += f'<h4 style="margin-top:10px"><code>{escape(task_key)}</code>{_lt_badge}</h4>'
            h += '<div class="tbl-scroll" style="margin:4px 0 10px"><table class="dt"><thead><tr><th>Parameter</th><th>Wert</th></tr></thead><tbody>'
            for pk, pv in sorted(params.items()):
                if pk == "_learner_type":
                    continue
                h += f'<tr><td><code>{escape(pk)}</code></td><td>{escape(str(pv))}</td></tr>'
            h += '</tbody></table></div>'
        h += '</div></details>'
    return h


def _render_fmt(collector, cs) -> str:
    """Baut den Inhalt der Final-Model-Tuning-Sektion."""
    fmt = collector.fmt_info
    fmt_trials = cs.get("final_tuning_trials", 20)
    fmt_models = cs.get("final_tuning_models")
    fmt_sf = cs.get("final_tuning_single_fold", False)
    fmt_internal_cv = cs.get("final_tuning_cv_splits", 5)
    fmt_outer_cv = cs.get("cv_splits", 5)
    _fmt_op = cs.get("final_tuning_overfit_penalty", 0.0)

    _fmt_scorer = fmt.get("scorer", "rscore") if fmt else "rscore"
    if _fmt_scorer == "qini":
        _fmt_scorer_desc = "QiniScorer (aggregierter OOF-Qini, kein Pruning)"
    else:
        _fmt_scorer_desc = "EconML RScorer (unabhängige Nuisance, 2-Fold T×Y)"
    h = f'<p class="expl">Optimiert das CATE-Effektmodell (model_final) via Optuna mit cache_values: Nuisance-Modelle werden einmalig pro Fold gecacht, jeder Trial fittet nur model_final. Bewertung per {_fmt_scorer_desc}.</p>'

    # Summary cards
    h += '<div class="cg">'
    h += f'<div class="cd"><div class="cd-l">Trials / Modell</div><div class="cd-v">{fmt_trials}</div></div>'
    if fmt_models:
        fm_pills = "".join(f'<span class="cd-pill">{escape(m)}</span>' for m in fmt_models)
        h += f'<div class="cd"><div class="cd-l">Modelle</div><div class="cd-v pills">{fm_pills}</div></div>'
    else:
        h += '<div class="cd"><div class="cd-l">Modelle</div><div class="cd-v sm">alle FMT-fähigen</div></div>'
    h += '<div class="cd"><div class="cd-l">Methode</div><div class="cd-v sm">cache_values</div></div>'
    _scorer_card = "QiniScorer (OOF-Qini)" if _fmt_scorer == "qini" else "RScorer (R-Score)"
    h += f'<div class="cd"><div class="cd-l">Scorer</div><div class="cd-v sm">{_scorer_card}</div></div>'
    if _fmt_op and _fmt_op > 0:
        _fmt_omg = cs.get("final_tuning_overfit_max_penalized_gap", 1.0)
        _fmt_cap_txt = f", Cap {_fmt_omg}" if _fmt_omg and _fmt_omg > 0 else ", kein Cap"
        h += f'<div class="cd"><div class="cd-l">Overfit-Penalty</div><div class="cd-v">{_fmt_op} (Tol. {cs.get("final_tuning_overfit_tolerance", 0.10)}{_fmt_cap_txt})</div></div>'
    h += f'<div class="cd"><div class="cd-l">Internes CV</div><div class="cd-v">{fmt_internal_cv}</div></div>'
    if fmt_sf:
        h += '<div class="cd"><div class="cd-l">Single-Fold</div><div class="cd-v">aktiv</div></div>'
    h += '</div>'

    # FMT plan table (like App FinalTuningPlanPreview)
    if collector.fmt_plan:
        total_fmt_fits = sum(r.get("total_fits", 0) for r in collector.fmt_plan)
        h += '<h3>Tuning-Plan pro Modell</h3>'
        h += '<div class="tbl-scroll"><table class="dt"><thead><tr><th>Modell</th><th>Methode</th><th>Trials</th><th>Fits/Trial</th><th>Total Fits</th></tr></thead><tbody>'
        for r in collector.fmt_plan:
            method = r.get("method", "")
            h += f'<tr><td><strong>{escape(r.get("model",""))}</strong></td>'
            h += f'<td>{escape(method)}</td>'
            h += f'<td>{r.get("trials",0)}</td>'
            h += f'<td>{r.get("fits_per_trial",0)}</td>'
            h += f'<td><strong>{r.get("total_fits",0):,}</strong></td></tr>'
        h += '</tbody></table></div>'
        # Explanation per model
        for r in collector.fmt_plan:
            if r.get("note"):
                h += f'<p style="font-size:12.5px;color:var(--text-l);margin:2px 28px 8px;line-height:1.5"><strong>{escape(r.get("model",""))}</strong>: {escape(r.get("note",""))}</p>'
        h += f'<p style="font-size:13px;margin:8px 28px;font-family:var(--mono);color:var(--text-l)">Gesamt: <strong style="color:var(--gold-text)">{total_fmt_fits:,} Fits</strong></p>'
    elif not collector.fmt_plan:
        # Fallback: show basic info without plan
        fits_per_dml = fmt_internal_cv * 2 + 1
        dr_folds = 1 if fmt_sf else fmt_outer_cv
        h += f'<p class="expl">Nuisance einmalig gecacht (Pre-Fit: {dr_folds} × {fits_per_dml} Fits). Pro Trial: {dr_folds} × refit_final(). cv={fmt_internal_cv}.</p>'

    # Best FMT-Scores (Reihenfolge wie Plan-Tabelle)
    if fmt.get("best_scores"):
        raw_scores = {k: v for k, v in fmt["best_scores"].items() if "__adjusted" not in k}
        pen_scores = {k.replace("__adjusted", ""): v for k, v in fmt["best_scores"].items() if "__adjusted" in k}
        # Reihenfolge: Plan-Modelle zuerst, dann Rest (falls vorhanden)
        _plan_order = [r.get("model", "") for r in collector.fmt_plan] if collector.fmt_plan else []
        _ordered_models = [m for m in _plan_order if m in raw_scores] + [m for m in raw_scores if m not in _plan_order]
        h += '<h3>Best FMT-Scores</h3>'
        _fmt_scorer = fmt.get("scorer", "rscore")
        if _fmt_scorer == "qini":
            h += '<p class="expl">OOF-Qini (aggregierter Qini-Koeffizient über alle Out-of-Fold-Predictions). Qini &gt; 0 = Modell-Ranking besser als Zufall.</p>'
        else:
            h += '<p class="expl">R-Score via externem RScorer (unabhängige Nuisance, 2-Fold T×Y). R-Score &gt; 0 = echte Heterogenität, ≈ 0 = Intercept-Only, &lt; 0 = Overfitting.</p>'
        _score_col = "Qini" if _fmt_scorer == "qini" else "R-Score"
        h += f'<div class="tbl-scroll"><table class="dt"><thead><tr><th>Modell</th><th>{_score_col}</th>'
        if pen_scores:
            h += '<th>Penalisiert</th>'
        h += '</tr></thead><tbody>'
        for model in _ordered_models:
            score = raw_scores[model]
            h += f'<tr><td><strong>{escape(model)}</strong></td><td>{score:.6f}</td>'
            if pen_scores:
                pen = pen_scores.get(model)
                h += f'<td>{pen:.6f}</td>' if pen is not None else '<td>–</td>'
            h += '</tr>'
        h += '</tbody></table></div>'

    # Best hyperparameters
    if collector.fmt_best_params:
        h += '<details class="detail-box"><summary>Gefundene Hyperparameter (Final-Modell)</summary><div class="detail-content">'
        # Reihenfolge wie Plan-Tabelle
        _plan_order_p = [r.get("model", "") for r in collector.fmt_plan] if collector.fmt_plan else []
        _ordered_params = [(m, collector.fmt_best_params[m]) for m in _plan_order_p if m in collector.fmt_best_params]
        _ordered_params += [(m, p) for m, p in collector.fmt_best_params.items() if m not in _plan_order_p]
        for model, params in _ordered_params:
            # Bei "both"-Modus gewählten Learner prominent anzeigen
            _lt = params.get("_learner_type")
            _lt_badge = ""
            if _lt:
                _lt_disp = {"lgbm": "LightGBM", "catboost": "CatBoost"}.get(_lt, _lt)
                _lt_badge = f' <span style="font-size:11px;background:#fef2f2;color:#6B0D15;padding:2px 8px;border-radius:10px;border:1px solid #e8b4b8;font-weight:600;margin-left:8px">{escape(_lt_disp)}</span>'
            h += f'<h4 style="margin-top:10px"><strong>{escape(model)}</strong>{_lt_badge}</h4>'
            h += '<div class="tbl-scroll" style="margin:4px 0 10px"><table class="dt"><thead><tr><th>Parameter</th><th>Wert</th></tr></thead><tbody>'
            for pk, pv in sorted(params.items()):
                # _learner_type nicht in der Parameter-Tabelle wiederholen (bereits im Badge)
                if pk == "_learner_type":
                    continue
                h += f'<tr><td><code>{escape(pk)}</code></td><td>{escape(str(pv))}</td></tr>'
            h += '</tbody></table></div>'
        h += '</div></details>'
    return h


def _render_cft(collector, cs) -> str:
    """Baut den Inhalt der CausalForest-Tuning-Sektion (leer, wenn keine CFT-Info).

    Zeigt ALLE getuneten CF-Modelle (CausalForest und/oder CausalForestDML) —
    analog zur FMT-Sektion, die ebenfalls eine Zeile pro Modell auflistet.
    """
    results = list(collector.cft_results or [])
    if not results:
        return ""

    # Scorer ist für alle CF-Modelle gleich (cfg.causal_forest.scorer).
    _scorer = results[0].get("scorer", "rscore")

    h = '<p class="expl">Optimiert 4 kausale Forest-Parameter via Optuna: max_depth, min_weight_fraction_leaf, min_var_fraction_leaf (EconML tune()-Suchraum) + criterion (mse/het). '
    if _scorer == "qini":
        h += 'Bewertung per QiniScorer (aggregierter OOF-Qini). '
    else:
        h += 'Bewertung per RScorer (unabhängige Nuisance, 2-Fold T×Y). '
    h += 'n_estimators=100 beim Tuning, 500 bei Production. '
    if _scorer == "qini":
        h += 'Qini &gt; 0 = Modell-Ranking besser als Zufall.</p>'
    else:
        h += 'R-Score &gt; 0 = echte Heterogenität, ≈ 0 = Intercept-Only, &lt; 0 = Overfitting.</p>'

    # Overfit-Penalty (CausalForest) — analog zu BLT und FMT anzeigen, falls aktiv.
    _cft_op = cs.get("causal_forest_overfit_penalty", 0.0)
    if _cft_op and _cft_op > 0:
        _cft_ot = cs.get("causal_forest_overfit_tolerance", 0.10)
        _cft_omg = cs.get("causal_forest_overfit_max_penalized_gap", 1.0)
        _cft_cap = f", Cap {_cft_omg}" if _cft_omg and _cft_omg > 0 else ", kein Cap"
        h += (f'<p class="expl" style="margin:4px 28px 12px"><strong>Overfit-Penalty:</strong> '
              f'{_cft_op} (Tol. {_cft_ot}{_cft_cap}) — bestraft Trials, deren Train-Score den '
              f'Val-Score über die Toleranz hinaus übersteigt (~50% mehr Rechenzeit pro Trial '
              f'durch zusätzliche Train-Predictions).</p>')

    # Fit-Schätzung (cache_values-bewusst). WICHTIG: CFT nutzt für die ÄUSSEREN
    # OOF-Folds dieselbe Zahl wie für das innere Cross-Fitting — beide =
    # data_processing.dml_crossfit_folds (causal_forest.py:140,200). Das
    # unterscheidet CFT von FMT (dessen äußere Folds cross_validation_splits sind).
    _xfit = int(cs.get("dml_crossfit_folds", 5) or 5)
    _mc = int(cs.get("mc_iters", 1) or 1)
    _scorer_fits = 0 if _scorer == "qini" else 4  # RScorer: cv=2 × (model_y+model_t)

    def _cft_fits(model_type, n_trials, sf):
        outer = 1 if sf else _xfit
        # CFDML: cache_values-Pre-Fit pro Fold = mc×xfit×2 Nuisance + 1 Forest (model_final).
        # Reiner GRF (CausalForestAdapter): KEIN Forest-Pre-Fit — der Adapter wird erst in den
        # Trials pro Fold gefittet (causal_forest.py: nur Split-Vorberechnung vor dem Loop).
        per_fit = (_mc * _xfit * 2 + 1) if "DML" in (model_type or "") else 0
        total = outer * (per_fit + _scorer_fits) + int(n_trials) * outer
        return outer, per_fit, total

    # Per-Modell-Tabelle (analog FMT-Tuning-Plan)
    h += '<h3>Tuning pro Modell</h3>'
    h += ('<div class="tbl-scroll"><table class="dt"><thead><tr><th>Modell</th><th>Modus</th>'
          '<th>Fold-Strategie</th><th>Trials</th><th>Berechnung</th><th>Fits (geschätzt)</th></tr></thead><tbody>')
    _total_all = 0
    for r in results:
        mt = r.get("model_type", "?"); mode = r.get("mode", ""); sf = bool(r.get("single_fold", False))
        nt = int(r.get("n_trials", 0) or 0); nc = r.get("n_trials_completed", 0)
        outer, per_fit, total = _cft_fits(mt, nt, sf)
        _total_all += total
        _calc = f'{outer}F × ({per_fit}+{_scorer_fits}) Pre + {nt}T × {outer}'
        _sf_lbl = "Single-Fold" if sf else "Multi-Fold"
        h += (f'<tr><td><strong>{escape(mt)}</strong></td><td>{escape(mode)}</td>'
              f'<td>{_sf_lbl}</td><td>{nc} / {nt}</td>'
              f'<td style="font-family:var(--mono);font-size:11px;color:var(--text-l)">{escape(_calc)}</td>'
              f'<td><strong>{total:,}</strong></td></tr>')
    h += '</tbody></table></div>'
    if len(results) > 1:
        h += (f'<p style="font-size:13px;margin:8px 28px;font-family:var(--mono);color:var(--text-l)">'
              f'Gesamt: <strong style="color:var(--ruby)">{_total_all:,} Fits</strong></p>')

    # Best CFT-Score (eine Zeile pro Modell)
    _scored = [r for r in results if r.get("best_score") is not None]
    if _scored:
        _score_lbl = "Qini" if _scorer == "qini" else "R-Score"
        h += '<h3>Best CFT-Score</h3>'
        if _scorer == "qini":
            h += '<p class="expl">OOF-Qini (aggregierter Qini-Koeffizient). Qini &gt; 0 = Modell-Ranking besser als Zufall.</p>'
        else:
            h += '<p class="expl">R-Score via externem RScorer (unabhängige Nuisance, 2-Fold T×Y). R-Score &gt; 0 = echte Heterogenität, ≈ 0 = Intercept-Only, &lt; 0 = Overfitting.</p>'
        h += f'<div class="tbl-scroll"><table class="dt"><thead><tr><th>Modell</th><th>{_score_lbl}</th></tr></thead><tbody>'
        for r in _scored:
            h += f'<tr><td><strong>{escape(r.get("model_type","?"))}</strong></td><td>{r.get("best_score"):.6f}</td></tr>'
        h += '</tbody></table></div>'

    # Best hyperparameters (pro Modell)
    if collector.cft_best_params:
        h += '<details class="detail-box"><summary>Gefundene Forest-Parameter</summary><div class="detail-content">'
        for model, params in collector.cft_best_params.items():
            h += f'<h4 style="margin-top:10px"><strong>{escape(model)}</strong></h4>'
            h += '<div class="tbl-scroll" style="margin:4px 0 10px"><table class="dt"><thead><tr><th>Parameter</th><th>Wert</th></tr></thead><tbody>'
            for pk, pv in sorted(params.items()):
                h += f'<tr><td><code>{escape(pk)}</code></td><td>{escape(str(pv))}</td></tr>'
            h += '</tbody></table></div>'
        h += '</div></details>'
    return h


_LOWER_BETTER_HINTS = ("_se", "stderr", "std_err", "brier", "error", "loss", "rmse", "mae", "mse")


def _metric_higher(met: str, default: bool) -> bool:
    """Optimierungsrichtung je Metrik: Fehler-/Streuungsmaße sind
    "niedriger = besser", alles andere folgt der Report-Voreinstellung
    (higher der Selektionsmetrik). Vorher galt das eine Flag pauschal für
    ALLE Spalten — Pfeile und Best-Marker wären für ein Fehlermaß falsch."""
    m = met.lower()
    if any(hint in m for hint in _LOWER_BETTER_HINTS):
        return False
    return default


def _render_comparison(collector, cs, champ, sel_met, higher, is_external, _is_tmes=False) -> str:
    """Baut den Inhalt der Modellvergleichs-Sektion."""
    import math

    def _num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

    all_mets = sorted({k for m in collector.model_metrics.values() for k in m
                       if isinstance(m.get(k), (int, float)) and not isinstance(m.get(k), bool)})

    # Bester Wert je Metrik — richtungsbewusst (Fehlermaße: min), NaN/Inf
    # gefiltert (max() mit NaN wäre undefiniert), int-Metriken eingeschlossen.
    best_per_met = {}
    for met in all_mets:
        vals = [mx.get(met) for mx in collector.model_metrics.values() if _num(mx.get(met))]
        if vals:
            best_per_met[met] = max(vals) if _metric_higher(met, higher) else min(vals)

    _study_type = cs.get("study_type", "rct")
    _qn = getattr(collector, "qini_noise_info", {}) or {}
    # Referenz-Scores (kein trainiertes Modell): historischer Score + Segment-Benchmark.
    _ref_names = set()
    _sb_cmp = getattr(collector, "segment_benchmark_info", {}) or {}
    if _sb_cmp.get("name"):
        _ref_names.add(str(_sb_cmp["name"]))
    _hc_cmp = (collector.heterogeneity_assessment or {}).get("hist_comparison") or {}
    if _hc_cmp.get("hist_name"):
        _ref_names.add(str(_hc_cmp["hist_name"]))
    if getattr(collector, "per_file_qini_hist_name", ""):
        _ref_names.add(str(collector.per_file_qini_hist_name))
    _refs_in_table = sorted(_ref_names & set(collector.model_metrics.keys()))
    h = '<p class="expl">' + (('Uplift-Metriken basierend auf <strong>Out-of-Fold-Predictions</strong> (externe K-Fold Cross-Validation über den Gesamtdatensatz), ausgewertet <strong>ausschließlich auf dem eval_mask-Subset (TMES)</strong>. Die Eval-Zeilen fließen in das Training der übrigen Folds ein.' if _is_tmes else 'Uplift-Metriken basierend auf dem <strong>externen Evaluationsdatensatz</strong>. Modelle wurden auf den Trainingsdaten trainiert und hier auf ungesehenen Daten evaluiert.') if is_external else 'Uplift-Metriken basierend auf Out-of-Fold-Predictions (externe K-Fold Cross-Validation für alle Modelle).') + ' Champion ist hervorgehoben. <span class="best-marker-legend">Bester Wert</span> je Metrik ist markiert.</p>'
    if _qn:
        _two_fn = 2.0 * float(_qn.get("sd", 0.0))
        h += (f'<p class="expl"><strong>Qini-Rauschband:</strong> ±{fmt_num(_two_fn, decimals_for([_two_fn] + [mx_.get("qini") for mx_ in collector.model_metrics.values()]))} (2σ, Permutations-Null auf diesem '
              f'Eval-Kontext{", gruppenweise" if _qn.get("grouped") else ""}) — Qini-Werte innerhalb dieses Bands sind '
              f'von Zufall nicht unterscheidbar. Details in der Heterogenitäts-Sektion. Trainings-/Tuning-OOF-Metriken '
              f'sind selektionsverzerrt (Maximum über viele Trials) und nicht mit diesen Eval-Werten vergleichbar.</p>')
    if _refs_in_table:
        _ref_expl = []
        if _hc_cmp.get("hist_name") in _refs_in_table or (collector.per_file_qini_hist_name in _refs_in_table):
            _ref_expl.append('der <strong>historische Score</strong> (Bestands-Score aus der S-Datei, gemäß higher_is_better orientiert)')
        if _sb_cmp.get("name") in _refs_in_table:
            _ref_expl.append('der <strong>Segment-Benchmark</strong> (Stufen-Score: jede Eval-Zeile erhält den out-of-fold aus Trainingszeilen geschätzten, per Homogenitätstest + Shrinkage stabilisierten Treatment-Effekt ihres Segments — Entstehung im Detail in der Heterogenitäts-Sektion)')
        h += ('<p class="expl"><strong>Referenz-Zeilen:</strong> ' + " und ".join(_ref_expl) +
              ' sind keine trainierten Modelle, sondern Vergleichsmaßstäbe. Sie werden mit identischer '
              'Qini-Mechanik auf denselben Eval-Zeilen bewertet und nehmen nicht an der Champion-Wahl teil.</p>')
    if _study_type == "rct":
        h += '<p class="expl">Alle Metriken basieren auf randomisierten Daten und sind direkt als kausale Effekte interpretierbar. Qini, AUUC und Policy Value messen die tatsächliche Wirksamkeit der modellbasierten Targeting-Strategie.</p>'
    else:
        h += '<p class="expl">Metriken basieren auf Out-of-Fold-Predictions mit Confounding-Korrektur (DML/DR-Modelle). Qini und AUUC sind als Ranking-Metriken zwischen Modellen valide. Der naive Policy Value wird nicht berechnet, da er durch Confounding verzerrt sein kann. Die DR-korrigierten Policy Values aus dem DRTester (mit Konfidenzintervallen) sind die primäre Evaluationsgrundlage.</p>'

    # Table with best-value highlighting
    h += '<div class="tbl-scroll"><table class="dt"><thead><tr><th>Modell</th>'
    for met in all_mets:
        arrow = " ▲" if _metric_higher(met, higher) else " ▼"
        is_sel = met == sel_met
        cls = ' class="sel-met"' if is_sel else ""
        h += f'<th{cls}>{escape(met)}{arrow}</th>'
    h += '</tr></thead><tbody>'
    order = sorted(collector.model_metrics.keys(), key=lambda m: (
        -(collector.model_metrics[m].get(sel_met, float('-inf')) if higher else -collector.model_metrics[m].get(sel_met, float('inf')))
    ))
    # Je Metrik-Spalte eine Stellenzahl (mindestens 6 wie bisher, mehr bei sehr kleinen Werten).
    _col_dec = {met: decimals_for([mx_.get(met) for mx_ in collector.model_metrics.values()
                                   if isinstance(mx_.get(met), float)], min_dec=6) for met in all_mets}
    for mn in order:
        mx = collector.model_metrics[mn]
        ic = mn == champ
        tr_cls = ' class="champ-row"' if ic else ''
        champ_badge = ' <span class="badge-c">Champion</span>' if ic else ''
        if mn in _ref_names:
            champ_badge += ' <span class="badge-ref" title="Referenz-Score, kein trainiertes Modell — nimmt nicht an der Champion-Wahl teil">Referenz</span>'
        h += f'<tr{tr_cls}><td><strong>{escape(mn)}</strong>{champ_badge}</td>'
        for met in all_mets:
            v = mx.get(met)
            if _num(v):
                is_best = best_per_met.get(met) is not None and abs(v - best_per_met[met]) < 1e-9
                cls = ' class="best-val"' if is_best else ""
                cell = f"{v:,}" if isinstance(v, int) else fmt_num(v, _col_dec[met])
                h += f'<td{cls}>{cell}</td>'
            elif isinstance(v, float):  # NaN/Inf: vorher stand wörtlich "nan" in der Zelle
                h += '<td class="na" title="nicht berechnet (NaN/Inf)">–</td>'
            else:
                h += '<td class="na">–</td>'
        h += '</tr>'
    h += '</tbody></table></div></div>'

    # Ranking mini-bars for selection metric
    sel_vals = [(mn, collector.model_metrics[mn].get(sel_met, 0)) for mn in order if isinstance(collector.model_metrics[mn].get(sel_met), float)]
    if sel_vals:
        max_val = max(abs(v) for _, v in sel_vals) or 1
        _rd = decimals_for([v for _, v in sel_vals])
        h += f'<h3>Ranking ({escape(sel_met)})</h3>'
        h += '<div class="rank-bars">'
        for i, (mn, v) in enumerate(sorted(sel_vals, key=lambda x: -x[1] if higher else x[1])):
            pct = abs(v) / max_val * 100
            ic = mn == champ
            bar_cls = "rank-bar champ" if ic else "rank-bar"
            medal = ["🥇", "🥈", "🥉"][i] if i < 3 else f"#{i+1}"
            h += (
                f'<div class="{bar_cls}">'
                f'<span class="rank-pos">{medal}</span>'
                f'<span class="rank-name">{escape(mn)}</span>'
                f'<div class="rank-track"><div class="rank-fill" style="width:{pct:.1f}%"></div></div>'
                f'<span class="rank-val">{fmt_num(v, _rd)}</span>'
                f'</div>'
            )
        h += '</div>'

    h += '<details class="detail-box"><summary>Metriken erklärt</summary><div class="detail-content"><dl>'
    for met in all_mets:
        ex = _get_metric_explanation(met)
        if ex:
            h += f'<dt><code>{escape(met)}</code></dt><dd>{escape(ex)}</dd>'
    h += '</dl></div></details>'
    return h


def _render_model_detail(mn, plots, cs, champ, is_external, _is_tmes=False) -> str:
    """Baut den Inhalt einer einzelnen Modell-Detail-Sektion."""
    ic = mn == champ
    eval_note = (" Plots basieren auf dem eval_mask-Subset (Out-of-Fold-Predictions, TMES)." if _is_tmes
                 else (" Plots basieren auf dem externen Eval-Datensatz." if is_external else ""))
    champ_badge = '&ensp;<span class="badge-c">Champion</span>' if ic else ''
    h = f'<p class="expl">Diagnose-Plots für <strong>{escape(mn)}</strong>{champ_badge}.{eval_note}</p>'
    _no_confounding_models = {"SLearner", "TLearner", "CausalForest"}
    if cs.get("study_type", "rct") != "rct" and mn in _no_confounding_models:
        h += '<p class="expl" style="color:#b45309;background:#fffbeb;padding:8px 14px;border-radius:8px;border:1px solid #e8d49c">⚠ Dieses Modell hat keine Confounding-Korrektur. Die geschätzten Treatment-Effekte sind bei Beobachtungsdaten möglicherweise verzerrt. Nur als Baseline-Vergleich empfohlen.</p>'
    h += '<div class="plot-grid">'
    for pk, b64 in plots.items():
        title, expl = _PLOT_EXPLANATIONS.get(pk, (None, None))
        if title is None:
            for pfx, (pt, pe) in _PLOT_PREFIX_EXPLANATIONS.items():
                if pk.startswith(pfx):
                    title, expl = pt, pe
                    break
            else:
                title, expl = pk.replace("_", " ").title(), ""
        h += f'<div class="plot-card"><h4>{escape(title)}</h4>'
        if expl:
            h += f'<p class="plot-expl">{escape(expl)}</p>'
        h += f'<img src="data:image/png;base64,{b64}" alt="{escape(title)}" loading="lazy"></div>'
    h += '</div>'
    return h


def _render_surrogate(collector, champ) -> str:
    """Baut den Inhalt der Surrogate-Sektion (leer, wenn keine Surrogate-Info)."""
    if not collector.surrogate_info:
        return ""
    si = collector.surrogate_info
    h = '<p class="expl">Surrogate-Einzelbaum: interpretierbare Nachbildung der Champion-CATE-Funktion. Trainiert auf den Train-Predictions (Full-Data-Refit) des Champions, OOS-Predictions via K-Fold CV.</p><div class="cg">'
    h += f'<div class="cd"><div class="cd-l">Teacher</div><div class="cd-v">{escape(str(si.get("champion","–")))}</div></div>'
    if si.get("depth"):
        h += f'<div class="cd"><div class="cd-l">Tiefe</div><div class="cd-v">{si["depth"]}</div></div>'
    if si.get("n_leaves"):
        h += f'<div class="cd"><div class="cd-l">Blätter</div><div class="cd-v">{si["n_leaves"]}</div></div>'
    h += '</div>'
    if si.get("metrics"):
        cm = collector.model_metrics.get(champ, {})
        h += '<h3>Surrogate vs. Champion</h3><div class="tbl-scroll"><table class="dt"><thead><tr><th>Metrik</th><th>Champion</th><th>Surrogate</th><th>Retention</th></tr></thead><tbody>'
        for k, v in si["metrics"].items():
            cv = cm.get(k)
            ret_pct = v / cv * 100 if isinstance(cv, float) and cv != 0 else 0
            ret_color = "var(--green)" if ret_pct >= 80 else "var(--gold)" if ret_pct >= 60 else "var(--ruby)"
            ret_bar = f'<div class="bar-bg" style="width:80px"><div class="bar-fill" style="width:{min(ret_pct,100)}%;background:{ret_color}"></div></div><span class="bar-pct">{ret_pct:.0f}%</span>' if ret_pct > 0 else "–"
            h += f'<tr><td><code>{escape(k)}</code></td><td>{f"{cv:.6f}" if isinstance(cv, float) else "–"}</td><td>{v:.6f}</td><td>{ret_bar}</td></tr>'
        h += '</tbody></table></div>'
    return h


def _render_explainability(collector) -> str:
    """Baut den Inhalt der Explainability-Sektion."""
    expl_model = collector.explainability_info.get("model_name", "")
    expl_note = f' Analysiert auf Basis von <strong>{escape(expl_model)}</strong>.' if expl_model else ''
    ensemble_hint = ''
    if collector.champion_name == "Ensemble" and expl_model and expl_model != "Ensemble":
        ensemble_hint = ' <em>(Ensemble ist Champion — Explainability auf bestem Einzelmodell.)</em>'
    h = f'<p class="expl">Feature-Importances auf Uplift-Ebene: welche Features die Heterogenität des Treatment-Effekts treiben.{expl_note}{ensemble_hint}</p><div class="plot-grid">'
    for pn, b64 in collector.explainability_plots.items():
        h += f'<div class="plot-card"><h4>{escape(pn)}</h4><img src="data:image/png;base64,{b64}" alt="{escape(pn)}" loading="lazy"></div>'
    h += '</div>'
    return h


def _render_timing(collector) -> str:
    """Baut den Inhalt der Laufzeiten-Sektion."""
    total = collector.total_elapsed or sum(collector.step_durations.values())
    max_dur = max(collector.step_durations.values()) if collector.step_durations else 0
    h = '<div class="tbl-scroll"><table class="dt"><thead><tr><th>Schritt</th><th>Dauer</th><th>Anteil</th></tr></thead><tbody>'
    for step, dur in collector.step_durations.items():
        pct = dur / total * 100 if total > 0 else 0
        is_max = abs(dur - max_dur) < 0.01
        row_cls = ' class="champ-row"' if is_max else ""
        bold_s, bold_e = ("<strong>", "</strong>") if is_max else ("", "")
        h += f'<tr{row_cls}><td>{bold_s}{escape(step)}{bold_e}</td><td>{bold_s}{_fmt_dur(dur)}{bold_e}</td><td><div class="bar-bg"><div class="bar-fill" style="width:{min(pct,100)}%"></div></div><span class="bar-pct">{pct:.1f}%</span></td></tr>'
    h += '</tbody></table></div>'
    if total > 0:
        h += f'<div style="margin-top:10px;font-size:14px;font-weight:600;color:var(--ruby-d)">Gesamt: {_fmt_dur(total)}</div>'
    return h


def generate_html_report(collector: ReportCollector, output_path: str) -> str:
    """Generiert den HTML-Report und speichert ihn unter output_path."""
    sections_html = []
    nav_items = []  # list of tuples: ("section", sid, title, num) or ("label", text)
    sec_n = 0
    cs = collector.config_summary
    ds = collector.data_stats

    def _nav_label(text: str):
        nav_items.append(("label", text))
        sections_html.append(
            f'<div class="cat-divider"><span class="cat-label">{escape(text)}</span></div>'
        )

    def _sec(sid: str, title: str, content: str):
        nonlocal sec_n
        sec_n += 1
        nav_items.append(("section", sid, title, sec_n))
        sections_html.append(
            f'<section id="{sid}" class="rs">'
            f'<div class="rs-head"><span class="rs-num">{sec_n}</span><h2>{escape(title)}</h2></div>'
            f'{content}</section>'
        )

    # ── Executive Summary ──
    champ = collector.champion_name or "–"
    sel_met = cs.get("selection_metric", "qini")
    champ_score = collector.model_metrics.get(champ, {}).get(sel_met)
    n_models = len(collector.model_metrics) if collector.model_metrics else len(cs.get("models", []))
    _is_tmes = bool(cs.get("eval_mask_file")) and cs.get("validate_on") != "external"
    is_external = cs.get("validate_on") == "external" or _is_tmes  # TMES zeigt Eval-Subset
    eds = collector.eval_data_stats
    summary_html = _render_summary_bar(collector, cs, ds, eds, champ, champ_score, sel_met, n_models, is_external, _is_tmes)

    # ── 1. Übersicht ──
    _nav_label("Überblick")
    _sec("overview", "Übersicht", _render_overview(collector, cs, ds, eds, champ, is_external, _is_tmes))

    # ── 1b. Heterogeneity Assessment + Historischer Vergleich ──
    _het_html = _render_heterogeneity(collector)
    if _het_html:
        _sec("heterogeneity", "Heterogenität", _het_html)

    # ── 2. Datengrundlage ──
    _sec("data", "Datengrundlage", _render_data(collector, ds, eds, is_external, _is_tmes))

    # ── 2b. Datenaufbereitung (wenn DataPrep-Info vorhanden) ──
    _dataprep_html = _render_dataprep(collector, cs)
    if _dataprep_html:
        _sec("dataprep", "Datenaufbereitung", _dataprep_html)

    # ── 3. Feature-Selektion ──
    _has_modeling = False
    if cs.get("feature_selection_enabled"):
        if not _has_modeling:
            _nav_label("Modellierung")
            _has_modeling = True
        _sec("feature_sel", "Feature-Selektion", _render_feature_selection(collector, cs))


    # ── 4. Base-Learner-Tuning ──
    if cs.get("tuning_enabled") and collector.tuning_scores:
        if not _has_modeling:
            _nav_label("Modellierung")
            _has_modeling = True
        _sec("tuning", "Base-Learner-Tuning", _render_tuning(collector, cs))

    # ── 5. Final-Model-Tuning ──
    if cs.get("final_tuning_enabled"):
        if not _has_modeling:
            _nav_label("Modellierung")
            _has_modeling = True
        _sec("fmt", "Final-Model-Tuning", _render_fmt(collector, cs))

    # ── 5b. CausalForest-Tuning (CFT) ──
    _cft_html = _render_cft(collector, cs)
    if _cft_html:
        _sec("cft", "CausalForest-Tuning", _cft_html)

    # ── 6. Modellvergleich ──
    higher = cs.get("higher_is_better", True)
    if collector.model_metrics:
        _nav_label("Ergebnisse")
        _sec("comparison", "Modellvergleich", _render_comparison(collector, cs, champ, sel_met, higher, is_external, _is_tmes))

    # ── 6b. Qini je Quelldatei (Champion) — Vertiefung des Modellvergleichs ──
    _pfq_html = _render_per_file_qini(collector)
    if _pfq_html:
        _sec("per_file_qini", "Qini je Quelldatei", _pfq_html)

    # ── 7. Modell-Details ──
    # Sortierung: gleiche Reihenfolge wie im Modellvergleich (Ranking nach Selektionsmetrik)
    _plot_order = sorted(collector.model_plots.keys(), key=lambda m: (
        -(collector.model_metrics.get(m, {}).get(sel_met, float('-inf')) if higher else -collector.model_metrics.get(m, {}).get(sel_met, float('inf')))
    )) if collector.model_metrics else sorted(collector.model_plots.keys())
    for mn in _plot_order:
        plots = collector.model_plots.get(mn, {})
        if not plots:
            continue
        _sec(f"model_{mn}", f"Modell: {mn}", _render_model_detail(mn, plots, cs, champ, is_external, _is_tmes))

    # ── 8. Surrogate (unter Ergebnisse) ──
    _surrogate_html = _render_surrogate(collector, champ)
    if _surrogate_html:
        _sec("surrogate", "Surrogate-Einzelbaum", _surrogate_html)

    # ── 9. Explainability ──
    if collector.explainability_plots:
        _nav_label("Interpretation")
        _sec("explainability", "Explainability", _render_explainability(collector))

    # ── 10. Laufzeiten ──
    if collector.step_durations:
        _nav_label("Meta")
        _sec("timing", "Laufzeiten", _render_timing(collector))

    # ── Assemble ──
    nav_parts = []
    for item in nav_items:
        if item[0] == "label":
            nav_parts.append(f'<div class="nav-lbl">{escape(item[1])}</div>')
        else:
            _, sid, t, n = item
            nav_parts.append(f'<a href="#{sid}" data-section="{sid}"><span class="nav-num">{n}</span>{escape(t)}</a>')
    nav_html = "\n".join(nav_parts)
    body_html = summary_html + "\n" + "\n".join(sections_html)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    html = _HTML_TEMPLATE.replace("{{NAV}}", nav_html).replace("{{BODY}}", body_html).replace("{{TIMESTAMP}}", ts).replace("{{CHAMPION}}", escape(champ)).replace("{{EXPERIMENT}}", escape(cs.get("experiment_name", "rubin")))
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    _logger.info("HTML-Report geschrieben: %s", output_path)
    return output_path


# ---------------------------------------------------------------------------
# HTML Template
# ---------------------------------------------------------------------------

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>rubin – Analyse-Report</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
@font-face{font-family:'DM Sans';src:local('DM Sans'),local('DMSans')}
@font-face{font-family:'JetBrains Mono';src:local('JetBrains Mono'),local('JetBrainsMono')}
:root{--ruby:#9B111E;--ruby-l:#C4343F;--ruby-d:#6B0D15;--ruby-pale:#FDF2F3;--ruby-bg:#faf7f8;--gold:#D4A853;--gold-text:#8A6D1B;--green:#1a7f37;--text:#24292f;--text-l:#57606a;--text-f:#707070;--border:#e0d6d7;--card:#fff;--code-bg:#f8f0f0;--sh:0 1px 4px rgba(155,17,30,.06),0 4px 20px rgba(155,17,30,.04);--sh-lg:0 4px 24px rgba(107,13,21,.1),0 1px 6px rgba(0,0,0,.04);--r:10px;--font:'DM Sans',system-ui,-apple-system,sans-serif;--mono:'JetBrains Mono',ui-monospace,monospace}
*{margin:0;padding:0;box-sizing:border-box}
html{scroll-behavior:smooth}
body{font-family:var(--font);font-size:15px;line-height:1.7;color:var(--text);background:var(--ruby-bg)}
.topbar{position:fixed;top:0;left:0;right:0;z-index:100;background:linear-gradient(135deg,var(--ruby-d) 0%,var(--ruby) 55%,var(--ruby-l) 100%);height:60px;display:flex;align-items:center;padding:0 32px;box-shadow:0 2px 16px rgba(107,13,21,.3)}
.topbar-logo{margin-right:14px;flex-shrink:0}
.topbar h1{color:#fff;font-size:22px;font-weight:700;letter-spacing:.5px}
.topbar .sub{color:rgba(255,255,255,.55);font-size:13px;margin-left:16px;font-weight:400}
.topbar .sub strong{color:rgba(255,255,255,.85);font-weight:600}
.layout{display:flex;margin-top:60px;min-height:calc(100vh - 60px)}
.sidebar{width:260px;min-width:260px;background:var(--card);border-right:1px solid var(--border);position:sticky;top:60px;height:calc(100vh - 60px);overflow-y:auto;padding:20px 0;align-self:flex-start}
.sidebar a{display:flex;align-items:center;gap:8px;padding:8px 20px;color:var(--text-l);text-decoration:none;font-size:13.5px;border-left:3px solid transparent;transition:all .15s}
.sidebar a:hover{background:var(--ruby-pale);color:var(--ruby)}
.sidebar a.active{border-left-color:var(--ruby);color:var(--ruby-d);font-weight:600;background:var(--ruby-pale)}
.nav-num{display:inline-flex;align-items:center;justify-content:center;width:22px;height:22px;border-radius:6px;background:var(--ruby-pale);color:var(--ruby);font-size:11px;font-weight:700;flex-shrink:0}
.sidebar a.active .nav-num{background:var(--ruby);color:#fff}
.sidebar .nav-lbl{font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:1.2px;color:var(--text-f);padding:16px 20px 6px}
.sidebar .nav-lbl:first-child{padding-top:8px}
.cat-divider{margin:32px 0 16px;padding:0 4px;display:flex;align-items:center;gap:14px}
.cat-divider::after{content:'';flex:1;height:1px;background:var(--border)}
.cat-label{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:1.5px;color:var(--text-f);white-space:nowrap}
.cat-divider:first-child{margin-top:0}
.main{width:100%;max-width:1040px;margin:0 auto;padding:32px 48px 80px;box-sizing:border-box}
.summary-bar{background:linear-gradient(135deg,var(--ruby-d),var(--ruby));border-radius:var(--r);padding:20px 28px;margin-bottom:24px;box-shadow:var(--sh-lg);position:relative;overflow:hidden}
.summary-bar::after{content:'';position:absolute;right:-20px;top:-20px;width:140px;height:140px;background:rgba(255,255,255,0.04);clip-path:polygon(50% 0%,85% 25%,85% 75%,50% 100%,15% 75%,15% 25%);animation:gem-spin 80s linear infinite}
@keyframes gem-spin{from{transform:rotate(0deg)}to{transform:rotate(360deg)}}
.summary-items{display:flex;flex-wrap:wrap;gap:8px 24px}
.si{color:rgba(255,255,255,.7);font-size:13.5px}
.si strong{color:#fff;font-weight:700}
.rs{margin-bottom:24px;background:var(--card);border-radius:var(--r);padding:0;box-shadow:var(--sh);overflow:hidden}
.rs-head{display:flex;align-items:center;gap:12px;padding:18px 28px 14px;border-bottom:1px solid var(--border)}
.rs-num{display:inline-flex;align-items:center;justify-content:center;width:30px;height:30px;border-radius:8px;background:var(--ruby);color:#fff;font-size:13px;font-weight:700;flex-shrink:0}
.rs h2{font-size:19px;color:var(--ruby-d);font-weight:700;margin:0}
.rs h3{font-size:15px;color:var(--text);margin:18px 28px 8px;font-weight:600}
.rs h4{font-size:13.5px;color:var(--ruby);margin:10px 0 4px;font-weight:600}
.expl{background:var(--ruby-pale);border-left:3px solid var(--ruby-l);padding:10px 14px;border-radius:0 8px 8px 0;font-size:13.5px;color:var(--text-l);line-height:1.5;margin:14px 28px}
.expl strong{color:var(--ruby-d)}
.cg{display:flex;flex-wrap:wrap;gap:10px;margin:14px 28px;justify-content:center}
.cd{flex:1 1 190px;max-width:240px;background:var(--ruby-pale);border-radius:8px;padding:14px 16px;text-align:center;border:1px solid var(--border);transition:border-color .15s}
.cd:hover{border-color:var(--ruby-l)}
.cd.hl{background:var(--ruby);border-color:var(--ruby)}
.cd.hl .cd-l{color:rgba(255,255,255,.7)}
.cd.hl .cd-v{color:#fff}
.cd-l{font-size:10.5px;font-weight:600;text-transform:uppercase;letter-spacing:.5px;color:var(--text-l);margin-bottom:3px}
.cd-v{font-size:18px;font-weight:700;color:var(--ruby-d);overflow-wrap:break-word;word-break:break-word;line-height:1.3}
.cd-v.sm{font-size:14px}
.cd-v.pills{font-size:0;display:flex;flex-wrap:wrap;justify-content:center;gap:4px}
.cd-pill{display:inline-block;font-size:11.5px;font-weight:600;color:var(--ruby-d);background:var(--card);border:1px solid var(--border);padding:2px 8px;border-radius:6px;white-space:nowrap}
.tags{display:flex;flex-wrap:wrap;gap:6px;margin:8px 28px 14px}
.tag{background:var(--ruby);color:#fff;padding:4px 14px;border-radius:14px;font-size:12.5px;font-weight:500}
.tag.champ{background:var(--gold)}
.tag.step{background:var(--ruby-pale);color:var(--ruby-d);border:1px solid var(--border)}
.dt{width:calc(100% - 56px);border-collapse:collapse;font-size:13.5px;margin:8px 28px 14px;border-radius:8px;overflow:hidden}
.dt thead th{background:var(--ruby-d);color:#fff;padding:10px 14px;text-align:left;font-size:12px;font-weight:600;letter-spacing:.3px}
.dt thead th:first-child{border-radius:8px 0 0 0}.dt thead th:last-child{border-radius:0 8px 0 0}
.dt td{padding:8px 14px;border-bottom:1px solid var(--border)}
.dt tbody tr:last-child td{border-bottom:none}
.dt tbody tr:nth-child(even) td{background:var(--ruby-pale)}
.dt code{font-size:12px;font-family:var(--mono);background:var(--code-bg);padding:1px 6px;border-radius:4px;word-break:break-all}
.dt .na{color:var(--text-f)}
.champ-row td{background:var(--ruby-pale) !important;font-weight:600}
.badge-c{background:var(--ruby);color:#fff;font-size:10px;padding:2px 8px;border-radius:8px;margin-left:6px;font-weight:700}
.badge-ref{background:#eef2f7;color:#3b556e;font-size:10px;padding:2px 8px;border-radius:8px;margin-left:6px;font-weight:700}
.champ-callout{background:var(--card);border-radius:var(--r);padding:0;margin-bottom:20px;box-shadow:var(--sh);overflow:hidden;border-left:4px solid var(--gold)}
.champ-callout-inner{padding:18px 24px;display:flex;align-items:center;gap:20px;flex-wrap:wrap}
.champ-callout-label{font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:1px;color:var(--gold-text);background:rgba(212,168,83,0.12);padding:3px 10px;border-radius:6px}
.champ-callout-name{font-size:22px;font-weight:700;color:var(--ruby-d)}
.champ-callout-score{font-size:15px;font-weight:600;color:var(--text);font-family:var(--mono)}
.champ-diff{font-size:12.5px;color:var(--green);font-weight:600;margin-left:auto}
.best-val{background:rgba(26,127,55,0.08)!important;font-weight:700;color:var(--green)!important}
.best-marker-legend{display:inline-block;background:rgba(26,127,55,0.08);color:var(--green);padding:1px 6px;border-radius:4px;font-size:12px;font-weight:600}
.sel-met{background:var(--ruby)!important;position:relative}
.rank-bars{margin:10px 28px 14px;display:flex;flex-direction:column;gap:6px}
.rank-bar{display:flex;align-items:center;gap:10px;font-size:13px}
.rank-bar.champ{font-weight:700}
.rank-pos{width:28px;text-align:center;font-size:15px;flex-shrink:0}
.rank-name{width:160px;flex-shrink:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.rank-track{flex:1;height:10px;background:var(--ruby-pale);border-radius:5px;overflow:hidden}
.rank-fill{height:100%;background:linear-gradient(90deg,var(--ruby),var(--ruby-l));border-radius:5px}
.rank-bar.champ .rank-fill{background:linear-gradient(90deg,var(--gold),#e8c36a)}
.rank-val{font-family:var(--mono);font-size:12.5px;color:var(--text-l);width:65px;text-align:right;flex-shrink:0}
.tbl-scroll{overflow-x:auto;margin:8px 28px 14px;-webkit-overflow-scrolling:touch}
.tbl-scroll .dt{width:100%;margin:0;overflow:visible}
.bar-bg{display:inline-block;width:120px;height:8px;background:var(--ruby-pale);border-radius:4px;vertical-align:middle;margin-right:8px}
.bar-fill{height:100%;background:linear-gradient(90deg,var(--ruby),var(--ruby-l));border-radius:4px}
.bar-pct{font-size:12px;color:var(--text-l);font-family:var(--mono)}
.plot-grid{display:flex;flex-wrap:wrap;gap:14px;margin:14px 28px;justify-content:center}
.plot-card{flex:1 1 380px;max-width:560px;background:var(--ruby-bg);border:1px solid var(--border);border-radius:var(--r);padding:16px;transition:box-shadow .2s}
.plot-card:hover{box-shadow:var(--sh-lg)}
.plot-card img{max-width:100%;height:auto;border-radius:6px;margin-top:6px;display:block;cursor:pointer;transition:opacity .15s}
.plot-card img:hover{opacity:.85}
.lightbox{display:none;position:fixed;inset:0;z-index:200;background:rgba(0,0,0,.82);backdrop-filter:blur(6px);align-items:center;justify-content:center;padding:24px;overflow:hidden}
.lightbox.show{display:flex}
.lightbox .lb-wrap{position:relative;cursor:grab;touch-action:none;transition:transform .15s ease-out}
.lightbox .lb-wrap.dragging{cursor:grabbing;transition:none}
.lightbox .lb-wrap.zoomed{cursor:grab}
.lightbox img{max-width:92vw;max-height:88vh;border-radius:12px;box-shadow:0 8px 48px rgba(0,0,0,.5);object-fit:contain;pointer-events:none;user-select:none}
.lightbox .lb-title{position:fixed;top:16px;left:50%;transform:translateX(-50%);color:rgba(255,255,255,.85);font-size:14px;font-weight:600;background:rgba(0,0,0,.5);padding:6px 18px;border-radius:20px;pointer-events:none}
.lightbox .lb-close{position:fixed;top:16px;right:20px;color:#fff;font-size:28px;cursor:pointer;background:rgba(255,255,255,.12);width:40px;height:40px;border-radius:20px;display:flex;align-items:center;justify-content:center;border:none;font-family:inherit;transition:background .15s;z-index:210}
.lightbox .lb-close:hover{background:rgba(255,255,255,.25)}
.lightbox .lb-hint{position:fixed;bottom:20px;left:50%;transform:translateX(-50%);color:rgba(255,255,255,.5);font-size:12px;pointer-events:none}
.plot-expl{font-size:12.5px;color:var(--text-l);font-style:italic;line-height:1.4}
.detail-box{margin:12px 28px;border:1px solid var(--border);border-radius:8px;overflow:hidden}
.detail-box summary{padding:10px 16px;cursor:pointer;font-size:13.5px;font-weight:600;color:var(--ruby-d);background:var(--ruby-pale);user-select:none}
.detail-box summary:hover{color:var(--ruby)}
.detail-content{padding:14px 16px;font-size:13.5px;line-height:1.6}
.detail-content dl{display:grid;grid-template-columns:auto 1fr;gap:4px 12px}
.detail-content dt{font-weight:600}.detail-content dd{color:var(--text-l);margin:0}
.footer{text-align:center;color:var(--text-f);font-size:12px;margin-top:40px;padding:20px}
.back-top{position:fixed;bottom:24px;right:24px;width:40px;height:40px;border-radius:20px;background:var(--ruby);color:#fff;border:none;cursor:pointer;font-size:18px;box-shadow:0 2px 12px rgba(107,13,21,.3);opacity:0;transition:opacity .2s;z-index:50}
.back-top.vis{opacity:1}
:focus-visible{outline:2px solid var(--ruby);outline-offset:2px;border-radius:4px}
.sidebar a:focus-visible{outline-offset:-2px}
@media(max-width:900px){.sidebar{display:none}.main{padding:20px 16px}.topbar{padding:0 16px}.topbar .sub{display:none}.plot-grid{margin:14px 16px}.plot-card{flex:1 1 100%;max-width:none}.cg{margin:14px 16px}.cd{flex:1 1 calc(50% - 5px);max-width:none}.tags{margin:8px 16px}.expl{margin:14px 16px}.dt{width:calc(100% - 32px);margin:8px 16px}.rs h3{margin:18px 16px 8px}.detail-box{margin:12px 16px}.tbl-scroll{margin:8px 16px}}
@media print{.topbar,.sidebar,.back-top{display:none!important}.layout{display:block;margin-top:0}.main{max-width:100%;padding:0}.rs{break-inside:avoid;box-shadow:none;border:1px solid #ddd;margin-bottom:12px}.summary-bar{background:var(--ruby-pale)!important;color:var(--text)!important;-webkit-print-color-adjust:exact;print-color-adjust:exact}.si{color:var(--text)!important}.si strong{color:var(--ruby-d)!important}.plot-card{break-inside:avoid}.plot-card img{max-height:300px;object-fit:contain}.tbl-scroll{break-inside:avoid}.dt{break-inside:avoid}.cg{break-inside:avoid}.rank-bars{break-inside:avoid}body{background:#fff}@page{margin:1.5cm}}
</style>
</head>
<body>
<div class="topbar"><svg class="topbar-logo" xmlns="http://www.w3.org/2000/svg" viewBox="50 -5 120 125" width="34" height="34"><polygon points="110,0 148,16 162,56 148,96 110,112 72,96 58,56 72,16" fill="rgba(255,255,255,0.08)" stroke="rgba(255,255,255,0.7)" stroke-width="2"/><circle cx="88" cy="56" r="5" fill="rgba(255,255,255,0.65)"/><line x1="93" y1="51" x2="136" y2="26" stroke="rgba(255,255,255,0.85)" stroke-width="2.2"/><polygon points="139,22 134,29 144,29" fill="rgba(255,255,255,0.85)"/><line x1="93" y1="61" x2="136" y2="86" stroke="rgba(255,255,255,0.4)" stroke-width="1.6" stroke-dasharray="5 3"/><polygon points="139,90 134,83 144,83" fill="rgba(255,255,255,0.4)"/></svg><h1>rubin</h1><span class="sub"><strong style="font-size:15px;letter-spacing:.3px">{{EXPERIMENT}}</strong> &bull; Champion: <strong>{{CHAMPION}}</strong> &bull; {{TIMESTAMP}}</span></div>
<div class="layout">
<nav class="sidebar">
{{NAV}}
</nav>
<main class="main">
{{BODY}}
<div class="footer"><svg xmlns="http://www.w3.org/2000/svg" viewBox="50 -5 120 125" width="20" height="20" style="vertical-align:middle;margin-right:6px;opacity:0.5"><polygon points="110,0 148,16 162,56 148,96 110,112 72,96 58,56 72,16" fill="rgba(155,17,30,0.08)" stroke="#9B111E" stroke-width="2"/><circle cx="88" cy="56" r="5" fill="#9B111E"/><line x1="93" y1="51" x2="136" y2="26" stroke="#9B111E" stroke-width="2.2"/><polygon points="139,22 134,29 144,29" fill="#9B111E"/><line x1="93" y1="61" x2="136" y2="86" stroke="#c4343f" stroke-width="1.6" stroke-dasharray="5 3"/><polygon points="139,90 134,83 144,83" fill="#c4343f"/></svg>rubin – Causal ML Framework &bull; Report generiert am {{TIMESTAMP}}</div>
</main>
</div>
<button class="back-top" id="bt" onclick="window.scrollTo({top:0,behavior:'smooth'})" aria-label="Nach oben scrollen">↑</button>
<div class="lightbox" id="lb"><button class="lb-close" onclick="lbClose()" aria-label="Lightbox schließen">&times;</button><div class="lb-title" id="lb-title"></div><div class="lb-wrap" id="lb-wrap"><img id="lb-img" src="" alt="Vergrößertes Plot-Bild"></div><div class="lb-hint" id="lb-hint">Scrollen zum Zoomen · Doppelklick zum Zurücksetzen</div></div>
<script>
const lnk=document.querySelectorAll('.sidebar a'),secs=[];
lnk.forEach(a=>{const el=document.getElementById(a.dataset.section);if(el)secs.push({el,a})});
function upd(){let c=secs[0];for(const s of secs){if(s.el.getBoundingClientRect().top<=120)c=s}lnk.forEach(a=>a.classList.remove('active'));if(c)c.a.classList.add('active');document.getElementById('bt').classList.toggle('vis',window.scrollY>400)}
window.addEventListener('scroll',upd,{passive:true});upd();
document.querySelectorAll('.plot-card img').forEach(img=>{img.addEventListener('click',e=>{e.stopPropagation();const lb=document.getElementById('lb');document.getElementById('lb-img').src=img.src;const t=img.closest('.plot-card')?.querySelector('h4');document.getElementById('lb-title').textContent=t?t.textContent:'';lbReset();lb.classList.add('show')})});
// Lightbox zoom/pan
(function(){
const lb=document.getElementById('lb'),wrap=document.getElementById('lb-wrap'),hint=document.getElementById('lb-hint');
let scale=1,tx=0,ty=0,dragging=false,sx=0,sy=0,stx=0,sty=0;
function apply(){wrap.style.transform=`translate(${tx}px,${ty}px) scale(${scale})`;wrap.classList.toggle('zoomed',scale>1.05);if(scale>1.05)hint.style.opacity='0';else hint.style.opacity='1';}
window.lbReset=function(){scale=1;tx=0;ty=0;apply();};
window.lbClose=function(){lb.classList.remove('show');lbReset();};
lb.addEventListener('click',function(e){if(e.target===lb&&scale<=1.05)lbClose();});
wrap.addEventListener('wheel',function(e){e.preventDefault();const d=e.deltaY>0?0.85:1.18;const ns=Math.max(0.5,Math.min(scale*d,8));const r=e.getBoundingClientRect?null:null;const rect=wrap.getBoundingClientRect();const ox=e.clientX-rect.left-rect.width/2;const oy=e.clientY-rect.top-rect.height/2;tx=tx-(ox*(ns/scale-1));ty=ty-(oy*(ns/scale-1));scale=ns;apply();},{passive:false});
wrap.addEventListener('mousedown',function(e){if(scale<=1.05)return;dragging=true;sx=e.clientX;sy=e.clientY;stx=tx;sty=ty;wrap.classList.add('dragging');e.preventDefault();});
window.addEventListener('mousemove',function(e){if(!dragging)return;tx=stx+(e.clientX-sx);ty=sty+(e.clientY-sy);apply();});
window.addEventListener('mouseup',function(){if(dragging){dragging=false;wrap.classList.remove('dragging');}});
wrap.addEventListener('dblclick',function(e){e.stopPropagation();if(scale>1.05){lbReset();}else{scale=2.5;const rect=wrap.getBoundingClientRect();tx=-(e.clientX-rect.left-rect.width/2)*1.5;ty=-(e.clientY-rect.top-rect.height/2)*1.5;apply();}});
document.addEventListener('keydown',function(e){if(e.key==='Escape'&&lb.classList.contains('show'))lbClose();});
})();
document.addEventListener('keydown',e=>{if(e.key==='Escape')document.getElementById('lb').classList.remove('show')});
</script>
</body>
</html>"""
