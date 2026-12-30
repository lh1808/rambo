"""Datengrundlage im Report: ALLE Quelldateien werden angezeigt (vorher
Kürzung auf 5 + Zähler), jede mit ihrer Rolle je Evaluationstyp:
Training / Training + Evaluation (TMES: eval_file_index-Dateien trainieren
in den übrigen Folds mit) / Evaluation (external: separates Eval-File).
Bei validate_on: external wird eine gesetzte Maske ignoriert — wie in der
Pipeline."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_report_golden import _fixture_collector  # noqa: E402

from rubin.reporting.html_report import generate_html_report  # noqa: E402

FILES = [f"batch_{i:02d}.parquet" for i in range(12)]


def _html(tmp_path, *, eval_file_index=None, eval_files=(), validate_on="cv"):
    c = _fixture_collector()
    c.config_summary["validate_on"] = validate_on
    c.dataprep_info["data_files"] = list(FILES)
    c.dataprep_info["eval_files"] = list(eval_files)
    c.dataprep_info["eval_file_index"] = eval_file_index
    out = tmp_path / "r.html"
    generate_html_report(c, str(out))
    return out.read_text(encoding="utf-8")


def _badges(html):
    sec = html[html.index("Quelldateien nach Rolle"):]
    rows = re.findall(r'>([^<>]+\.parquet)</span>.*?>(Training \+ Evaluation|Evaluation|Training)</span>', sec)
    return dict(rows)


class TestExcludeTile:
    def test_tile_prefers_applied_over_wishlist(self, tmp_path):
        from test_report_golden import _fixture_collector
        from rubin.reporting.html_report import generate_html_report
        c = _fixture_collector()
        c.dataprep_info["exclude_features"] = ["BEITRAG", "GIBTSNICHT"]
        c.dataprep_info["exclude_features_applied"] = ["BEITRAG"]
        out = tmp_path / "r.html"
        generate_html_report(c, str(out))
        html = out.read_text(encoding="utf-8")
        assert "Use-Case-Ausschlüsse" in html and "1: BEITRAG" in html
        assert "GIBTSNICHT" not in html   # Tippfehler nie als Ausschluss angezeigt


class TestDataFileRoles:
    def test_all_files_shown_no_truncation(self, tmp_path):
        html = _html(tmp_path)
        for f in FILES:
            assert f in html          # alle 12 sichtbar
        assert not re.search(r"\(\+\d+\)", html)  # kein Abschneide-Zähler (+N) mehr
        assert "12 Datei(en) — 12 Training + Evaluation" in html

    def test_tmes_marks_masked_files_as_evaluation(self, tmp_path):
        # Neue Semantik: TMES-Eval-Dateien tragen "Evaluation" (konsistent zur
        # Qini-je-Quelldatei-Sektion); die Legende erklärt die OOF-Feinheit.
        html = _html(tmp_path, eval_file_index=[10, 11])
        roles = _badges(html)
        assert roles["batch_10.parquet"] == "Evaluation"
        assert roles["batch_11.parquet"] == "Evaluation"
        assert all(roles[f] == "Training" for f in FILES[:10])
        assert "10 Training, 2 Evaluation" in html
        assert "NUR auf diesen Dateien" in html  # Legende

    def test_scalar_index_and_external_eval_files(self, tmp_path):
        html = _html(tmp_path, eval_file_index=3, validate_on="cv")
        assert _badges(html)["batch_03.parquet"] == "Evaluation"
        html = _html(tmp_path, eval_files=["holdout_2025.parquet"], validate_on="external")
        roles = _badges(html)
        assert roles["holdout_2025.parquet"] == "Evaluation"
        assert all(roles[f] == "Training" for f in FILES)
        assert "12 Training, 1 Evaluation" in html

    def test_external_ignores_stale_mask_index(self, tmp_path):
        # Pipeline-Verhalten gespiegelt: external ignoriert eine gesetzte Maske
        html = _html(tmp_path, eval_file_index=[5], eval_files=["h.parquet"], validate_on="external")
        assert _badges(html)["batch_05.parquet"] == "Training"
        assert "12 Training, 1 Evaluation" in html



class TestPerFileQini:
    """Je-Datei-Qini (Diagnose gepoolter Experimente): Metrik-Helper und
    Report-Tabelle. Hintergrund: Gepoolte Qini kann Schein-Uplift belohnen,
    der nur Datei-Zugehörigkeit erkennt — die Aufschlüsselung macht das sichtbar."""

    def test_rows_per_file_plus_total_and_min_arm(self):
        import numpy as np
        from rubin.evaluation.uplift_metrics import per_file_qini_rows
        rng = np.random.default_rng(0)
        n = 400
        fs = np.array(["a.parquet"] * 300 + ["b.parquet"] * 100)
        t = (rng.random(n) > 0.5).astype(int)
        y = (rng.random(n) < 0.1 + 0.05 * t).astype(float)
        score = rng.normal(size=n)
        rows = per_file_qini_rows(y, t, score, fs, min_arm=60)
        assert [r["file"] for r in rows] == ["a.parquet", "b.parquet", "GESAMT"]
        assert rows[0]["qini"] is not None            # 300 Zeilen → beide Arme > 60
        assert rows[1]["qini"] is None                # 100 Zeilen → Arm < 60 → Platzhalter
        assert rows[2]["n"] == n and rows[2]["qini"] is not None
        assert abs(rows[2]["treat_rate"] - t.mean()) < 1e-9

    def test_report_renders_table(self, tmp_path):
        from rubin.reporting.html_report import ReportCollector, generate_html_report
        c = ReportCollector()
        c.per_file_qini = [
            {"file": "f<1>.parquet", "n": 100, "treat_rate": 0.5,
             "y_rate_t": 0.1, "y_rate_c": 0.08, "qini": 0.01},
            {"file": "GESAMT", "n": 100, "treat_rate": 0.5,
             "y_rate_t": 0.1, "y_rate_c": 0.08, "qini": None},
        ]
        out = tmp_path / "r.html"
        generate_html_report(c, str(out))
        h = out.read_text(encoding="utf-8")
        assert "Qini je Quelldatei" in h and "f&lt;1&gt;.parquet" in h and ">0.0100<" in h   # Stellenzahl folgt der Größe der Werte
        # Position: Vertiefung des Modellvergleichs — NACH der Datengrundlage
        # (Regression gegen Zurückrutschen an den Report-Anfang)
        assert h.find('id="data"') < h.find('id="per_file_qini"')
        # CV-Fall: keine TMES-Rollen-Artefakte
        assert "GESAMT (Evaluation)" not in h and ">Training</span>" not in h

    def test_report_renders_historical_column_and_all_models_details(self, tmp_path):
        from rubin.reporting.html_report import ReportCollector, generate_html_report
        c = ReportCollector()
        c.per_file_qini = [
            {"file": "a.parquet", "n": 100, "treat_rate": 0.5,
             "y_rate_t": 0.1, "y_rate_c": 0.08, "qini": 0.05},
            {"file": "GESAMT", "n": 100, "treat_rate": 0.5,
             "y_rate_t": 0.1, "y_rate_c": 0.08, "qini": 0.05},
        ]
        c.per_file_qini_champion = "NonParamDML"
        c.per_file_qini_hist_name = "AFF"
        c.per_file_qini_models = {
            "NonParamDML": {"a.parquet": 0.05, "GESAMT": 0.05},
            "SLearner": {"a.parquet": 0.02, "GESAMT": None},
            "AFF": {"a.parquet": 0.04, "GESAMT": 0.03},
        }
        out = tmp_path / "r2.html"
        generate_html_report(c, str(out))
        h = out.read_text(encoding="utf-8")
        assert "Qini NonParamDML" in h and "Qini AFF" in h
        # Bedienungs-Elemente: Kernaussage-Banner, Sortier-Attribute, fixierte GESAMT-Zeile
        assert "schl\u00e4gt AFF auf" in h and "pfq-s" in h and "pfq-total" in h
        # v3: mittleres Delta im Banner, Uplift-Spalte, GESAMT-Konsistenz-Fußnote
        assert "\u00d8 \u0394 Qini" in h and "Uplift beob. (pp)" in h
        assert "identische Rechnung, identische Datenbasis" in h
        assert "alle Modelle" in h and "SLearner" in h and ">0.0400<" in h


class TestPerFileQiniTmes:
    def test_tmes_mask_aligns_file_source_to_eval_files(self, tmp_path):
        """TMES: Eval-Arrays sind das Masken-Subset — die volle file_source-
        Zuordnung wird auf die Maske ausgerichtet; die Tabelle zeigt die
        EVAL-Dateien (realer Vorfall: Sektion fehlte bei TMES-Läufen komplett,
        weil der Längen-Check konservativ übersprang)."""
        import numpy as np
        import pandas as pd
        import logging
        from types import SimpleNamespace
        from rubin.pipelines.analysis_pipeline import AnalysisPipeline
        rng = np.random.default_rng(1)
        n_full, n_eval = 300, 120
        fs_full = np.array(["train_a.parquet"] * 180 + ["eval_b.parquet"] * 60 + ["eval_c.parquet"] * 60)
        mask = np.zeros(n_full, dtype=bool)
        mask[180:] = True
        pd.DataFrame({"file_source": fs_full}).to_parquet(tmp_path / "file_source.parquet")
        y = (rng.random(n_eval) < 0.1).astype(float)
        t = (rng.random(n_eval) > 0.5).astype(int)
        fake = SimpleNamespace(
            _logger=logging.getLogger("t"),
            _eval_scores_ctx={"Champ": (y, t, rng.normal(size=n_eval))},
            _eval_scores_mask=mask,
        )
        cfg = SimpleNamespace(data_files=SimpleNamespace(x_file=str(tmp_path / "X.parquet")),
                              historical_score=SimpleNamespace(name=None))
        fake._eval_scores_ctx_full = {}
        res = AnalysisPipeline._compute_per_file_qini(fake, cfg, "Champ")
        assert [r["file"] for r in res["rows"]] == ["eval_b.parquet", "eval_c.parquet", "GESAMT"]
        assert all(r["role"] == "Evaluation" for r in res["rows"])
        assert res["rows"][2]["n"] == n_eval
        # Konsistenz-Anker: GESAMT-Qini der Sektion == direkter Qini auf (y,t,score)
        from rubin.evaluation.uplift_metrics import qini_coefficient, uplift_curve
        y2, t2, s2 = fake._eval_scores_ctx["Champ"]
        expected = float(qini_coefficient(uplift_curve(y=y2, t=t2, score=s2)))
        assert abs(res["rows"][2]["qini"] - expected) < 1e-12

    def test_tmes_includes_train_only_files_with_role(self, tmp_path):
        """Train-only-Dateien erscheinen mit Rolle "Training" (Qini auf ihren
        leakage-freien OOF-Zeilen); Eval-Dateien und GESAMT bleiben Eval-basiert."""
        import numpy as np
        import pandas as pd
        import logging
        from types import SimpleNamespace
        from rubin.pipelines.analysis_pipeline import AnalysisPipeline
        rng = np.random.default_rng(1)
        n_full = 300
        fs_full = np.array(["train_a.parquet"] * 180 + ["eval_b.parquet"] * 120)
        mask = np.zeros(n_full, dtype=bool)
        mask[180:] = True
        pd.DataFrame({"file_source": fs_full}).to_parquet(tmp_path / "file_source.parquet")
        y = (rng.random(n_full) < 0.1).astype(float)
        t = (rng.random(n_full) > 0.5).astype(int)
        sc = rng.normal(size=n_full)
        fake = SimpleNamespace(
            _logger=logging.getLogger("t"),
            _eval_scores_ctx={"Champ": (y[mask], t[mask], sc[mask])},
            _eval_scores_ctx_full={"Champ": (y, t, sc)},
            _eval_scores_mask=mask,
        )
        cfg = SimpleNamespace(data_files=SimpleNamespace(x_file=str(tmp_path / "X.parquet")),
                              historical_score=SimpleNamespace(name=None),
                              data_processing=SimpleNamespace(validate_on="cross"))
        res = AnalysisPipeline._compute_per_file_qini(fake, cfg, "Champ")
        assert [(r["file"], r["role"]) for r in res["rows"]] == [
            ("eval_b.parquet", "Evaluation"), ("train_a.parquet", "Training"), ("GESAMT", "Evaluation")]
        from rubin.evaluation.uplift_metrics import qini_coefficient, uplift_curve
        exp = float(qini_coefficient(uplift_curve(y=y[~mask], t=t[~mask], score=sc[~mask])))
        tr = [r for r in res["rows"] if r["role"] == "Training"][0]
        assert abs(tr["qini"] - exp) < 1e-12 and tr["n"] == 180

    def test_external_guard_disables_section(self, tmp_path):
        import numpy as np
        import pandas as pd
        import logging
        from types import SimpleNamespace
        from rubin.pipelines.analysis_pipeline import AnalysisPipeline
        pd.DataFrame({"file_source": ["a"] * 5 + ["b"] * 5}).to_parquet(tmp_path / "file_source.parquet")
        fake = SimpleNamespace(_logger=logging.getLogger("t"),
                               _eval_scores_ctx={"C": (np.zeros(10), np.zeros(10, int), np.zeros(10))},
                               _eval_scores_mask=None)
        cfg = SimpleNamespace(data_files=SimpleNamespace(x_file=str(tmp_path / "X.parquet")),
                              historical_score=SimpleNamespace(name=None),
                              data_processing=SimpleNamespace(validate_on="external"))
        assert AnalysisPipeline._compute_per_file_qini(fake, cfg, "C") == {}


class TestHistoricalScoreColumnFallback:
    """Realer Vorfall: Der historische Vergleich fehlte "häufig" im Report.
    Wurzel: historical_score.column zeigte auf den Original-Spaltennamen der
    Rohdaten, DataPrep schreibt S.parquet aber immer mit Spalte "S" — der
    Score wurde mit bloßer Log-Warnung ignoriert, und mit ihm verschwanden
    ALLE Anzeigen (Modellvergleichs-Zeile, Heterogenitäts-Vergleich,
    Qini-je-Datei-Spalte), da alle an eval_summary[hist_name] hängen."""

    def test_exact_column_wins(self):
        import logging
        import pandas as pd
        from rubin.pipelines.analysis_pipeline import AnalysisPipeline
        df = pd.DataFrame({"S": [1.0], "OTHER": [2.0]})
        assert AnalysisPipeline._pick_score_column(df, "S", logging.getLogger("t")) == "S"

    def test_single_column_fallback_rescues_wrong_name(self):
        import logging
        import pandas as pd
        from rubin.pipelines.analysis_pipeline import AnalysisPipeline
        df = pd.DataFrame({"S": [1.0, 2.0]})
        assert AnalysisPipeline._pick_score_column(df, "AFFINITAET", logging.getLogger("t")) == "S"

    def test_ambiguous_multi_column_still_ignored(self):
        import logging
        import pandas as pd
        from rubin.pipelines.analysis_pipeline import AnalysisPipeline
        df = pd.DataFrame({"A": [1.0], "B": [2.0]})
        assert AnalysisPipeline._pick_score_column(df, "AFFINITAET", logging.getLogger("t")) is None


class TestModelVsHistQiniDecoupled:
    """Realer Vorfall: Der "Modell vs. historischer Score"-Qini-Plot erschien
    nur beim SurrogateTree. Wurzel: Der Je-Modell-Loop hing im selben try wie
    die DRTester-Bundle-Erzeugung des historischen Scores — ein bundle_h-Fehler
    riss alle Modell-Vergleichsplots mit (der Surrogate-Block ist eigenständig
    und überlebte). Jetzt: eigene Methode, eigener try je Modell."""

    def _mk(self, n=300, seed=0):
        import numpy as np
        import pandas as pd
        rng = np.random.default_rng(seed)
        y = (rng.random(n) < 0.12).astype(float)
        t = (rng.random(n) > 0.5).astype(int)
        preds = {
            "NonParamDML": pd.DataFrame({"Y": y, "T": t, "Predictions_NonParamDML": rng.normal(size=n)}),
            "Kaputt": pd.DataFrame({"Y": y, "T": t, "Predictions_Kaputt": [float("nan")] * n}),
        }
        return preds, rng.normal(size=n)

    def test_each_model_gets_plot_and_broken_model_is_isolated(self):
        import logging
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        import matplotlib
        matplotlib.use("Agg")
        from rubin.pipelines.analysis_pipeline import AnalysisPipeline
        from rubin.reporting.html_report import ReportCollector
        preds, hist = self._mk()
        fake = SimpleNamespace(_logger=logging.getLogger("t"), _report=ReportCollector())
        AnalysisPipeline._plot_models_vs_hist_qini(fake, preds, hist, "AFF", None, MagicMock())
        assert "qini_vs_AFF" in fake._report.model_plots.get("NonParamDML", {})

    def test_tmes_mask_path_renders(self):
        import numpy as np
        import logging
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        import matplotlib
        matplotlib.use("Agg")
        from rubin.pipelines.analysis_pipeline import AnalysisPipeline
        from rubin.reporting.html_report import ReportCollector
        preds, hist = self._mk()
        mask = np.zeros(300, dtype=bool)
        mask[:180] = True
        fake = SimpleNamespace(_logger=logging.getLogger("t"), _report=ReportCollector())
        AnalysisPipeline._plot_models_vs_hist_qini(fake, preds, hist[mask], "AFF", mask, MagicMock())
        assert "qini_vs_AFF" in fake._report.model_plots.get("NonParamDML", {})


class TestHistUpliftBasics:
    """Realer Vorfall: Der historische Score hatte im Report gar keine
    Analyseplots. Standard-Uplift-Plots (Qini-Kurve, Percentile, bei RCT
    Treatment-Balance) hingen für den hist-Score komplett am fehleranfälligen
    DRTester-Bundle — jetzt eigene, bundle-unabhängige Erzeugung mit eigenem
    Fehler-Scope (analog Phase 3 der Modelle)."""

    def test_hist_gets_full_plot_card_rct_gating(self):
        import numpy as np
        import logging
        import matplotlib
        matplotlib.use("Agg")
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from rubin.pipelines.analysis_pipeline import AnalysisPipeline
        from rubin.reporting.html_report import ReportCollector
        rng = np.random.default_rng(0)
        n = 300
        y = (rng.random(n) < 0.12).astype(float)
        t = (rng.random(n) > 0.5).astype(int)
        hist = rng.integers(1, 11, n).astype(float)
        for is_rct in (True, False):
            fake = SimpleNamespace(_logger=logging.getLogger("t"), _report=ReportCollector())
            AnalysisPipeline._plot_hist_uplift_basics(fake, "AFF", hist, y, t, is_rct, MagicMock())
            keys = fake._report.model_plots.get("AFF", {})
            assert "uplift_qini" in keys and "uplift_percentile" in keys
            assert ("treatment_balance" in keys) == is_rct
