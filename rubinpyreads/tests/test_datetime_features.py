"""Datetime-Features: Extraktion aus Datums-/Zeitspalten mit Rollentrennung.

Kernzusagen:
- production → nur EREIGNIS-INTRINSISCHE Ableitungen (_MONTH, _DAY_OF_WEEK,
  _IS_WEEKEND, _HOUR_OF_DAY bei Uhrzeiten) werden zwingend Modell-Features —
  auch bei expliziter features-Liste. Dauer-/Anker-Features gibt es bewusst
  nicht (auf Nutzerentscheid entfernt: Prozess ist Besuchs-zentriert).
- analysis → _YEAR/_QUARTER/_MONTH/_YEAR_MONTH landen in
  analysis_columns.parquet neben X/Y/T, nie in X; die Analyse löst
  benchmark_segments daraus auf.
- Rohe Zeitspalten werden IMMER verworfen; ohne Haken bleibt alles wie heute.
- External-Eval nutzt exakt den Train-Plan (identische Spalten).
"""
import logging

import numpy as np
import pandas as pd
import pytest
import yaml

from rubin.pipelines.data_prep_pipeline import DataPrepPipeline
from rubin.settings import DataPrepConfig


def _run(tmp_path, sub, *, dp_extra=None, n=120, parquet=True, with_time=True,
         eval_file=False, extra_cols=None):
    tmp = tmp_path / sub
    tmp.mkdir()
    ids = np.arange(n)
    base = pd.Timestamp("2026-10-01")
    ts = base + pd.to_timedelta(ids % 40, unit="D") + (
        pd.to_timedelta((ids % 5) * 5, unit="h") if with_time else pd.Timedelta(0))
    train = pd.DataFrame({"BESUCH_TS": ts, "ALTER": 30 + (ids % 40),
                          "T": (ids % 2), "Y": ((ids // 2) % 2)})
    if extra_cols:
        for k, v in extra_cols.items():
            train[k] = v
    fname = "f1.parquet" if parquet else "f1.csv"
    (train.to_parquet(tmp / fname) if parquet else train.to_csv(tmp / fname, index=False))
    dp_extra = dict(dp_extra or {})
    if eval_file:
        ev = train.iloc[:40].copy()
        ev.to_parquet(tmp / "ev.parquet")
        dp_extra["eval_data_path"] = [str(tmp / "ev.parquet")]
    outd = tmp / "out"
    outd.mkdir()
    cfg = {"mlflow": {"experiment_name": "t"},
           "constants": {"SEED": 7, "work_dir": str(tmp / "runs")},
           "data_files": {"x_file": str(outd / "X.parquet"),
                          "y_file": str(outd / "Y.parquet"),
                          "t_file": str(outd / "T.parquet")},
           "data_prep": {"data_path": [str(tmp / fname)],
                         "output_path": str(outd), "target": "Y", "treatment": "T",
                         "features": ["ALTER"],
                         "score_name": None, "log_to_mlflow": False}}
    cfg["data_prep"].update(dp_extra)
    p = tmp / "c.yml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    DataPrepPipeline.from_config_path(str(p)).run()
    return tmp, outd, train


class TestDatetimeSettings:
    def test_defaults(self):
        dp = DataPrepConfig(data_path=["x"], output_path="o")
        assert dp.datetime_features is False
        assert dp.datetime_production is None and dp.datetime_analysis is None
        assert dp.datetime_default_role == "analysis"


class TestDatetimeProduction:
    def test_production_derivations_become_features(self, tmp_path):
        """Explizite features-Liste kennt die Ableitungen nicht — sie landen
        trotzdem in X; die Rohspalte verschwindet; Werte stimmen."""
        _, outd, train = _run(tmp_path, "a", dp_extra={
            "datetime_features": True, "datetime_scoring_mode": "api",
            "datetime_production": ["BESUCH_TS"]})
        X = pd.read_parquet(outd / "X.parquet")
        for c in ["BESUCH_TS_MONTH", "BESUCH_TS_DAY_OF_WEEK",
                  "BESUCH_TS_IS_WEEKEND", "BESUCH_TS_HOUR_OF_DAY"]:
            assert c in X.columns, c
        assert "BESUCH_TS" not in X.columns
        exp_dow = (train["BESUCH_TS"].dt.dayofweek + 1).to_numpy()
        np.testing.assert_allclose(X["BESUCH_TS_DAY_OF_WEEK"].to_numpy(), exp_dow)

    def test_no_duration_or_anchor_features_exist(self, tmp_path):
        """Revert-Guard: Dauer-/Anker-Ableitungen wurden auf Nutzerentscheid
        entfernt — es darf keine *_DAYS_TO_ANCHOR-Spalte mehr entstehen."""
        _, outd, _ = _run(tmp_path, "b", dp_extra={
            "datetime_features": True, "datetime_scoring_mode": "api",
            "datetime_production": ["BESUCH_TS"]})
        X = pd.read_parquet(outd / "X.parquet")
        assert not any("ANCHOR" in c for c in X.columns)
        from rubin.settings import DataPrepConfig as _DPC
        assert "datetime_anchor" not in _DPC.model_fields

    def test_hour_only_when_time_component_exists(self, tmp_path):
        _, outd, _ = _run(tmp_path, "c", with_time=False, dp_extra={
            "datetime_features": True, "datetime_scoring_mode": "api",
            "datetime_production": ["BESUCH_TS"]})
        X = pd.read_parquet(outd / "X.parquet")
        assert "BESUCH_TS_HOUR_OF_DAY" not in X.columns
        assert "BESUCH_TS_DAY_OF_WEEK" in X.columns

    def test_string_dates_from_csv_are_parsed(self, tmp_path):
        _, outd, _ = _run(tmp_path, "d", parquet=False, with_time=False, dp_extra={
            "datetime_features": True, "datetime_scoring_mode": "api",
            "datetime_production": ["BESUCH_TS"]})
        X = pd.read_parquet(outd / "X.parquet")
        assert "BESUCH_TS_MONTH" in X.columns
        assert X["BESUCH_TS_MONTH"].notna().all()


class TestDatetimeAnalysis:
    def test_analysis_columns_sidecar_not_in_x(self, tmp_path):
        _, outd, train = _run(tmp_path, "e", dp_extra={
            "datetime_features": True, "datetime_analysis": ["BESUCH_TS"]})
        X = pd.read_parquet(outd / "X.parquet")
        assert not any(c.startswith("BESUCH_TS") for c in X.columns)
        ac = pd.read_parquet(outd / "analysis_columns.parquet")
        assert list(ac.columns) == ["BESUCH_TS_YEAR", "BESUCH_TS_QUARTER",
                                    "BESUCH_TS_MONTH", "BESUCH_TS_YEAR_MONTH"]
        assert len(ac) == len(X)
        assert set(ac["BESUCH_TS_YEAR_MONTH"].unique()) == {"2026-10", "2026-11"}

    def test_default_role_applies_to_unlisted_detected_column(self, tmp_path):
        """BESUCH_TS ist nirgends gelistet → default_role 'analysis' greift
        (Automatik-Modus ohne explizite features-Liste: alles Erkannte zählt)."""
        _, outd, _ = _run(tmp_path, "f", dp_extra={"features": None,
                                                   "datetime_features": True})
        X = pd.read_parquet(outd / "X.parquet")
        assert not any(c.startswith("BESUCH_TS") for c in X.columns)
        ac = pd.read_parquet(outd / "analysis_columns.parquet")
        assert "BESUCH_TS_YEAR" in ac.columns

    def test_drop_role_removes_column_entirely(self, tmp_path):
        _, outd, _ = _run(tmp_path, "g", dp_extra={
            "features": None,
            "datetime_features": True, "datetime_default_role": "drop"})
        X = pd.read_parquet(outd / "X.parquet")
        assert not any(c.startswith("BESUCH_TS") for c in X.columns)
        assert not (outd / "analysis_columns.parquet").exists()

    def test_fallback_feature_mode_excludes_analysis_cols(self, tmp_path):
        """Automatik-Modus (keine features-Liste): Analyse-Spalten bleiben
        trotzdem aus X draußen."""
        _, outd, _ = _run(tmp_path, "h", dp_extra={
            "features": None, "datetime_features": True,
            "datetime_analysis": ["BESUCH_TS"]})
        X = pd.read_parquet(outd / "X.parquet")
        assert not any(c.startswith("BESUCH_TS") for c in X.columns)
        assert "ALTER" in X.columns


class TestDatetimeGuards:
    def test_toggle_off_leaves_data_untouched(self, tmp_path):
        _, outd, _ = _run(tmp_path, "k")
        X = pd.read_parquet(outd / "X.parquet")
        assert list(X.columns) == ["ALTER"]
        assert not (outd / "analysis_columns.parquet").exists()

    def test_unparseable_listed_string_column_is_skipped(self, tmp_path, caplog):
        with caplog.at_level(logging.WARNING, logger="rubin.dataprep"):
            _, outd, _ = _run(tmp_path, "l", dp_extra={
                "datetime_features": True, "datetime_production": ["KAPUTT"]},
                extra_cols={"KAPUTT": ["abc"] * 120})
        assert any("übersprungen" in r.message for r in caplog.records)
        X = pd.read_parquet(outd / "X.parquet")
        assert "KAPUTT_MONTH" not in X.columns

    def test_config_copy_documents_extraction(self, tmp_path):
        _, outd, _ = _run(tmp_path, "m", dp_extra={
            "datetime_features": True, "datetime_scoring_mode": "api",
            "datetime_production": ["BESUCH_TS"]})
        cc = yaml.safe_load((outd / "dataprep_config.yml").read_text(encoding="utf-8"))
        info = cc["data_prep"].get("datetime_info")
        assert info and info["columns"] == {"BESUCH_TS": "production"}
        assert "BESUCH_TS_MONTH" in info["production_features"]
        assert info["dropped_raw"] == ["BESUCH_TS"]


class TestDatetimeEval:
    def test_external_eval_uses_train_plan(self, tmp_path):
        _, outd, _ = _run(tmp_path, "n", eval_file=True, dp_extra={
            "datetime_features": True, "datetime_scoring_mode": "api",
            "datetime_production": ["BESUCH_TS"]})
        X_eval = pd.read_parquet(outd / "X_eval.parquet")
        assert "BESUCH_TS_HOUR_OF_DAY" in X_eval.columns
        assert "BESUCH_TS" not in X_eval.columns

    def test_external_eval_analysis_sidecar(self, tmp_path):
        _, outd, _ = _run(tmp_path, "o", eval_file=True, dp_extra={
            "datetime_features": True, "datetime_analysis": ["BESUCH_TS"]})
        ace = pd.read_parquet(outd / "analysis_columns_eval.parquet")
        assert "BESUCH_TS_YEAR_MONTH" in ace.columns and len(ace) == 40


class TestDatetimeTimezone:
    def test_tz_aware_converted_to_berlin(self, tmp_path):
        """UTC-Timestamps: 23:00 UTC im Oktober = 01:00 Berlin (Sommerzeit)."""
        tmp = tmp_path / "tz"
        tmp.mkdir()
        ts = pd.to_datetime(["2026-10-01 23:00:00"] * 60).tz_localize("UTC")
        train = pd.DataFrame({"BESUCH_TS": ts, "ALTER": 30,
                              "T": [0, 1] * 30, "Y": [0, 1, 0, 1] * 15})
        train.to_parquet(tmp / "f1.parquet")
        outd = tmp / "out"
        outd.mkdir()
        cfg = {"mlflow": {"experiment_name": "t"},
               "constants": {"SEED": 7, "work_dir": str(tmp / "runs")},
               "data_files": {"x_file": str(outd / "X.parquet"),
                              "y_file": str(outd / "Y.parquet"),
                              "t_file": str(outd / "T.parquet")},
               "data_prep": {"data_path": [str(tmp / "f1.parquet")],
                             "output_path": str(outd), "target": "Y", "treatment": "T",
                             "features": ["ALTER"], "score_name": None,
                             "log_to_mlflow": False, "datetime_features": True,
                             "datetime_scoring_mode": "api",
                             "datetime_production": ["BESUCH_TS"]}}
        p = tmp / "c.yml"
        p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        DataPrepPipeline.from_config_path(str(p)).run()
        X = pd.read_parquet(outd / "X.parquet")
        assert (X["BESUCH_TS_HOUR_OF_DAY"] == 1.0).all()  # 23 UTC → 01 Berlin
        assert (X["BESUCH_TS_DAY_OF_WEEK"] == 5.0).all()  # Do 1.10. → Fr 2.10.


class TestAnalysisColumnsBenchmarkResolution:
    def test_seg_source_buffer_can_use_sidecar(self, tmp_path):
        """Die Analyse löst benchmark_segments-Spalten aus
        analysis_columns.parquet auf (reindex über den X-Index)."""
        _, outd, _ = _run(tmp_path, "p", dp_extra={
            "datetime_features": True, "datetime_analysis": ["BESUCH_TS"]})
        X = pd.read_parquet(outd / "X.parquet")
        ac = pd.read_parquet(outd / "analysis_columns.parquet")
        # df_frac-Simulation: Teilmenge der X-Zeilen, reindex muss ausrichten
        X_sub = X.sample(frac=0.5, random_state=1)
        aligned = ac.reindex(X_sub.index)
        assert len(aligned) == len(X_sub)
        assert aligned["BESUCH_TS_YEAR"].notna().all()
        assert (aligned.index == X_sub.index).all()


class TestDatetimeBothRole:
    def test_both_role_via_intersection(self, tmp_path):
        """Spalte in BEIDEN Listen → Zyklik in X UND Kohorten im Seitenkanal
        (ohne _MONTH-Doppelanlage — der steht bereits in X)."""
        _, outd, _ = _run(tmp_path, "q", dp_extra={
            "datetime_features": True, "datetime_scoring_mode": "api",
            "datetime_production": ["BESUCH_TS"],
            "datetime_analysis": ["BESUCH_TS"]})
        X = pd.read_parquet(outd / "X.parquet")
        for c in ["BESUCH_TS_MONTH", "BESUCH_TS_DAY_OF_WEEK",
                  "BESUCH_TS_IS_WEEKEND", "BESUCH_TS_HOUR_OF_DAY"]:
            assert c in X.columns, c
        ac = pd.read_parquet(outd / "analysis_columns.parquet")
        assert list(ac.columns) == ["BESUCH_TS_YEAR", "BESUCH_TS_QUARTER",
                                    "BESUCH_TS_YEAR_MONTH"]
        cc = yaml.safe_load((outd / "dataprep_config.yml").read_text(encoding="utf-8"))
        assert cc["data_prep"]["datetime_info"]["columns"] == {"BESUCH_TS": "both"}

    def test_default_role_both(self, tmp_path):
        _, outd, _ = _run(tmp_path, "r", dp_extra={
            "features": None, "datetime_scoring_mode": "api",
            "datetime_features": True, "datetime_default_role": "both"})
        X = pd.read_parquet(outd / "X.parquet")
        assert "BESUCH_TS_HOUR_OF_DAY" in X.columns
        ac = pd.read_parquet(outd / "analysis_columns.parquet")
        assert "BESUCH_TS_YEAR_MONTH" in ac.columns


class TestDetectEndpointDatetime:
    def test_detect_reports_datetime_columns(self, tmp_path):
        """/api/detect-columns meldet datetime64-Spalten separat, damit die
        UI sie in der Datums-Sektion aktiv zur Rollenwahl anbieten kann."""
        import os
        os.environ.setdefault("RUBIN_WORK_DIR", str(tmp_path / "work"))
        f = tmp_path / "det.parquet"
        pd.DataFrame({"BESUCH_TS": pd.to_datetime(["2026-10-01 10:00"] * 5),
                      "ALTER": [30] * 5, "T": [0, 1, 0, 1, 0],
                      "Y": [0, 0, 1, 1, 0]}).to_parquet(f)
        from app.server import app
        with app.test_client() as c:
            res = c.post("/api/detect-columns", json={"path": str(f)})
            js = res.get_json()
        assert js["status"] == "done"
        assert js["datetime_cols"] == ["BESUCH_TS"]
        assert js["dtypes"]["BESUCH_TS"] == "num"  # cat/num-Klassifikation unverändert


class TestDatetimeFeatureSelectionInterplay:
    """Reihenfolge-Logik: Die Datetime-Betrachtung kommt NACH der
    Feature-Auswahl — in der Auswahl abgewählte Spalten werden von der
    Default-Rolle nicht mehr betrachtet; explizite Listung gewinnt; rohe
    Zeitspalten unter den Features ohne aktivierte Extraktion lösen eine
    laute Bearbeitungs-Warnung aus."""

    def test_deselected_column_is_not_considered_by_default_role(self, tmp_path):
        """features=["ALTER"] (BESUCH_TS abgewählt) → Default-Rolle greift
        nicht: keine Ableitungen, kein Seitenkanal."""
        _, outd, _ = _run(tmp_path, "s", dp_extra={"datetime_features": True})
        X = pd.read_parquet(outd / "X.parquet")
        assert not any(c.startswith("BESUCH_TS") for c in X.columns)
        assert not (outd / "analysis_columns.parquet").exists()

    def test_explicit_listing_wins_over_deselection(self, tmp_path):
        """Explizit gelistete Spalte wird auch dann verarbeitet, wenn sie
        in der features-Liste fehlt — bewusste Nutzerentscheidung."""
        _, outd, _ = _run(tmp_path, "t", dp_extra={
            "datetime_features": True, "datetime_scoring_mode": "api",
            "datetime_production": ["BESUCH_TS"]})
        X = pd.read_parquet(outd / "X.parquet")
        assert "BESUCH_TS_HOUR_OF_DAY" in X.columns

    def test_raw_datetime_in_features_without_extraction_warns(self, tmp_path, caplog):
        """Zeitspalte bewusst als Feature ausgewählt, Extraktion AUS →
        rohe datetime64-Spalte landet in X und die Pipeline warnt laut,
        dass sie bearbeitet werden muss."""
        with caplog.at_level(logging.WARNING, logger="rubin.dataprep"):
            _, outd, _ = _run(tmp_path, "u", dp_extra={
                "features": ["ALTER", "BESUCH_TS"]})
        assert any("rohe Datetime-Spalte" in r.message and "unbrauchbar" in r.message
                   for r in caplog.records)
        X = pd.read_parquet(outd / "X.parquet")
        assert "BESUCH_TS" in X.columns

    def test_batch_mode_restricts_to_slow_calendar_features(self, tmp_path):
        """Batch-Ausspielung: Score ist vorberechnet — Uhrzeit/Wochentag des
        künftigen Besuchs sind unbekannt. Produktions-Set = nur _MONTH und
        _QUARTER (träge Kalenderposition)."""
        _, outd, _ = _run(tmp_path, "v", dp_extra={
            "datetime_features": True, "datetime_production": ["BESUCH_TS"],
            "datetime_scoring_mode": "batch"})
        X = pd.read_parquet(outd / "X.parquet")
        assert "BESUCH_TS_MONTH" in X.columns and "BESUCH_TS_QUARTER" in X.columns
        for c in ["BESUCH_TS_HOUR_OF_DAY", "BESUCH_TS_DAY_OF_WEEK", "BESUCH_TS_IS_WEEKEND"]:
            assert c not in X.columns, c

    def test_production_without_scoring_mode_raises(self, tmp_path):
        """Die Ausspielungsart ist Pflicht bei Produktions-Rollen — sie
        bestimmt das Ableitungs-Set; keine stille Annahme."""
        with pytest.raises(ValueError, match="datetime_scoring_mode"):
            _run(tmp_path, "v2", dp_extra={
                "datetime_features": True, "datetime_production": ["BESUCH_TS"]})

    def test_both_role_under_batch_moves_fast_features_to_nowhere_and_quarter_to_x(self, tmp_path):
        """both + batch: _MONTH/_QUARTER in X; Analyse-Seitenkanal ohne
        Doppelanlage (nur _YEAR, _YEAR_MONTH)."""
        _, outd, _ = _run(tmp_path, "v3", dp_extra={
            "datetime_features": True, "datetime_scoring_mode": "batch",
            "datetime_production": ["BESUCH_TS"], "datetime_analysis": ["BESUCH_TS"]})
        X = pd.read_parquet(outd / "X.parquet")
        assert "BESUCH_TS_QUARTER" in X.columns and "BESUCH_TS_HOUR_OF_DAY" not in X.columns
        ac = pd.read_parquet(outd / "analysis_columns.parquet")
        assert list(ac.columns) == ["BESUCH_TS_YEAR", "BESUCH_TS_YEAR_MONTH"]

    def test_scoring_mode_in_config_copy(self, tmp_path):
        _, outd, _ = _run(tmp_path, "w", dp_extra={
            "datetime_features": True, "datetime_production": ["BESUCH_TS"],
            "datetime_scoring_mode": "api"})
        cc = yaml.safe_load((outd / "dataprep_config.yml").read_text(encoding="utf-8"))
        assert cc["data_prep"]["datetime_info"]["scoring_mode"] == "api"


class TestDstGroundTruthBerlin:
    """Handgerechnete Wahrheit an den härtesten Kanten: UTC→Europe/Berlin über
    Mitternacht UND über die DST-Grenzen hinweg. Genau diese Fälle entscheiden,
    ob IS_WEEKEND/DAY_OF_WEEK/HOUR_OF_DAY beim Web-Tracking (liefert UTC)
    stimmen — eine falsche/fehlende Konvertierung verschiebt hier den Wochentag.
    Referenzrechnung (zoneinfo, unabhängig vom Pipeline-Code):
      Sa 2026-10-24 23:30 UTC → So 2026-10-25 01:30 Berlin (CEST +2; DST-Ende
        erst 25.10. 03:00) → DOW 7, WEEKEND 1, HOUR 1, MONTH 10
      Fr 2026-03-27 23:30 UTC → Sa 2026-03-28 00:30 Berlin (CET +1; DST-Beginn
        erst 29.03.) → DOW 6, WEEKEND 1, HOUR 0, MONTH 3
    """

    def test_dst_boundaries_utc_to_berlin(self, tmp_path):
        n = 120
        edge = pd.Series(
            pd.to_datetime(["2026-10-24 23:30:00", "2026-03-27 23:30:00"], utc=True).tolist() * (n // 2)
        )[:n]
        _, outd, _ = _run(tmp_path, "dst", dp_extra={
            "datetime_features": True,
            "datetime_production": ["EDGE_TS"],
            "datetime_scoring_mode": "api"}, extra_cols={"EDGE_TS": edge})
        X = pd.read_parquet(outd / "X.parquet")
        got0 = (X["EDGE_TS_DAY_OF_WEEK"].iloc[0], X["EDGE_TS_IS_WEEKEND"].iloc[0],
                X["EDGE_TS_HOUR_OF_DAY"].iloc[0], X["EDGE_TS_MONTH"].iloc[0])
        assert got0 == (7, 1, 1, 10), got0   # Sonntag früh, Wochenende
        got1 = (X["EDGE_TS_DAY_OF_WEEK"].iloc[1], X["EDGE_TS_IS_WEEKEND"].iloc[1],
                X["EDGE_TS_HOUR_OF_DAY"].iloc[1], X["EDGE_TS_MONTH"].iloc[1])
        assert got1 == (6, 1, 0, 3), got1    # Samstag 00:30, Wochenende
