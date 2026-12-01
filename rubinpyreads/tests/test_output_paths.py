"""Tests für alternative Ausgabepfade (optional_output, bundle).

Hintergrund (reale Vorfälle):
1. ``predictions_format: parquet`` lieferte IMMER still CSV: Die Prediction-
   DataFrames tragen ``df.attrs['fold_aligned_preds']`` (numpy-Arrays, intern
   vom Training), neuere pandas-Versionen serialisieren attrs beim to_parquet
   als JSON-Metadaten — ndarray ist nicht JSON-serialisierbar → Fallback.
2. Fester ``bundle.bundle_id`` + zweiter Lauf: Abbruch erst NACH Training und
   Evaluation mit nacktem FileExistsError. Jetzt: klare Meldung im Bundler und
   Fail-fast-Check am Laufstart.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from rubin.artifacts import ArtifactBundler
from rubin.pipelines.analysis_pipeline import AnalysisPipeline
from rubin.settings import AnalysisConfig


class TestPredictionsParquet:
    def _run_optional_output(self, tmp_path, fmt, with_ndarray_attrs=True):
        out_dir = tmp_path / "ausgaben"
        preds_df = pd.DataFrame({"Y": [0, 1, 0, 1], "CATE": [0.1, 0.2, 0.3, 0.4]})
        if with_ndarray_attrs:
            preds_df.attrs["fold_aligned_preds"] = {"m": np.zeros(4)}
            preds_df.attrs["fold_splits"] = [np.array([0, 1]), np.array([2, 3])]
        cfg = SimpleNamespace(optional_output=SimpleNamespace(
            output_dir=str(out_dir), save_predictions=True,
            predictions_format=fmt, max_prediction_rows=None))
        pipe = AnalysisPipeline.__new__(AnalysisPipeline)
        pipe._run_optional_output(cfg, eval_summary={}, removed=[], preds={"SLearner": preds_df})
        return out_dir, preds_df

    def test_parquet_written_despite_ndarray_attrs(self, tmp_path):
        out_dir, preds_df = self._run_optional_output(tmp_path, "parquet")
        pq = out_dir / "predictions_SLearner.parquet"
        assert pq.is_file(), "Parquet-Export fiel auf CSV zurück (attrs-Regression)"
        assert not (out_dir / "predictions_SLearner.csv").exists()
        back = pd.read_parquet(pq)
        assert list(back.columns) == ["Y", "CATE"] and len(back) == 4
        # Original-DataFrame behält seine attrs (nur die Export-Kopie ist nackt)
        assert "fold_aligned_preds" in preds_df.attrs

    def test_csv_format_still_works(self, tmp_path):
        out_dir, _ = self._run_optional_output(tmp_path, "csv")
        assert (out_dir / "predictions_SLearner.csv").is_file()

    def test_nested_output_dir_created(self, tmp_path):
        out_dir = tmp_path / "a" / "b" / "c"
        cfg = SimpleNamespace(optional_output=SimpleNamespace(
            output_dir=str(out_dir), save_predictions=False,
            predictions_format="csv", max_prediction_rows=None))
        pipe = AnalysisPipeline.__new__(AnalysisPipeline)
        pipe._run_optional_output(cfg, eval_summary={"m": 1}, removed=[], preds={})
        assert (out_dir / "eval_summary.json").is_file()


class TestBundleCollision:
    def test_bundler_refuses_existing_dir_with_clear_message(self, tmp_path):
        b = ArtifactBundler(base_dir=str(tmp_path))
        (tmp_path / "mein_bundle").mkdir()
        with pytest.raises(ValueError, match="existiert bereits"):
            b.create_bundle_dir(bundle_id="mein_bundle")

    def test_timestamp_id_never_collides_semantics(self, tmp_path):
        b = ArtifactBundler(base_dir=str(tmp_path))
        p1 = b.create_bundle_dir()   # Zeitstempel-ID
        assert p1.root.is_dir()

    def test_run_fails_fast_before_training(self, tmp_path):
        # Mini-X/Y/T, Bundle enabled mit festem bundle_id auf existierendes Dir:
        # run() muss SOFORT (vor Training) mit klarer Meldung abbrechen.
        n = 40
        rng = np.random.default_rng(0)
        pd.DataFrame({"A": rng.normal(size=n)}).to_parquet(tmp_path / "X.parquet")
        pd.DataFrame({"T": rng.integers(0, 2, n)}).to_parquet(tmp_path / "T.parquet")
        pd.DataFrame({"Y": rng.integers(0, 2, n)}).to_parquet(tmp_path / "Y.parquet")
        (tmp_path / "bundles" / "fix_id").mkdir(parents=True)
        cfg = {"mlflow": {"experiment_name": "t"}, "constants": {"SEED": 7, "work_dir": str(tmp_path / "runs")},
               "data_files": {"x_file": str(tmp_path / "X.parquet"), "t_file": str(tmp_path / "T.parquet"),
                              "y_file": str(tmp_path / "Y.parquet")},
               "models": {"models_to_train": ["SLearner"], "ensemble": False},
               "base_learner": {"type": "lgbm", "fixed_params": {"n_estimators": 2}},
               "tuning": {"enabled": False},
               "bundle": {"enabled": True, "base_dir": str(tmp_path / "bundles"), "bundle_id": "fix_id"}}
        pipe = AnalysisPipeline(AnalysisConfig.model_validate(cfg))
        with pytest.raises(ValueError, match="existiert bereits"):
            pipe.run()
