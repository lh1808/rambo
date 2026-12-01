"""KGS8-Anreicherung: Features aus einem festen Referenzdatensatz werden per
Haken in der UI über die 8-stellige KGS8-Nummer an jedes Sample angespielt.

Kernzusagen:
- Left-Join über normalisierte Schlüssel (führende Nullen! Float-Artefakte!),
  Zeilenzahl und -ordnung bleiben unverändert, Nichttreffer erhalten NaN.
- Angespielte Spalten werden ZWINGEND als Features aufgenommen — auch bei
  expliziter features-Liste/Feature-Dictionary, die sie nicht kennen können.
- Bestehende Spalten werden nie überschrieben (Kollisionen übersprungen).
- Auch der externe Eval-Datensatz wird angereichert (sonst Feature-Mismatch).
"""
import logging

import numpy as np
import pandas as pd
import pytest
import yaml

from rubin.pipelines.data_prep_pipeline import DataPrepPipeline
from rubin.settings import DataPrepConfig


def _write_ref(path, keys, *, key_col="KGS8", extra=None):
    df = pd.DataFrame({
        key_col: keys,
        "REGION_KAUFKRAFT": [100.0 + i for i in range(len(keys))],
        "REGION_TYP": ["stadt" if i % 2 == 0 else "land" for i in range(len(keys))],
    })
    if extra:
        for k, v in extra.items():
            df[k] = v
    df.to_parquet(path)
    return df


def _cfg_dict(tmp, outd, *, dp_extra=None, files=None):
    cfg = {"mlflow": {"experiment_name": "t"},
           "constants": {"SEED": 7, "work_dir": str(tmp / "runs")},
           "data_files": {"x_file": str(outd / "X.parquet"),
                          "y_file": str(outd / "Y.parquet"),
                          "t_file": str(outd / "T.parquet")},
           "data_prep": {"data_path": files or [str(tmp / "f1.csv")],
                         "output_path": str(outd), "target": "Y", "treatment": "T",
                         "features": ["ALTER"],
                         "score_name": None, "log_to_mlflow": False}}
    if dp_extra:
        cfg["data_prep"].update(dp_extra)
    return cfg


def _run(tmp_path, sub, *, dp_extra=None, n=200, train_kgs8=None, eval_file=False):
    tmp = tmp_path / sub
    tmp.mkdir()
    ids = np.arange(n)
    kgs8 = train_kgs8 if train_kgs8 is not None else (1001000 + (ids % 5))
    train = pd.DataFrame({"KGS8": kgs8, "ALTER": 30 + (ids % 40),
                          "T": (ids % 2), "Y": ((ids // 2) % 2)})
    train.to_csv(tmp / "f1.csv", index=False)
    files = [str(tmp / "f1.csv")]
    dp_extra = dict(dp_extra or {})
    if eval_file:
        train.iloc[:50].to_csv(tmp / "ev.csv", index=False)
        dp_extra["eval_data_path"] = [str(tmp / "ev.csv")]
    outd = tmp / "out"
    outd.mkdir()
    cfg = _cfg_dict(tmp, outd, dp_extra=dp_extra, files=files)
    p = tmp / "c.yml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    DataPrepPipeline.from_config_path(str(p)).run()
    return tmp, outd, train


class TestKgs8Settings:
    def test_defaults(self):
        dp = DataPrepConfig(data_path=["x"], output_path="o")
        assert dp.kgs8_enrich is False
        assert dp.kgs8_file is None
        assert dp.kgs8_column == "KGS8"
        assert dp.kgs8_ref_column is None
        assert dp.kgs8_prefix == ""


class TestKgs8Enrichment:
    def test_join_enriches_x_despite_explicit_feature_list(self, tmp_path):
        """Kernfall: features-Liste kennt die angespielten Spalten nicht —
        sie landen trotzdem in X, mit korrekten Werten je Schlüssel."""
        ref_keys = [f"0100100{i}" for i in range(5)]
        refp = tmp_path / "ref.parquet"
        _write_ref(refp, ref_keys)
        _, outd, train = _run(tmp_path, "a",
                              dp_extra={"kgs8_enrich": True, "kgs8_file": str(refp)})
        X = pd.read_parquet(outd / "X.parquet")
        assert "REGION_KAUFKRAFT" in X.columns and "REGION_TYP" in X.columns
        assert len(X) == len(train)
        # Wert-Korrektheit: Schlüssel 1001000+i → REGION_KAUFKRAFT 100+i
        expected = 100.0 + (train["KGS8"].to_numpy() - 1001000)
        np.testing.assert_allclose(X["REGION_KAUFKRAFT"].to_numpy(), expected)
        # Kategorische Spalte per dtype-Heuristik erkannt → integer-kodiert
        # (Encoding-Map; die Memory-Reduktion castet category → intN)
        assert str(X["REGION_TYP"].dtype) in ("category", "int8", "int16", "int32", "int64")
        assert set(pd.unique(np.asarray(X["REGION_TYP"]))) <= {0, 1}

    def test_leading_zero_normalization(self, tmp_path):
        """Train liest KGS8 als int (CSV), Referenz hat zero-gepaddete Strings —
        die Normalisierung muss beide Seiten zusammenbringen (Trefferquote 1.0)."""
        ref_keys = [f"0100100{i}" for i in range(5)]
        refp = tmp_path / "ref0.parquet"
        _write_ref(refp, ref_keys)
        _, outd, _ = _run(tmp_path, "b",
                          dp_extra={"kgs8_enrich": True, "kgs8_file": str(refp)})
        X = pd.read_parquet(outd / "X.parquet")
        assert X["REGION_KAUFKRAFT"].notna().all()

    def test_unmatched_keys_get_nan(self, tmp_path):
        """Schlüssel ohne Referenz-Treffer → NaN in den angespielten Spalten."""
        refp = tmp_path / "ref1.parquet"
        _write_ref(refp, ["01001000", "01001001"])  # nur 2 von 5 Schlüsseln
        _, outd, train = _run(tmp_path, "c",
                              dp_extra={"kgs8_enrich": True, "kgs8_file": str(refp)})
        X = pd.read_parquet(outd / "X.parquet")
        hit = train["KGS8"].isin([1001000, 1001001]).to_numpy()
        assert X["REGION_KAUFKRAFT"].notna().to_numpy()[hit].all()
        assert X["REGION_KAUFKRAFT"].isna().to_numpy()[~hit].all()

    def test_duplicate_ref_keys_warn_and_keep_first(self, tmp_path, caplog):
        refp = tmp_path / "refdup.parquet"
        pd.DataFrame({"KGS8": ["01001000", "01001000", "01001001", "01001002",
                               "01001003", "01001004"],
                      "REGION_KAUFKRAFT": [111.0, 999.0, 102.0, 103.0, 104.0, 105.0],
                      "REGION_TYP": ["stadt"] * 6}).to_parquet(refp)
        with caplog.at_level(logging.WARNING, logger="rubin.dataprep"):
            _, outd, train = _run(tmp_path, "d",
                                  dp_extra={"kgs8_enrich": True, "kgs8_file": str(refp)})
        assert any("doppelte KGS8" in r.message for r in caplog.records)
        X = pd.read_parquet(outd / "X.parquet")
        # Erste Zeile gewinnt deterministisch: 111.0, nie 999.0
        vals = X["REGION_KAUFKRAFT"].to_numpy()[train["KGS8"].to_numpy() == 1001000]
        assert (vals == 111.0).all()

    def test_existing_columns_never_overwritten(self, tmp_path, caplog):
        """Referenz enthält eine Spalte, die es in den Eingangsdaten gibt
        (ALTER) — sie wird übersprungen, das Original bleibt."""
        refp = tmp_path / "refcol.parquet"
        _write_ref(refp, [f"0100100{i}" for i in range(5)],
                   extra={"ALTER": [999] * 5})
        with caplog.at_level(logging.WARNING, logger="rubin.dataprep"):
            _, outd, train = _run(tmp_path, "e",
                                  dp_extra={"kgs8_enrich": True, "kgs8_file": str(refp)})
        assert any("NICHT überschrieben" in r.message for r in caplog.records)
        X = pd.read_parquet(outd / "X.parquet")
        assert (X["ALTER"].to_numpy() == train["ALTER"].to_numpy()).all()
        assert "REGION_KAUFKRAFT" in X.columns  # übrige Spalten kommen trotzdem an

    def test_prefix_applied(self, tmp_path):
        refp = tmp_path / "refpfx.parquet"
        _write_ref(refp, [f"0100100{i}" for i in range(5)])
        _, outd, _ = _run(tmp_path, "f",
                          dp_extra={"kgs8_enrich": True, "kgs8_file": str(refp),
                                    "kgs8_prefix": "KGS8_"})
        X = pd.read_parquet(outd / "X.parquet")
        assert "KGS8_REGION_KAUFKRAFT" in X.columns
        assert "REGION_KAUFKRAFT" not in X.columns

    def test_toggle_off_touches_nothing(self, tmp_path):
        """Haken aus (Default): Referenzpfad darf sogar ungültig sein —
        er wird nie angefasst, X bleibt unverändert."""
        _, outd, _ = _run(tmp_path, "g",
                          dp_extra={"kgs8_file": "/gibt/es/nicht.parquet"})
        X = pd.read_parquet(outd / "X.parquet")
        assert list(X.columns) == ["ALTER"]

    def test_missing_file_raises_clear_error(self, tmp_path):
        with pytest.raises(ValueError, match="kgs8_file"):
            _run(tmp_path, "h",
                 dp_extra={"kgs8_enrich": True, "kgs8_file": "/gibt/es/nicht.parquet"})

    def test_enrich_without_file_raises(self, tmp_path):
        with pytest.raises(ValueError, match="kgs8_file ist nicht gesetzt"):
            _run(tmp_path, "i", dp_extra={"kgs8_enrich": True})

    def test_missing_key_column_raises(self, tmp_path):
        refp = tmp_path / "refk.parquet"
        _write_ref(refp, ["01001000"])
        with pytest.raises(ValueError, match="Schlüsselspalte"):
            _run(tmp_path, "j",
                 dp_extra={"kgs8_enrich": True, "kgs8_file": str(refp),
                           "kgs8_column": "GIBT_ES_NICHT"})

    def test_external_eval_is_enriched_too(self, tmp_path):
        refp = tmp_path / "refev.parquet"
        _write_ref(refp, [f"0100100{i}" for i in range(5)])
        _, outd, _ = _run(tmp_path, "k", eval_file=True,
                          dp_extra={"kgs8_enrich": True, "kgs8_file": str(refp)})
        X_eval = pd.read_parquet(outd / "X_eval.parquet")
        assert "REGION_KAUFKRAFT" in X_eval.columns
        assert X_eval["REGION_KAUFKRAFT"].notna().all()

    def test_config_copy_documents_enrichment(self, tmp_path):
        refp = tmp_path / "refcc.parquet"
        _write_ref(refp, [f"0100100{i}" for i in range(5)])
        tmp, outd, _ = _run(tmp_path, "m",
                            dp_extra={"kgs8_enrich": True, "kgs8_file": str(refp)})
        cc = yaml.safe_load((outd / "dataprep_config.yml").read_text(encoding="utf-8"))
        info = cc["data_prep"].get("kgs8_info")
        assert info and info["features_added"] == 2
        assert info["match_rate"] == 1.0
        assert "REGION_KAUFKRAFT" in info["added_columns"]
        # Kategorische dtype-Erkennung landet in der categorical_columns-Kopie
        assert "REGION_TYP" in (cc["data_prep"].get("categorical_columns") or [])


class TestKgs8FallbackFeatureMode:
    """Automatik-Modus (kein Dictionary, keine features-Liste): Die KGS8-
    Schlüsselspalte ist bei aktiver Anreicherung eine Join-ID und wird —
    analog zu Dedup-/Gruppen-Spalte — nicht als Feature übernommen. Ohne
    kgs8_enrich bleibt das bisherige Verhalten exakt erhalten."""

    def test_fallback_excludes_key_column_when_enriching(self, tmp_path):
        refp = tmp_path / "reffb.parquet"
        _write_ref(refp, [f"0100100{i}" for i in range(5)])
        _, outd, _ = _run(tmp_path, "fb1",
                          dp_extra={"features": None, "kgs8_enrich": True,
                                    "kgs8_file": str(refp)})
        X = pd.read_parquet(outd / "X.parquet")
        assert "KGS8" not in X.columns
        assert "ALTER" in X.columns and "REGION_KAUFKRAFT" in X.columns

    def test_fallback_without_enrich_keeps_key_column(self, tmp_path):
        """Keine stille Verhaltensänderung bestehender Läufe: ohne Haken
        bleibt die KGS8-Spalte im Automatik-Modus ein Feature wie bisher."""
        _, outd, _ = _run(tmp_path, "fb2", dp_extra={"features": None})
        X = pd.read_parquet(outd / "X.parquet")
        assert "KGS8" in X.columns


class TestKgs8KeyNormalization:
    def test_normalize_variants(self):
        f = DataPrepPipeline._normalize_kgs8_key
        s = pd.Series(["1001000", " 01001000 ", "1001000.0", 1001000, np.nan, ""])
        out = f(s)
        assert out.tolist()[:4] == ["01001000", "01001000", "01001000", "01001000"]
        assert pd.isna(out.iloc[4]) and pd.isna(out.iloc[5])

    def test_non_numeric_keys_pass_through(self):
        f = DataPrepPipeline._normalize_kgs8_key
        out = f(pd.Series(["AB123", "01001000X"]))
        assert out.tolist() == ["AB123", "01001000X"]
