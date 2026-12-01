"""Tests für die PLZ-Anreicherung und die kombinierte Geo-Logik
("genauere Ebene je Sample").

Konstruktion der Fälle:
- Stadt: KGS8 09162000 hat 2 PLZ (80331, 80333), jede PLZ gehört nur zu ihr
  → PLZ ist feiner → Werte aus der PLZ-Referenz.
- Land: PLZ 54636 überspannt 2 Gemeinden (07232026, 07232074)
  → KGS8 ist feiner → Werte aus der KGS8-Referenz.
- Tie: 1:1-Paar (86899, 09181127) → geo_tie_source entscheidet (Default kgs8).
- Treffer-Fallback: städtisches Paar, dessen PLZ in der PLZ-Referenz fehlt
  → Flip auf KGS8; ohne jeden Treffer → NaN + GEO_SOURCE "none".
Referenzwerte sind absichtlich disjunkt (PLZ-Referenz: 2xx, KGS8-Referenz:
1xx), damit die Quelle am Wert ablesbar ist.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from rubin.pipelines.data_prep_pipeline import DataPrepPipeline


def _src_labels(out, X, col="GEO_SOURCE"):
    """GEO_SOURCE kommt (wie jede kategoriale Spalte) encodiert in X an —
    über encoding.obj zurück zu plz/kgs8/none übersetzen."""
    import pickle
    enc = pickle.load(open(out / "encoding.obj", "rb"))
    inv = {v: k for k, v in enc[col].items()}
    return X[col].map(lambda c: inv.get(int(c), str(c)))

# (PLZ, KGS8) je Zeilen-Typ
CITY_A = ("80331", "09162000")   # Stadt, PLZ 1 von 2
CITY_B = ("80333", "09162000")   # Stadt, PLZ 2 von 2
LAND_A = ("54636", "07232026")   # Land, Gemeinde 1 von 2
LAND_B = ("54636", "07232074")   # Land, Gemeinde 2 von 2
TIE    = ("86899", "09181127")   # 1:1
NOHIT  = ("99999", "99999999")   # nirgends bekannt

KVAL = {"09162000": 101.0, "07232026": 102.0, "07232074": 103.0, "09181127": 104.0}
PVAL = {"80331": 201.0, "80333": 202.0, "54636": 203.0, "86899": 204.0}


def _write_refs(tmp, *, drop_plz_key=None, extra_col_in=None):
    refk = pd.DataFrame({"KGS8": list(KVAL), "GEO_WERT": [KVAL[k] for k in KVAL]})
    refp = pd.DataFrame({"PLZ": list(PVAL), "GEO_WERT": [PVAL[k] for k in PVAL]})
    if drop_plz_key:
        refp = refp[refp["PLZ"] != drop_plz_key]
    if extra_col_in == "kgs8":
        refk["NUR_K"] = 1.0
    refk.to_parquet(tmp / "refk.parquet")
    refp.to_parquet(tmp / "refp.parquet")
    return str(tmp / "refk.parquet"), str(tmp / "refp.parquet")


def _write_mapping(tmp):
    rows = []
    for plz, kgs in (CITY_A, CITY_B):
        rows.append((plz, kgs, 1, 2))      # PLZ gehört zu 1 Gemeinde; Gemeinde hat 2 PLZ
    for plz, kgs in (LAND_A, LAND_B):
        rows.append((plz, kgs, 2, 1))      # PLZ überspannt 2 Gemeinden
    rows.append((*TIE, 1, 1))
    m = pd.DataFrame(rows, columns=["PLZ", "KGS8", "n_kgs8_je_plz", "n_plz_je_kgs8"])
    m["finer_source"] = np.where(m.n_plz_je_kgs8 > m.n_kgs8_je_plz, "plz",
                          np.where(m.n_kgs8_je_plz > m.n_plz_je_kgs8, "kgs8", "tie"))
    p = tmp / "mapping.parquet"
    m.to_parquet(p, index=False)
    return str(p)


def _run(tmp_path, sub, *, dp_extra, rows=None, eval_rows=None, plz_as_int=False):
    tmp = tmp_path / sub
    tmp.mkdir()
    base = rows or [CITY_A, CITY_B, LAND_A, LAND_B, TIE, NOHIT]
    reps = max(1, 120 // len(base))
    pairs = (base * reps)[: len(base) * reps]
    n = len(pairs)
    train = pd.DataFrame({
        "PLZ": [int(p) if plz_as_int else p for p, _ in pairs],
        "KGS8": [k for _, k in pairs],
        "ALTER": 30.0 + (np.arange(n) % 40),
        "T": np.arange(n) % 2, "Y": (np.arange(n) // 2) % 2,
    })
    train.to_parquet(tmp / "f1.parquet")
    dp_extra = dict(dp_extra)
    if eval_rows is not None:
        ev = pd.DataFrame({
            "PLZ": [p for p, _ in eval_rows], "KGS8": [k for _, k in eval_rows],
            "ALTER": 40.0, "T": [0, 1] * (len(eval_rows) // 2 + 1)[: len(eval_rows)] if False else list(np.arange(len(eval_rows)) % 2),
            "Y": list((np.arange(len(eval_rows)) // 2) % 2),
        })
        ev.to_parquet(tmp / "ev.parquet")
        dp_extra["eval_data_path"] = [str(tmp / "ev.parquet")]
    out = tmp / "out"
    out.mkdir()
    cfg = {"mlflow": {"experiment_name": "t"},
           "constants": {"SEED": 7, "work_dir": str(tmp / "runs")},
           "data_files": {"x_file": str(out / "X.parquet"), "y_file": str(out / "Y.parquet"),
                          "t_file": str(out / "T.parquet")},
           "data_prep": {"data_path": [str(tmp / "f1.parquet")], "output_path": str(out),
                         "target": "Y", "treatment": "T", "score_name": None,
                         "log_to_mlflow": False, **dp_extra}}
    (tmp / "c.yml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    DataPrepPipeline.from_config_path(str(tmp / "c.yml")).run()
    return tmp, out, train


def _geo_cfg(tmp, mapping=True, **over):
    refk, refp = _write_refs(tmp)
    cfg = {"kgs8_enrich": True, "kgs8_file": refk,
           "plz_enrich": True, "plz_file": refp}
    if mapping:
        cfg["geo_mapping_file"] = _write_mapping(tmp)
    cfg.update(over)
    return cfg


class TestFinerSelection:
    def test_city_takes_plz_land_takes_kgs8(self, tmp_path):
        d = tmp_path / "w"; d.mkdir()
        _, out, _ = _run(tmp_path, "r", dp_extra=_geo_cfg(d))
        X = pd.read_parquet(out / "X.parquet")
        assert "GEO_WERT" in X.columns and "GEO_SOURCE" in X.columns
        # Reihenfolge der Zeilen = Konstruktionsreihenfolge
        assert X["GEO_WERT"].iloc[0] == PVAL["80331"]     # Stadt → PLZ-Wert
        assert X["GEO_WERT"].iloc[2] == KVAL["07232026"]  # Land → KGS8-Wert
        src = _src_labels(out, X)
        assert src.iloc[0] == "plz" and src.iloc[2] == "kgs8"

    def test_tie_defaults_to_kgs8_and_is_configurable(self, tmp_path):
        d1 = tmp_path / "w1"; d1.mkdir()
        _, out, _ = _run(tmp_path, "r1", dp_extra=_geo_cfg(d1))
        X = pd.read_parquet(out / "X.parquet")
        assert X["GEO_WERT"].iloc[4] == KVAL["09181127"]
        d2 = tmp_path / "w2"; d2.mkdir()
        _, out2, _ = _run(tmp_path, "r2", dp_extra=_geo_cfg(d2, geo_tie_source="plz"))
        X2 = pd.read_parquet(out2 / "X.parquet")
        assert X2["GEO_WERT"].iloc[4] == PVAL["86899"]

    def test_no_hit_anywhere_gives_nan_and_source_none(self, tmp_path):
        d = tmp_path / "w"; d.mkdir()
        _, out, _ = _run(tmp_path, "r", dp_extra=_geo_cfg(d))
        X = pd.read_parquet(out / "X.parquet")
        assert pd.isna(X["GEO_WERT"].iloc[5])
        assert _src_labels(out, X).iloc[5] == "none"

    def test_missing_hit_in_chosen_source_falls_back(self, tmp_path):
        # Stadt-Paar will PLZ, aber 80331 fehlt in der PLZ-Referenz → KGS8-Wert
        d = tmp_path / "w"; d.mkdir()
        refk, refp = _write_refs(d, drop_plz_key="80331")
        cfg = {"kgs8_enrich": True, "kgs8_file": refk, "plz_enrich": True,
               "plz_file": refp, "geo_mapping_file": _write_mapping(d)}
        _, out, _ = _run(tmp_path, "r", dp_extra=cfg)
        X = pd.read_parquet(out / "X.parquet")
        assert X["GEO_WERT"].iloc[0] == KVAL["09162000"]
        assert _src_labels(out, X).iloc[0] == "kgs8"
        # Schwester-PLZ 80333 ist weiter da → bleibt plz
        assert X["GEO_WERT"].iloc[1] == PVAL["80333"]

    def test_plz_zero_padding_from_int_column(self, tmp_path):
        # PLZ als int (01067-Problemklasse): 80331 bleibt matchbar
        d = tmp_path / "w"; d.mkdir()
        _, out, _ = _run(tmp_path, "r", dp_extra=_geo_cfg(d), plz_as_int=True)
        X = pd.read_parquet(out / "X.parquet")
        assert X["GEO_WERT"].iloc[0] == PVAL["80331"]


class TestForceIncludeAndExcludes:
    def test_features_list_still_gets_geo_columns(self, tmp_path):
        d = tmp_path / "w"; d.mkdir()
        _, out, _ = _run(tmp_path, "r", dp_extra={**_geo_cfg(d), "features": ["ALTER"]})
        X = pd.read_parquet(out / "X.parquet")
        assert {"ALTER", "GEO_WERT", "GEO_SOURCE"}.issubset(set(X.columns))

    def test_key_columns_excluded_in_auto_mode(self, tmp_path):
        d = tmp_path / "w"; d.mkdir()
        _, out, _ = _run(tmp_path, "r", dp_extra=_geo_cfg(d))
        X = pd.read_parquet(out / "X.parquet")
        assert "PLZ" not in X.columns and "KGS8" not in X.columns


class TestModesAndSolo:
    def test_plz_only_mirrors_kgs8_mechanics(self, tmp_path):
        d = tmp_path / "w"; d.mkdir()
        _, refp = _write_refs(d)
        _, out, _ = _run(tmp_path, "r", dp_extra={"plz_enrich": True, "plz_file": refp})
        X = pd.read_parquet(out / "X.parquet")
        assert X["GEO_WERT"].iloc[0] == PVAL["80331"]
        assert "PLZ" not in X.columns
        cc = yaml.safe_load((out / "dataprep_config.yml").read_text(encoding="utf-8"))
        assert cc["data_prep"]["plz_info"]["features_added"] == 1

    def test_mode_kgs8_forces_single_source(self, tmp_path):
        d = tmp_path / "w"; d.mkdir()
        _, out, _ = _run(tmp_path, "r", dp_extra=_geo_cfg(d, geo_source_mode="kgs8"))
        X = pd.read_parquet(out / "X.parquet")
        assert X["GEO_WERT"].iloc[0] == KVAL["09162000"]   # Stadtzeile trotzdem KGS8
        assert "GEO_SOURCE" not in X.columns

    def test_geo_info_in_config_copy(self, tmp_path):
        d = tmp_path / "w"; d.mkdir()
        _, out, _ = _run(tmp_path, "r", dp_extra=_geo_cfg(d))
        cc = yaml.safe_load((out / "dataprep_config.yml").read_text(encoding="utf-8"))
        gi = cc["data_prep"]["geo_info"]
        assert gi["mode"] == "finer"
        assert gi["source_counts"]["plz"] > 0 and gi["source_counts"]["kgs8"] > 0
        assert "Zuordnungstabelle" in gi["cardinality_source"]


class TestCardinalityFallbacks:
    def test_bundled_mapping_is_used_by_default(self, tmp_path):
        # Ohne geo_mapping_file greift die mitgelieferte Tabelle: München
        # (09162000) hat dort ~75 PLZ → Stadtzeile wählt plz.
        d = tmp_path / "w"; d.mkdir()
        cfg = _geo_cfg(d, mapping=False)
        _, out, _ = _run(tmp_path, "r", dp_extra=cfg)
        X = pd.read_parquet(out / "X.parquet")
        assert X["GEO_WERT"].iloc[0] == PVAL["80331"]
        cc = yaml.safe_load((out / "dataprep_config.yml").read_text(encoding="utf-8"))
        assert "plz_kgs8_zuordnung" in cc["data_prep"]["geo_info"]["cardinality_source"]

    def test_train_pair_fallback_warns_and_decides(self, tmp_path, monkeypatch, caplog):
        monkeypatch.setattr(DataPrepPipeline, "_geo_default_mapping_path",
                            lambda self: Path("/nonexistent/mapping.parquet"))
        d = tmp_path / "w"; d.mkdir()
        cfg = _geo_cfg(d, mapping=False)
        with caplog.at_level(logging.WARNING):
            _, out, _ = _run(tmp_path, "r", dp_extra=cfg)
        assert any("beobachteten Trainings-Paaren" in m for m in caplog.messages)
        X = pd.read_parquet(out / "X.parquet")
        # Beobachtete Paare: 09162000 ↔ {80331, 80333} → Stadtzeile plz
        assert X["GEO_WERT"].iloc[0] == PVAL["80331"]
        assert X["GEO_WERT"].iloc[2] == KVAL["07232026"]

    def test_explicit_missing_mapping_file_raises(self, tmp_path):
        d = tmp_path / "w"; d.mkdir()
        cfg = _geo_cfg(d, mapping=False)
        cfg["geo_mapping_file"] = str(d / "gibtsnicht.parquet")
        with pytest.raises(ValueError, match="geo_mapping_file"):
            _run(tmp_path, "r", dp_extra=cfg)


class TestColumnIntersection:
    def test_differing_ref_columns_warn_and_intersect(self, tmp_path, caplog):
        d = tmp_path / "w"; d.mkdir()
        refk, refp = _write_refs(d, extra_col_in="kgs8")
        cfg = {"kgs8_enrich": True, "kgs8_file": refk, "plz_enrich": True,
               "plz_file": refp, "geo_mapping_file": _write_mapping(d)}
        with caplog.at_level(logging.WARNING):
            _, out, _ = _run(tmp_path, "r", dp_extra=cfg)
        assert any("Schnittmenge" in m for m in caplog.messages)
        X = pd.read_parquet(out / "X.parquet")
        assert "GEO_WERT" in X.columns and "NUR_K" not in X.columns


class TestEvalConsistency:
    def test_eval_applies_same_decision(self, tmp_path):
        d = tmp_path / "w"; d.mkdir()
        _, out, _ = _run(tmp_path, "r", dp_extra=_geo_cfg(d),
                         eval_rows=[CITY_A, LAND_A, CITY_A, LAND_A])
        Xe = pd.read_parquet(out / "X_eval.parquet")
        assert Xe["GEO_WERT"].iloc[0] == PVAL["80331"]
        assert Xe["GEO_WERT"].iloc[1] == KVAL["07232026"]
        assert list(_src_labels(out, Xe).iloc[:2]) == ["plz", "kgs8"]


class TestBundledMappingFile:
    def test_shipped_table_exists_and_is_sane(self):
        p = Path(DataPrepPipeline._geo_default_mapping_path.__wrapped__(None)) if hasattr(
            DataPrepPipeline._geo_default_mapping_path, "__wrapped__") else None
        # direkter Pfad über das Modul
        import rubin.pipelines.data_prep_pipeline as m
        p = Path(m.__file__).resolve().parents[1] / "data" / "geo" / "plz_kgs8_zuordnung.parquet"
        assert p.is_file(), "mitgelieferte Zuordnungstabelle fehlt im Paket"
        t = pd.read_parquet(p)
        cols = {c.upper() for c in t.columns}
        assert {"PLZ", "KGS8", "N_KGS8_JE_PLZ", "N_PLZ_JE_KGS8", "FINER_SOURCE"}.issubset(cols)
        t.columns = [c.upper() for c in t.columns]
        muc = t[t["KGS8"] == "09162000"]
        assert muc["PLZ"].nunique() > 50          # München: viele PLZ
        assert (muc["FINER_SOURCE"] == "plz").all()
        land = t[t["PLZ"] == "54636"]
        assert land["KGS8"].nunique() > 10        # Eifel-PLZ: viele Gemeinden


class TestHukColumnNaming:
    """HUK-Standardfall: Eingangsdaten tragen PLZ1, der Nexiga-Referenz-
    datensatz PLZ_5 — plz_column + plz_ref_column müssen das verbinden."""

    def _refs_plz5(self, tmp):
        refk = pd.DataFrame({"KGS8": list(KVAL), "GEO_WERT": [KVAL[k] for k in KVAL]})
        refp = pd.DataFrame({"PLZ_5": list(PVAL), "GEO_WERT": [PVAL[k] for k in PVAL]})
        refk.to_parquet(tmp / "refk.parquet"); refp.to_parquet(tmp / "refp.parquet")
        return str(tmp / "refk.parquet"), str(tmp / "refp.parquet")

    def _run_renamed(self, tmp_path, sub, dp_extra):
        # Samples mit PLZ1 statt PLZ
        tmp = tmp_path / sub; tmp.mkdir()
        base = [CITY_A, LAND_A, TIE]
        pairs = base * 40
        n = len(pairs)
        train = pd.DataFrame({"PLZ1": [p for p, _ in pairs], "KGS8": [k for _, k in pairs],
                              "ALTER": 30.0 + (np.arange(n) % 40),
                              "T": np.arange(n) % 2, "Y": (np.arange(n) // 2) % 2})
        train.to_parquet(tmp / "f1.parquet")
        out = tmp / "out"; out.mkdir()
        cfg = {"mlflow": {"experiment_name": "t"}, "constants": {"SEED": 7, "work_dir": str(tmp / "runs")},
               "data_files": {"x_file": str(out / "X.parquet"), "y_file": str(out / "Y.parquet"),
                              "t_file": str(out / "T.parquet")},
               "data_prep": {"data_path": [str(tmp / "f1.parquet")], "output_path": str(out),
                             "target": "Y", "treatment": "T", "score_name": None,
                             "log_to_mlflow": False, **dp_extra}}
        (tmp / "c.yml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        DataPrepPipeline.from_config_path(str(tmp / "c.yml")).run()
        return out

    def test_plz1_input_with_plz5_ref_solo(self, tmp_path):
        d = tmp_path / "w"; d.mkdir()
        _, refp = self._refs_plz5(d)
        out = self._run_renamed(tmp_path, "r", {"plz_enrich": True, "plz_file": refp,
                                                "plz_column": "PLZ1", "plz_ref_column": "PLZ_5"})
        X = pd.read_parquet(out / "X.parquet")
        assert X["GEO_WERT"].iloc[0] == PVAL["80331"]
        assert "PLZ1" not in X.columns and "PLZ_5" not in X.columns

    def test_plz1_input_with_plz5_ref_combined_finer(self, tmp_path):
        d = tmp_path / "w"; d.mkdir()
        refk, refp = self._refs_plz5(d)
        out = self._run_renamed(tmp_path, "r", {
            "kgs8_enrich": True, "kgs8_file": refk,
            "plz_enrich": True, "plz_file": refp,
            "plz_column": "PLZ1", "plz_ref_column": "PLZ_5",
            "geo_mapping_file": _write_mapping(d)})
        X = pd.read_parquet(out / "X.parquet")
        assert X["GEO_WERT"].iloc[0] == PVAL["80331"]   # Stadt → PLZ-Referenz via PLZ_5
        assert X["GEO_WERT"].iloc[1] == KVAL["07232026"]  # Land → KGS8
