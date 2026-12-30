"""Anreicherung im Scoring: Geo-Anspielung und Datetime-Ableitung der
Datenvorbereitung müssen in der Produktion aus ROHDATEN identisch entstehen.

Kernzusagen:
- Die Datenvorbereitung speichert einen Plan am Preprocessor; er reist mit
  ins Bundle (auch durch restrict_fitted_preprocessor).
- Rohzeilen → Plan → Preprocessor ergeben EXAKT die Features aus X.parquet
  (Parität Training ↔ Scoring), inkl. "feinere Ebene gewinnt" und GEO_SOURCE.
- End-to-End: run_scoring auf Rohdaten liefert exakt die Scores, die das
  Modell auf den Trainings-Features liefert.
- Abbruch statt NaN, wenn Schlüssel-/Zeitspalte fehlen oder die Referenz die
  Spalten nicht mehr liefert.
- Batch: Monat/Quartal kommen aus dem Laufdatum; API: aus dem Zeitstempel.
- Referenzpfade sind im Scoring überschreibbar; nutzt das Modell keine
  angereicherten Features, wird nichts verlangt und nichts geladen.
"""
import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from rubin.enrichment_replay import (
    apply_enrichment_plan, describe_plan, produced_columns, required_input_columns, resolve_run_date,
)
from rubin.pipelines.data_prep_pipeline import DataPrepPipeline
from rubin.preprocessing import restrict_fitted_preprocessor

_PROD = Path(__file__).resolve().parents[1] / "production"
if str(_PROD) not in sys.path:
    sys.path.insert(0, str(_PROD))

CITY_A = ("80331", "09162000")   # Stadt → PLZ feiner
CITY_B = ("80333", "09162000")
LAND_A = ("54636", "07232026")   # Land → KGS8 feiner
LAND_B = ("54636", "07232074")
TIE = ("86899", "09181127")
NOHIT = ("99999", "99999999")
KVAL = {"09162000": 101.0, "07232026": 102.0, "07232074": 103.0, "09181127": 104.0}
PVAL = {"80331": 201.0, "80333": 202.0, "54636": 203.0, "86899": 204.0}


def _refs(d):
    pd.DataFrame({"KGS8": list(KVAL), "GEO_WERT": list(KVAL.values())}).to_parquet(d / "refk.parquet")
    pd.DataFrame({"PLZ": list(PVAL), "GEO_WERT": list(PVAL.values())}).to_parquet(d / "refp.parquet")
    rows = [(*CITY_A, 1, 2), (*CITY_B, 1, 2), (*LAND_A, 2, 1), (*LAND_B, 2, 1), (*TIE, 1, 1)]
    m = pd.DataFrame(rows, columns=["PLZ", "KGS8", "n_kgs8_je_plz", "n_plz_je_kgs8"])
    m["finer_source"] = "x"
    m.to_parquet(d / "mapping.parquet", index=False)
    return str(d / "refk.parquet"), str(d / "refp.parquet"), str(d / "mapping.parquet")


def _raw(n=240):
    base = [CITY_A, CITY_B, LAND_A, LAND_B, TIE, NOHIT]
    pairs = (base * (n // len(base)))[:n]
    i = np.arange(n)
    ts = pd.Timestamp("2026-10-01") + pd.to_timedelta(i % 70, unit="D") + pd.to_timedelta((i % 5) * 5, unit="h")
    return pd.DataFrame({
        "PLZ": [p for p, _ in pairs], "KGS8": [k for _, k in pairs], "BESUCH_TS": ts,
        "ALTER": 30.0 + (i % 40), "T": i % 2, "Y": ((i // 2) % 2).astype(float) + 0.01 * (i % 7),
    })


def _dataprep(tmp, *, geo="finer", dt="api", extra=None, raw=None):
    """Echter DataPrep-Lauf; gibt (Arbeitsordner, Ausgabeordner, Rohdaten) zurück."""
    tmp.mkdir(parents=True, exist_ok=True)
    raw = _raw() if raw is None else raw
    raw.to_parquet(tmp / "f1.parquet")
    refk, refp, mapping = _refs(tmp)
    dp = {"data_path": [str(tmp / "f1.parquet")], "output_path": str(tmp / "out"),
          "target": "Y", "treatment": "T", "score_name": None, "log_to_mlflow": False}
    if geo == "finer":
        dp.update(kgs8_enrich=True, kgs8_file=refk, plz_enrich=True, plz_file=refp, geo_mapping_file=mapping)
    elif geo == "kgs8":
        dp.update(kgs8_enrich=True, kgs8_file=refk)
    elif geo == "plz":
        dp.update(plz_enrich=True, plz_file=refp)
    if dt:
        dp.update(datetime_features=True, datetime_scoring_mode=dt, datetime_production=["BESUCH_TS"])
    dp.update(extra or {})
    (tmp / "out").mkdir(exist_ok=True)
    cfg = {"mlflow": {"experiment_name": "t"}, "constants": {"SEED": 7, "work_dir": str(tmp / "runs")},
           "data_files": {"x_file": str(tmp / "out" / "X.parquet"), "y_file": str(tmp / "out" / "Y.parquet"),
                          "t_file": str(tmp / "out" / "T.parquet")},
           "data_prep": dp}
    (tmp / "c.yml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    DataPrepPipeline.from_config_path(str(tmp / "c.yml")).run()
    return tmp, tmp / "out", raw


def _pre(out):
    return pickle.load(open(out / "preprocessor.pkl", "rb"))


def _score_input(raw):
    """Scoring-Rohdaten: ohne Ziel/Treatment, sonst wie die Trainings-Rohzeilen."""
    return raw.drop(columns=["T", "Y"]).copy()


def _replay_features(pre, raw_in, **kw):
    df, rep = apply_enrichment_plan(raw_in, pre.enrichment_plan, pre.feature_columns, **kw)
    return pre.transform(df), rep


def _assert_same(Xa, Xb):
    assert list(Xa.columns) == list(Xb.columns)
    for c in Xa.columns:
        a = pd.to_numeric(pd.Series(Xa[c].to_numpy()), errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(pd.Series(Xb[c].to_numpy()), errors="coerce").to_numpy(dtype=float)
        np.testing.assert_allclose(a, b, equal_nan=True, err_msg=f"Spalte {c}")


class TestPlan:
    def test_plan_is_stored_with_geo_and_datetime(self, tmp_path):
        _, out, _ = _dataprep(tmp_path / "a")
        plan = _pre(out).enrichment_plan
        assert plan["version"] == 1
        assert set(plan["geo"]["added_columns"]) == {"GEO_WERT", "GEO_SOURCE"}
        assert plan["geo"]["cardinalities"]["plz"]["54636"] == 2          # eingefroren
        assert plan["datetime"]["scoring_mode"] == "api"
        assert set(plan["datetime"]["production_features"]) == {
            "BESUCH_TS_MONTH", "BESUCH_TS_DAY_OF_WEEK", "BESUCH_TS_IS_WEEKEND", "BESUCH_TS_HOUR_OF_DAY"}
        json.dumps(plan)                                                    # JSON-fähig (Transparenz/Export)

    def test_no_enrichment_means_no_plan(self, tmp_path):
        _, out, _ = _dataprep(tmp_path / "a", geo=None, dt=None)
        assert _pre(out).enrichment_plan is None

    def test_restrict_keeps_plan_and_old_pickles_read_none(self, tmp_path):
        _, out, _ = _dataprep(tmp_path / "a")
        pre = _pre(out)
        assert restrict_fitted_preprocessor(pre, ["ALTER", "GEO_WERT"]).enrichment_plan is pre.enrichment_plan
        old = pickle.loads(pickle.dumps(pre))
        del old.__dict__["enrichment_plan"]            # so sehen vor dieser Version gepickelte Objekte aus
        assert pickle.loads(pickle.dumps(old)).enrichment_plan is None

    def test_required_and_produced_columns(self, tmp_path):
        _, out, _ = _dataprep(tmp_path / "a")
        pre = _pre(out)
        assert set(required_input_columns(pre.enrichment_plan, pre.feature_columns)) == {"KGS8", "PLZ", "BESUCH_TS"}
        assert "GEO_WERT" in produced_columns(pre.enrichment_plan, pre.feature_columns)
        assert "BESUCH_TS_MONTH" in produced_columns(pre.enrichment_plan, pre.feature_columns)
        # Feature-Selektion hat alles Angereicherte verworfen → nichts nötig
        slim = restrict_fitted_preprocessor(pre, ["ALTER"])
        assert required_input_columns(slim.enrichment_plan, slim.feature_columns) == []
        assert produced_columns(slim.enrichment_plan, slim.feature_columns) == []

    def test_plan_lists_only_what_dataprep_created(self, tmp_path):
        """Steht eine Zielspalte (BESUCH_TS_MONTH) schon in den Trainingsdaten, leitet die
        Datenvorbereitung sie nicht ab — dann darf das Scoring sie auch nicht ersatzweise
        aus dem Zeitstempel errechnen: sie ist ein gewöhnliches Feature aus dem Input."""
        raw = _raw()
        raw["BESUCH_TS_MONTH"] = 99.0                                   # eigene Spalte des Nutzers
        _, out, _ = _dataprep(tmp_path / "a", geo=None, dt="api", raw=raw)
        pre = _pre(out)
        assert "BESUCH_TS_MONTH" in pre.feature_columns
        assert "MONTH" not in pre.enrichment_plan["datetime"]["columns"]["BESUCH_TS"]["prod"]
        assert "BESUCH_TS_MONTH" not in produced_columns(pre.enrichment_plan, pre.feature_columns)
        df, rep = apply_enrichment_plan(_score_input(raw).drop(columns=["BESUCH_TS_MONTH"]),
                                        pre.enrichment_plan, pre.feature_columns)
        assert "BESUCH_TS_MONTH" not in df.columns                       # fehlt → normale Fehlspalten-Behandlung
        assert "BESUCH_TS_DAY_OF_WEEK" in df.columns
        assert "BESUCH_TS_MONTH" not in rep["datetime"]["features_created"]

    def test_reference_path_is_stored_absolute(self, tmp_path, monkeypatch):
        """Relativer Referenzpfad in der Datenvorbereitung (relativ zum Projektordner): Der
        Scoring-Job läuft aus einem anderen Arbeitsverzeichnis — der Plan hält den Pfad
        deshalb absolut fest. Vorher: 'Referenzdatei daten/… existiert nicht'."""
        work = tmp_path / "projekt"
        (work / "daten").mkdir(parents=True)
        (work / "out").mkdir()
        raw = _raw()
        raw.to_parquet(work / "daten" / "f1.parquet")
        _refs(work / "daten")
        monkeypatch.chdir(work)
        cfg = {"mlflow": {"experiment_name": "t"}, "constants": {"SEED": 7, "work_dir": "runs"},
               "data_files": {"x_file": "out/X.parquet", "y_file": "out/Y.parquet", "t_file": "out/T.parquet"},
               "data_prep": {"data_path": ["daten/f1.parquet"], "output_path": "out", "target": "Y", "treatment": "T",
                             "score_name": None, "log_to_mlflow": False,
                             "kgs8_enrich": True, "kgs8_file": "daten/refk.parquet"}}
        Path("c.yml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        DataPrepPipeline.from_config_path("c.yml").run()
        pre = _pre(work / "out")
        stored = pre.enrichment_plan["geo"]["kgs8_file"]
        assert Path(stored).is_absolute() and Path(stored) == (work / "daten" / "refk.parquet").resolve()
        monkeypatch.chdir(tmp_path)                                   # der Job läuft woanders
        df, rep = apply_enrichment_plan(_score_input(raw), pre.enrichment_plan, pre.feature_columns)
        assert rep["geo"]["status"] == "angespielt" and df["GEO_WERT"].notna().mean() == pytest.approx(5 / 6)

    def test_summary_names_only_files_the_scoring_reads(self, tmp_path):
        """Erzwungene Quelle (beide Anreicherungen an, geo_source_mode: plz): das Scoring
        liest nur die PLZ-Referenz — die Kurzfassung in metadata.json nennt nur diese."""
        _, out, _ = _dataprep(tmp_path / "a", dt=None, extra={"geo_source_mode": "plz"})
        pre = _pre(out)
        d = describe_plan(pre.enrichment_plan, pre.feature_columns)
        assert d["kgs8_file"] is None and d["plz_file"].endswith("refp.parquet")
        assert d["input_columns_required"] == ["PLZ"]


class TestParity:
    @pytest.mark.parametrize("geo", ["finer", "kgs8", "plz"])
    def test_raw_rows_reproduce_training_features(self, tmp_path, geo):
        _, out, raw = _dataprep(tmp_path / geo, geo=geo)
        pre = _pre(out)
        X_train = pd.read_parquet(out / "X.parquet")
        X_score, rep = _replay_features(pre, _score_input(raw))
        _assert_same(X_train, X_score)
        assert rep["applied"] and rep["geo"]["status"] == "angespielt"
        assert rep["geo"]["rows_without_match"] == pytest.approx(1 / 6, abs=1e-6)   # NOHIT-Zeilen

    def test_finer_source_decision_is_replayed(self, tmp_path):
        _, out, raw = _dataprep(tmp_path / "a")
        pre = _pre(out)
        df, _ = apply_enrichment_plan(_score_input(raw), pre.enrichment_plan, pre.feature_columns)
        assert df["GEO_WERT"].iloc[0] == PVAL["80331"]        # Stadt → PLZ
        assert df["GEO_WERT"].iloc[2] == KVAL["07232026"]     # Land → KGS8
        assert list(df["GEO_SOURCE"].iloc[[0, 2, 5]]) == ["plz", "kgs8", "none"]

    def test_frozen_cardinalities_win_over_changed_mapping(self, tmp_path):
        """Die finer-Entscheidung nutzt die Trainings-Kardinalitäten, auch wenn die
        Zuordnungstabelle später anders aussieht oder fehlt."""
        tmp, out, raw = _dataprep(tmp_path / "a")
        pre = _pre(out)
        (tmp / "mapping.parquet").unlink()
        X_score, _ = _replay_features(pre, _score_input(raw))
        _assert_same(pd.read_parquet(out / "X.parquet"), X_score)

    def test_key_columns_case_insensitive_and_int_keys(self, tmp_path):
        _, out, raw = _dataprep(tmp_path / "a")
        pre = _pre(out)
        inp = _score_input(raw).rename(columns={"PLZ": "plz", "KGS8": "Kgs8", "BESUCH_TS": "besuch_ts"})
        inp["plz"] = inp["plz"].astype(int)             # führende Nullen/Typ wie aus CSV/SAS
        X_score, _ = _replay_features(pre, inp)
        _assert_same(pd.read_parquet(out / "X.parquet"), X_score)


class TestDatetime:
    def test_api_mode_uses_the_event_timestamp(self, tmp_path):
        _, out, raw = _dataprep(tmp_path / "a", geo=None, dt="api")
        pre = _pre(out)
        df, rep = apply_enrichment_plan(_score_input(raw), pre.enrichment_plan, pre.feature_columns)
        # Die Rohspalte bleibt als Extra stehen (der Preprocessor nimmt nur Modell-Features);
        # sie aus dem breiten Scoring-Frame zu entfernen, würde ihn unnötig kopieren.
        assert "BESUCH_TS" in df.columns and "BESUCH_TS" not in pre.feature_columns
        assert df["BESUCH_TS_HOUR_OF_DAY"].iloc[1] == 5.0 and df["BESUCH_TS_MONTH"].iloc[0] == 10.0
        assert rep["datetime"]["run_date"] is None and rep["datetime"]["scoring_mode"] == "api"

    def test_batch_mode_takes_month_and_quarter_from_run_date(self, tmp_path):
        _, out, raw = _dataprep(tmp_path / "a", geo=None, dt="batch")
        pre = _pre(out)
        assert set(pre.enrichment_plan["datetime"]["production_features"]) == {"BESUCH_TS_MONTH", "BESUCH_TS_QUARTER"}
        assert required_input_columns(pre.enrichment_plan, pre.feature_columns) == []   # kein Zeitstempel nötig
        # (a) Input OHNE Zeitspalte, Laufdatum explizit
        inp = _score_input(raw).drop(columns=["BESUCH_TS"])
        df, rep = apply_enrichment_plan(inp, pre.enrichment_plan, pre.feature_columns,
                                        overrides={"run_date": "2027-05-17"})
        assert set(df["BESUCH_TS_MONTH"]) == {5.0} and set(df["BESUCH_TS_QUARTER"]) == {2.0}
        assert rep["datetime"]["run_date"] == "2027-05-17"
        # (b) Input MIT (historischer) Zeitspalte: im Batch zählt trotzdem das Laufdatum
        df2, _ = apply_enrichment_plan(_score_input(raw), pre.enrichment_plan, pre.feature_columns,
                                       run_date="2027-12-01")
        assert set(df2["BESUCH_TS_MONTH"]) == {12.0} and set(df2["BESUCH_TS_QUARTER"]) == {4.0}
        # (c) ohne Angabe: heutiges Datum (Europe/Berlin)
        df3, rep3 = apply_enrichment_plan(inp.copy(), pre.enrichment_plan, pre.feature_columns)
        today = resolve_run_date(None)
        assert set(df3["BESUCH_TS_MONTH"]) == {float(today.month)} and rep3["datetime"]["run_date"] == str(today.date())

    def test_unreadable_timestamps_become_nan_with_warning(self, tmp_path, caplog):
        _, out, raw = _dataprep(tmp_path / "a", geo=None, dt="api")
        pre = _pre(out)
        inp = _score_input(raw)
        inp.loc[inp.index[:24], "BESUCH_TS"] = pd.NaT
        with caplog.at_level(logging.WARNING):
            df, _ = apply_enrichment_plan(inp, pre.enrichment_plan, pre.feature_columns,
                                          logger=logging.getLogger("rubin.production"))
        assert df["BESUCH_TS_MONTH"].isna().sum() == 24
        assert any("nicht lesbare Zeitstempel" in r.getMessage() for r in caplog.records)

    @staticmethod
    def _iso_with_offset(ts):
        """ISO-8601 mit lokalem UTC-Offset — die übliche Schreibweise in JSON/API-Nutzlasten."""
        return ts.dt.tz_localize("Europe/Berlin").map(lambda t: t.isoformat())

    def test_iso_strings_across_the_clock_change(self, tmp_path):
        """Zeitstempel als ISO-Text mit Offset, über die Zeitumstellung hinweg (+02:00 und
        +01:00 in einer Spalte): pandas liefert dafür keine Datumsspalte mehr — früher
        Abbruch mit "Can only use .dt accessor". Ergebnis muss dem Training gleichen."""
        _, out, raw = _dataprep(tmp_path / "a", geo=None, dt="api")
        pre = _pre(out)
        want, _ = apply_enrichment_plan(_score_input(raw), pre.enrichment_plan, pre.feature_columns)
        cols = [c for c in pre.feature_columns if c.startswith("BESUCH_TS_")]
        iso = self._iso_with_offset(raw["BESUCH_TS"])
        assert {s[-6:] for s in iso} == {"+01:00", "+02:00"}             # der Fall liegt wirklich vor
        variants = {
            "mit Offset": iso,
            "UTC mit Z": raw["BESUCH_TS"].dt.tz_localize("Europe/Berlin").dt.tz_convert("UTC")
                                          .dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "teils mit, teils ohne Offset": iso.where(np.arange(len(iso)) % 2 == 0,
                                                      raw["BESUCH_TS"].dt.strftime("%Y-%m-%d %H:%M:%S")),
        }
        for name, series in variants.items():
            inp = _score_input(raw)
            inp["BESUCH_TS"] = series
            got, _ = apply_enrichment_plan(inp, pre.enrichment_plan, pre.feature_columns)
            pd.testing.assert_frame_equal(got[cols], want[cols], obj=name)

    def test_training_reads_iso_strings_across_the_clock_change(self, tmp_path):
        """Derselbe Parser im Training: Text-Zeitspalte mit gemischten Offsets ergibt
        dieselben Features wie die echte Datumsspalte (vorher brach DataPrep ab)."""
        _, out_ref, raw = _dataprep(tmp_path / "ref", geo=None, dt="api")
        txt = raw.copy()
        txt["BESUCH_TS"] = self._iso_with_offset(raw["BESUCH_TS"])
        _, out_txt, _ = _dataprep(tmp_path / "txt", geo=None, dt="api", raw=txt)
        a, b = pd.read_parquet(out_ref / "X.parquet"), pd.read_parquet(out_txt / "X.parquet")
        cols = [c for c in a.columns if c.startswith("BESUCH_TS_")]
        assert len(cols) == 4
        pd.testing.assert_frame_equal(a[cols], b[cols])

    @pytest.mark.parametrize("kind", ["epoch_s", "sas_seconds", "yyyymmdd"])
    def test_numeric_timestamp_aborts_instead_of_january_1970(self, tmp_path, kind):
        """Zeitspalte als Zahl (SAS-Spalte ohne Datumsformat, Epoch aus JSON/CSV): pandas
        läse Nanosekunden seit 1970 — jede Zeile Monat 1. Abbruch mit klarer Meldung."""
        _, out, raw = _dataprep(tmp_path / "a", geo=None, dt="api")
        pre = _pre(out)
        ts = raw["BESUCH_TS"]
        num = {"epoch_s": ts.astype("int64") // 10**9,
               "sas_seconds": (ts - pd.Timestamp("1960-01-01")).dt.total_seconds(),
               "yyyymmdd": ts.dt.strftime("%Y%m%d").astype(int)}[kind]
        inp = _score_input(raw)
        inp["BESUCH_TS"] = num
        with pytest.raises(ValueError, match="kommt als Zahl an"):
            apply_enrichment_plan(inp, pre.enrichment_plan, pre.feature_columns)
        # komplett leere Spalte (CSV liest sie als float) bleibt "fehlend", kein Abbruch
        inp["BESUCH_TS"] = np.nan
        df, _ = apply_enrichment_plan(inp, pre.enrichment_plan, pre.feature_columns)
        assert df["BESUCH_TS_MONTH"].isna().all()

    def test_numeric_time_column_aborts_in_training_too(self, tmp_path):
        raw = _raw()
        raw["BESUCH_TS"] = raw["BESUCH_TS"].astype("int64") // 10**9
        with pytest.raises(ValueError, match="enthält aber Zahlen"):
            _dataprep(tmp_path / "a", geo=None, dt="api", raw=raw)


class TestFailFastAndOptions:
    def test_missing_key_column_aborts(self, tmp_path):
        _, out, raw = _dataprep(tmp_path / "a")
        pre = _pre(out)
        with pytest.raises(ValueError, match=r"Schlüsselspalte\(n\) \['PLZ'\] fehlen"):
            apply_enrichment_plan(_score_input(raw).drop(columns=["PLZ"]), pre.enrichment_plan, pre.feature_columns)

    def test_missing_timestamp_aborts_in_api_mode(self, tmp_path):
        _, out, raw = _dataprep(tmp_path / "a", geo=None, dt="api")
        pre = _pre(out)
        with pytest.raises(ValueError, match="Zeitspalte 'BESUCH_TS' fehlt"):
            apply_enrichment_plan(_score_input(raw).drop(columns=["BESUCH_TS"]),
                                  pre.enrichment_plan, pre.feature_columns)

    def test_reference_without_trained_columns_aborts(self, tmp_path):
        tmp, out, raw = _dataprep(tmp_path / "a", geo="kgs8", dt=None)
        pre = _pre(out)
        pd.DataFrame({"KGS8": list(KVAL), "ANDERS": 1.0}).to_parquet(tmp / "refk.parquet")   # neuer Jahrgang, andere Spalten
        with pytest.raises(ValueError, match="liefert\\s+die Referenz nicht"):
            apply_enrichment_plan(_score_input(raw), pre.enrichment_plan, pre.feature_columns)

    def test_reference_path_from_bundle_is_overridable(self, tmp_path):
        tmp, out, raw = _dataprep(tmp_path / "a", geo="kgs8", dt=None)
        pre = _pre(out)
        moved = tmp_path / "prod_ablage"
        moved.mkdir()
        (tmp / "refk.parquet").rename(moved / "kgs8_2025.parquet")
        # Pfad aus dem Bundle ist weg → Meldung nennt die Stellschraube im Scoring
        with pytest.raises(ValueError, match=r"aus dem Bundle \(Stand Training\).*enrichment\.kgs8_file"):
            apply_enrichment_plan(_score_input(raw), pre.enrichment_plan, pre.feature_columns)
        with pytest.raises(ValueError, match="aus der Scoring-Config"):
            apply_enrichment_plan(_score_input(raw), pre.enrichment_plan, pre.feature_columns,
                                  overrides={"kgs8_file": str(moved / "gibt_es_nicht.parquet")})
        X_score, rep = _replay_features(pre, _score_input(raw),
                                        overrides={"kgs8_file": str(moved / "kgs8_2025.parquet")})
        _assert_same(pd.read_parquet(out / "X.parquet"), X_score)
        assert rep["geo"]["overridden"] == ["kgs8_file"]

    def test_unknown_override_is_rejected(self, tmp_path):
        _, out, raw = _dataprep(tmp_path / "a", geo="kgs8", dt=None)
        pre = _pre(out)
        with pytest.raises(ValueError, match="Unbekannte enrichment-Angabe"):
            apply_enrichment_plan(_score_input(raw), pre.enrichment_plan, pre.feature_columns,
                                  overrides={"kgs8_datei": "x"})

    def test_precomputed_columns_are_kept_and_nothing_is_loaded(self, tmp_path):
        """Liefert der Input die Spalten schon fertig, wird nichts überschrieben und
        die Referenz gar nicht angefasst (auch ohne Schlüsselspalten)."""
        tmp, out, raw = _dataprep(tmp_path / "a", geo="kgs8", dt="api")
        pre = _pre(out)
        ready, _ = apply_enrichment_plan(_score_input(raw), pre.enrichment_plan, pre.feature_columns)
        ready["GEO_WERT"] = 7.0
        ready = ready.drop(columns=["KGS8", "PLZ"])
        (tmp / "refk.parquet").unlink()
        df, rep = apply_enrichment_plan(ready, pre.enrichment_plan, pre.feature_columns)
        assert set(df["GEO_WERT"]) == {7.0}
        assert rep["geo"]["status"] == "bereits_im_input" and rep["datetime"]["features_created"] == []

    def test_model_without_enriched_features_needs_nothing(self, tmp_path):
        tmp, out, raw = _dataprep(tmp_path / "a")
        slim = restrict_fitted_preprocessor(_pre(out), ["ALTER"])
        (tmp / "refk.parquet").unlink()
        (tmp / "refp.parquet").unlink()
        inp = _score_input(raw)[["ALTER"]]
        df, rep = apply_enrichment_plan(inp, slim.enrichment_plan, slim.feature_columns)
        assert list(df.columns) == ["ALTER"] and rep["applied"] is False

    def test_wide_reference_joins_only_what_the_model_uses(self, tmp_path):
        """Nexiga-artige Referenz mit hunderten Spalten: Im Scoring werden nur die
        vom Modell genutzten angespielt (sonst sprengt der Join auf einem
        Gesamtbestand den Speicher) — bei unveränderten Werten."""
        tmp = tmp_path / "a"
        tmp.mkdir()
        orig = _refs

        def wide(d):
            r = orig(d)
            for f in ("refk.parquet", "refp.parquet"):
                ref = pd.read_parquet(d / f)
                extra = pd.DataFrame({f"NX_{i}": float(i) for i in range(120)}, index=ref.index)
                pd.concat([ref, extra], axis=1).to_parquet(d / f)
            return r

        import tests.test_enrichment_replay as me
        me._refs = wide
        try:
            _, out, raw = _dataprep(tmp)
        finally:
            me._refs = orig
        pre = _pre(out)
        assert len(pre.enrichment_plan["geo"]["added_columns"]) == 122           # 121 Referenzspalten + GEO_SOURCE
        _assert_same(pd.read_parquet(out / "X.parquet"), _replay_features(pre, _score_input(raw))[0])
        slim = restrict_fitted_preprocessor(pre, ["ALTER", "GEO_WERT", "NX_7"])
        df, rep = apply_enrichment_plan(_score_input(raw), slim.enrichment_plan, slim.feature_columns)
        assert not [c for c in df.columns if c.startswith("NX_") and c != "NX_7"]
        assert df["GEO_WERT"].iloc[0] == PVAL["80331"] and set(df["NX_7"].dropna()) == {7.0}
        assert rep["geo"]["columns"] == 2

    def test_model_using_only_the_source_flag(self, tmp_path):
        """Feature-Selektion behält nur GEO_SOURCE (alle Regionalwerte verworfen):
        Das Flag entsteht trotzdem — identisch zum Training."""
        _, out, raw = _dataprep(tmp_path / "a")
        pre = _pre(out)
        slim = restrict_fitted_preprocessor(pre, ["ALTER", "GEO_SOURCE"])
        df, rep = apply_enrichment_plan(_score_input(raw), slim.enrichment_plan, slim.feature_columns)
        assert list(df["GEO_SOURCE"].iloc[[0, 2, 5]]) == ["plz", "kgs8", "none"]
        assert "GEO_WERT" not in df.columns and rep["geo"]["columns"] == 1
        _assert_same(pd.read_parquet(out / "X.parquet")[["ALTER", "GEO_SOURCE"]], slim.transform(df))

    def test_partially_precomputed_columns(self, tmp_path):
        """Ein Teil der Geo-Spalten steht fertig im Input: diese bleiben, der Rest
        wird angespielt (auch das Herkunfts-Flag)."""
        _, out, raw = _dataprep(tmp_path / "a")
        pre = _pre(out)
        inp = _score_input(raw)
        inp["GEO_WERT"] = 7.0
        df, rep = apply_enrichment_plan(inp, pre.enrichment_plan, pre.feature_columns)
        assert set(df["GEO_WERT"]) == {7.0}
        assert list(df["GEO_SOURCE"].iloc[[0, 2, 5]]) == ["plz", "kgs8", "none"]
        assert rep["geo"]["already_in_input"] == 1 and rep["geo"]["columns"] == 1
        assert rep["geo"]["rows_without_match"] == pytest.approx(1 / 6, abs=1e-6)

    def test_wide_scoring_frame_is_not_copied(self, tmp_path):
        """Die Join-Methoden der Datenvorbereitung kopieren ihren Frame mehrfach.
        Im Scoring laufen sie deshalb nur auf den Schlüssel-/Zeitspalten — die
        übrigen Spalten des (breiten) Eingangs-Frames werden nicht dupliziert."""
        _, out, raw = _dataprep(tmp_path / "a")
        pre = _pre(out)
        inp = _score_input(raw)
        wide = pd.DataFrame(np.random.default_rng(0).normal(size=(len(inp), 40)),
                            columns=[f"F{i}" for i in range(40)])
        inp = pd.concat([inp, wide], axis=1)
        df, _ = apply_enrichment_plan(inp, pre.enrichment_plan, pre.feature_columns)
        assert np.shares_memory(df["F7"].to_numpy(), inp["F7"].to_numpy())
        assert np.shares_memory(df["ALTER"].to_numpy(), inp["ALTER"].to_numpy())
        _assert_same(pd.read_parquet(out / "X.parquet"), pre.transform(df))

    def test_caller_frame_and_index_stay_untouched(self, tmp_path):
        """Der Eingangs-Frame wird nicht verändert (mehrere Scores gegen dieselbe
        Ladung), und der Index des Aufrufers bleibt erhalten (score() gibt die
        Scores unter dem Eingangs-Index zurück)."""
        _, out, raw = _dataprep(tmp_path / "a")
        pre = _pre(out)
        inp = _score_input(raw)
        inp.index = [f"K{i:04d}" for i in range(len(inp))]
        snapshot = inp.copy(deep=True)
        df, _ = apply_enrichment_plan(inp, pre.enrichment_plan, pre.feature_columns)
        pd.testing.assert_frame_equal(inp, snapshot)
        assert list(df.index) == list(inp.index)
        assert df.loc["K0000", "GEO_WERT"] == PVAL["80331"] and df.loc["K0002", "GEO_WERT"] == KVAL["07232026"]

    def test_reference_is_read_once_per_pipeline_and_reread_when_changed(self, tmp_path, monkeypatch):
        """Wiederholte Aufrufe (viele kleine Anfragen gegen ein Pipeline-Objekt)
        lesen die Referenz nicht jedes Mal neu; eine geänderte Datei schon."""
        import os
        tmp, out, raw = _dataprep(tmp_path / "a", geo="kgs8", dt=None)
        pre = _pre(out)
        calls = []
        real = pd.read_parquet
        monkeypatch.setattr(pd, "read_parquet", lambda p, *a, **k: (calls.append(str(p)), real(p, *a, **k))[1])
        cache = {}
        a1, _ = apply_enrichment_plan(_score_input(raw), pre.enrichment_plan, pre.feature_columns, cache=cache)
        a2, _ = apply_enrichment_plan(_score_input(raw).iloc[:5], pre.enrichment_plan, pre.feature_columns, cache=cache)
        assert len([c for c in calls if c.endswith("refk.parquet")]) == 1
        assert list(a2["GEO_WERT"]) == list(a1["GEO_WERT"].iloc[:5])
        ref = real(tmp / "refk.parquet")
        ref["GEO_WERT"] = ref["GEO_WERT"] + 1000
        ref.to_parquet(tmp / "refk.parquet")
        os.utime(tmp / "refk.parquet", (1_900_000_000, 1_900_000_000))        # sicher andere Änderungszeit
        a3, _ = apply_enrichment_plan(_score_input(raw), pre.enrichment_plan, pre.feature_columns, cache=cache)
        assert len([c for c in calls if c.endswith("refk.parquet")]) == 2 and len(cache) == 1
        assert a3["GEO_WERT"].iloc[0] == a1["GEO_WERT"].iloc[0] + 1000
        # ohne Cache: jedes Mal lesen (Standard für Einmal-Läufe)
        apply_enrichment_plan(_score_input(raw), pre.enrichment_plan, pre.feature_columns)
        assert len([c for c in calls if c.endswith("refk.parquet")]) == 3

    def test_unmatched_share_is_exact_and_compared_with_training(self, tmp_path, caplog):
        """Der Anteil ohne Treffer kommt exakt aus dem Join. Früher wurde er aus leeren
        Werten geschätzt — trägt die Referenz für einen GETROFFENEN Schlüssel eine Lücke
        (in Regionaldaten üblich), meldete das Monitoring 50 % statt 16,7 %."""
        tmp, out, raw = _dataprep(tmp_path / "a", geo="kgs8", dt=None)
        pre = _pre(out)
        assert pre.enrichment_plan["geo"]["train_match_rate"] == pytest.approx(5 / 6, abs=1e-4)
        assert describe_plan(pre.enrichment_plan, pre.feature_columns)["geo_match_rate_training"] == pytest.approx(5 / 6, abs=1e-4)
        ref = pd.read_parquet(tmp / "refk.parquet")
        ref.loc[ref["KGS8"] == "09162000", "GEO_WERT"] = np.nan
        ref.to_parquet(tmp / "refk_luecke.parquet")
        log = logging.getLogger("rubin.production")
        with caplog.at_level(logging.WARNING):
            _, rep = apply_enrichment_plan(_score_input(raw), pre.enrichment_plan, pre.feature_columns, logger=log,
                                           overrides={"kgs8_file": str(tmp / "refk_luecke.parquet")})
        assert rep["geo"]["rows_without_match"] == pytest.approx(1 / 6, abs=1e-6)
        assert rep["geo"]["rows_without_match_training"] == pytest.approx(1 / 6, abs=1e-4)
        assert not any("im Training" in r.getMessage() for r in caplog.records)      # wie im Training → still
        # Schlüssel im Scoring-Input zur Hälfte kaputt → deutlich mehr ohne Treffer als im Training → Warnung
        bad = _score_input(raw)
        bad.loc[bad.index[::2], "KGS8"] = "unbekannt"
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            _, rep = apply_enrichment_plan(bad, pre.enrichment_plan, pre.feature_columns, logger=log)
        assert rep["geo"]["rows_without_match"] > 0.5
        assert any("im Training" in r.getMessage() and "ohne Treffer" in r.getMessage() for r in caplog.records)
        # einzelne Anfragen (API) sagen nichts aus → keine Warnung
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            apply_enrichment_plan(bad.iloc[[0]], pre.enrichment_plan, pre.feature_columns, logger=log)
        assert not any("im Training" in r.getMessage() for r in caplog.records)

    def test_empty_input_gives_a_json_safe_report(self, tmp_path):
        _, out, raw = _dataprep(tmp_path / "a")
        pre = _pre(out)
        df, rep = apply_enrichment_plan(_score_input(raw).iloc[0:0], pre.enrichment_plan, pre.feature_columns)
        assert len(df) == 0 and "GEO_WERT" in df.columns and rep["geo"]["rows_without_match"] is None
        json.dumps(rep, allow_nan=False)

    def test_fixed_run_date_is_flagged(self, tmp_path, caplog):
        """Ein in der Scoring-Config vergessenes run_date würde Monat/Quartal dauerhaft
        einfrieren — Warnung im Log, Kennzeichen im Monitoring."""
        _, out, raw = _dataprep(tmp_path / "a", geo=None, dt="batch")
        pre = _pre(out)
        inp = _score_input(raw).drop(columns=["BESUCH_TS"])
        log = logging.getLogger("rubin.production")
        with caplog.at_level(logging.WARNING):
            _, rep = apply_enrichment_plan(inp, pre.enrichment_plan, pre.feature_columns, logger=log,
                                           overrides={"run_date": "2001-02-03"})
        assert rep["datetime"]["run_date_fixed"] is True
        assert any("Laufdatum fest vorgegeben" in r.getMessage() for r in caplog.records)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            _, rep = apply_enrichment_plan(inp, pre.enrichment_plan, pre.feature_columns, logger=log)
        assert rep["datetime"]["run_date_fixed"] is False
        assert not any("Laufdatum fest vorgegeben" in r.getMessage() for r in caplog.records)

    def test_run_date_accepts_date_objects_from_yaml(self, tmp_path):
        import datetime as _dt
        _, out, raw = _dataprep(tmp_path / "a", geo=None, dt="batch")
        pre = _pre(out)
        loaded = yaml.safe_load("run_date: 2027-08-03")              # unquotiert → datetime.date
        assert isinstance(loaded["run_date"], _dt.date)
        df, rep = apply_enrichment_plan(_score_input(raw), pre.enrichment_plan, pre.feature_columns, overrides=loaded)
        assert set(df["BESUCH_TS_MONTH"]) == {8.0} and rep["datetime"]["run_date"] == "2027-08-03"

    def test_unreadable_run_date_gives_clear_message(self, tmp_path):
        _, out, raw = _dataprep(tmp_path / "a", geo=None, dt="batch")
        pre = _pre(out)
        with pytest.raises(ValueError, match="kein lesbares Datum"):
            apply_enrichment_plan(_score_input(raw), pre.enrichment_plan, pre.feature_columns,
                                  overrides={"run_date": "17. Mai"})

    def test_plan_from_newer_version_is_rejected(self, tmp_path):
        _, out, raw = _dataprep(tmp_path / "a", geo="kgs8", dt=None)
        pre = _pre(out)
        plan = dict(pre.enrichment_plan, version=99)
        with pytest.raises(ValueError, match="rubin aktualisieren"):
            apply_enrichment_plan(_score_input(raw), plan, pre.feature_columns)


# ─────────────────────────────────────────────────────────────────────────
# End-to-End über den Produktions-Einstieg
# ─────────────────────────────────────────────────────────────────────────
pytest.importorskip("econml")
pytest.importorskip("pyreadstat")


def _versions():
    import importlib.metadata as md
    out = {}
    for p in ("econml", "lightgbm", "catboost", "scikit-learn", "pandas", "numpy"):
        try:
            out[p] = md.version(p)
        except Exception:
            pass
    return out


def _bundle(root, out, mode_dt):
    """Modell auf den DataPrep-Features fitten und als Bundle ablegen —
    mit dem ECHTEN preprocessor.pkl der Datenvorbereitung."""
    from econml.metalearners import TLearner
    from lightgbm import LGBMRegressor
    from rubin.training import _predict_effect
    from rubin.utils.categorical_patch import patch_categorical_features

    Xp = pd.read_parquet(out / "X.parquet")
    T = pd.read_parquet(out / "T.parquet").iloc[:, 0].to_numpy()
    y = pd.read_parquet(out / "Y.parquet").iloc[:, 0].to_numpy().astype(float)
    y = y + 0.01 * pd.to_numeric(Xp["GEO_WERT"], errors="coerce").fillna(0).to_numpy() * T
    if mode_dt:
        y = y + 0.05 * Xp["BESUCH_TS_MONTH"].to_numpy() * T
    # NOHIT-Zeilen tragen NaN in GEO_WERT (keine Fill-Strategie konfiguriert) — LightGBM kann das.
    tl = TLearner(models=LGBMRegressor(n_estimators=25, num_leaves=7, min_child_samples=5, verbose=-1),
                  allow_missing=True)
    with patch_categorical_features(Xp, base_learner_type="lgbm"):
        tl.fit(y, T, X=Xp)
        ref = np.asarray(_predict_effect(tl, Xp), dtype=float)
    bundle = root / "bundle"
    (bundle / "models").mkdir(parents=True)
    pickle.dump(pickle.load(open(out / "preprocessor.pkl", "rb")), open(bundle / "preprocessor.pkl", "wb"))
    pickle.dump(tl, open(bundle / "models" / "TL.pkl", "wb"))
    json.dump(json.load(open(out / "dtypes.json")), open(bundle / "dtypes.json", "w"))
    json.dump({"models": ["TL"], "champion": "TL", "treatment_type": "binary", "n_treatment_arms": 2,
               "reference_group": 0, "selected_feature_columns": list(Xp.columns),
               "base_learner": {"type": "lgbm"}, "ml_package_versions": _versions()},
              open(bundle / "metadata.json", "w"))
    return bundle, ref


def _run_scoring(root, bundle, inp, **cfg_extra):
    from run_scoring import load_scoring_config, run_scoring
    import pyreadstat

    inp.to_parquet(root / "score_in.parquet")
    cfg = {"name": "enr", "bundle": str(bundle), "input": {"path": str(root / "score_in.parquet")},
           "id_columns": ["ID"], "output": {"xpt_path": str(root / "out.xpt")},
           "scoring": {"round_decimals": None, "score_p_model": "TL"},
           "monitoring": {"dir": str(root / "mon")}}
    cfg.update(cfg_extra)
    (root / "s.yml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run_scoring(load_scoring_config(str(root / "s.yml")))
    res, _ = pyreadstat.read_xport(str(root / "out.xpt"))
    mon = json.load(open(sorted((root / "mon").glob("*_latest.json"))[-1]))
    return res.sort_values("ID").reset_index(drop=True), mon


class TestEndToEndScoring:
    def test_raw_input_scores_exactly_like_training_features(self, tmp_path):
        tmp, out, raw = _dataprep(tmp_path / "dp")
        bundle, ref = _bundle(tmp_path, out, mode_dt=True)
        inp = _score_input(raw)
        inp.insert(0, "ID", np.arange(len(inp)))
        inp["UNBENUTZT"] = "x"
        res, mon = _run_scoring(tmp_path, bundle, inp)
        np.testing.assert_allclose(res["SCORE_P"].to_numpy(), ref, atol=1e-9)
        enr = mon["preprocessing"]["enrichment"]
        assert enr["applied"] and enr["geo"]["status"] == "angespielt"
        assert len(enr["datetime"]["features_created"]) == 4
        assert mon["preprocessing"]["missing_expected_columns"] == []       # nichts als NaN ergänzt
        assert mon["input"]["column_pruning"] is True                        # Schlüssel trotz Pruning gelesen
        assert mon["preprocessing"]["extra_input_columns_dropped"] == 0      # Schlüssel/Zeitstempel sind keine Extras
        # ohne Pruning wird die ungenutzte Spalte gelesen und als (einziges) Extra gezählt
        _, mon2 = _run_scoring(tmp_path, bundle, inp, input={"path": str(tmp_path / "score_in.parquet"),
                                                            "pull_only_needed_columns": False})
        assert mon2["preprocessing"]["extra_input_columns_dropped"] == 1

    def test_wrong_column_case_still_aborts_instead_of_nan_scores(self, tmp_path):
        """Die Anreicherung findet ihre Schlüssel unabhängig von der Schreibweise.
        Das darf die bestehende Schutzprüfung nicht aushebeln: Fehlen ALLE
        übrigen Features (Schreibweise/falsche Tabelle), bricht der Lauf ab,
        statt sie als NaN zu ergänzen."""
        tmp, out, raw = _dataprep(tmp_path / "dp")
        bundle, _ = _bundle(tmp_path, out, mode_dt=True)
        inp = _score_input(raw)
        inp.columns = [c.lower() for c in inp.columns]          # uppercase_columns vergessen
        inp.insert(0, "ID", np.arange(len(inp)))
        with pytest.raises(ValueError, match="KEINE der vom Bundle erwarteten Feature-Spalten"):
            _run_scoring(tmp_path, bundle, inp, input={"path": str(tmp_path / "score_in.parquet"),
                                                       "pull_only_needed_columns": False})
        # mit der passenden Einstellung läuft derselbe Input durch — und nichts wird als NaN ergänzt
        res, mon = _run_scoring(tmp_path, bundle, inp, id_columns=["ID"],
                                input={"path": str(tmp_path / "score_in.parquet"), "uppercase_columns": True})
        assert mon["preprocessing"]["missing_expected_columns"] == [] and len(res) == len(raw)

    def test_missing_key_aborts_the_scoring_job(self, tmp_path):
        tmp, out, raw = _dataprep(tmp_path / "dp")
        bundle, _ = _bundle(tmp_path, out, mode_dt=True)
        inp = _score_input(raw).drop(columns=["KGS8"])
        inp.insert(0, "ID", np.arange(len(inp)))
        with pytest.raises(ValueError, match="Schlüsselspalte"):
            _run_scoring(tmp_path, bundle, inp)
        assert not (tmp_path / "out.xpt").exists()

    def test_batch_bundle_scores_with_run_date_from_config(self, tmp_path):
        tmp, out, raw = _dataprep(tmp_path / "dp", dt="batch")
        bundle, _ = _bundle(tmp_path, out, mode_dt=True)
        inp = _score_input(raw).drop(columns=["BESUCH_TS"])
        inp.insert(0, "ID", np.arange(len(inp)))
        res_mai, mon = _run_scoring(tmp_path, bundle, inp, enrichment={"run_date": "2027-05-17"})
        assert mon["preprocessing"]["enrichment"]["datetime"]["run_date"] == "2027-05-17"
        res_dez, _ = _run_scoring(tmp_path, bundle, inp, enrichment={"run_date": "2027-12-01"})
        assert np.isfinite(res_mai["SCORE_P"]).all()
        assert not np.allclose(res_mai["SCORE_P"], res_dez["SCORE_P"])       # Monat wirkt tatsächlich

    def test_production_pipeline_score_enriches_too(self, tmp_path):
        """Auch der direkte Weg (ProductionPipeline.score / run_production.py)
        reichert an, statt am Feature-Guard zu scheitern."""
        from rubin.pipelines.production_pipeline import ProductionPipeline
        tmp, out, raw = _dataprep(tmp_path / "dp")
        bundle, ref = _bundle(tmp_path, out, mode_dt=True)
        json.dump({**json.load(open(bundle / "metadata.json")),
                   "feature_columns": list(pd.read_parquet(out / "X.parquet").columns)},
                  open(bundle / "metadata.json", "w"))
        pipe = ProductionPipeline(str(bundle))
        res = pipe.score(_score_input(raw), model_names=["TL"])
        got = np.asarray(res.cate.iloc[:, 0], dtype=float)
        np.testing.assert_allclose(got, ref, atol=1e-9)
        assert pipe.last_enrichment_report["applied"] is True
        # Eingangs-Index bleibt erhalten; Overrides/Laufdatum sind am Objekt setzbar
        raw_idx = _score_input(raw)
        raw_idx.index = [f"K{i}" for i in range(len(raw_idx))]
        assert list(pipe.score(raw_idx, model_names=["TL"]).cate.index) == list(raw_idx.index)
        assert pipe.enrichment_overrides is None and pipe.enrichment_run_date is None

    def test_lowercase_input_with_precomputed_column(self, tmp_path):
        """Klein geschriebener Input, der die Geo-Spalte schon fertig mitbringt UND die
        Schlüssel enthält (typisch für Tabellen, die früher vorab angespielt wurden):
        Die Schreibweise wird VOR der Anreicherung angeglichen, die fertige Spalte gewinnt.
        Früher entstand die Spalte ein zweites Mal → doppelter Spaltenname → kryptischer
        Abbruch ('DataFrame' object has no attribute 'dtype')."""
        from rubin.pipelines.production_pipeline import ProductionPipeline
        tmp, out, raw = _dataprep(tmp_path / "dp")
        bundle, ref = _bundle(tmp_path, out, mode_dt=True)
        json.dump({**json.load(open(bundle / "metadata.json")),
                   "feature_columns": list(pd.read_parquet(out / "X.parquet").columns)},
                  open(bundle / "metadata.json", "w"))
        pipe = ProductionPipeline(str(bundle))
        upper = _score_input(raw)
        upper["GEO_WERT"] = 7.0                                    # fertig mitgeliefert, bewusst ≠ Referenz
        want = np.asarray(pipe.score(upper, model_names=["TL"]).cate.iloc[:, 0], dtype=float)
        assert not np.allclose(want, ref)                           # der mitgelieferte Wert wirkt
        got = np.asarray(pipe.score(upper.rename(columns=str.lower), model_names=["TL"]).cate.iloc[:, 0], dtype=float)
        np.testing.assert_allclose(got, want, atol=1e-12)
        # ohne fertige Spalte: klein geschriebene Rohdaten scoren wie das Training
        low = np.asarray(pipe.score(_score_input(raw).rename(columns=str.lower), model_names=["TL"]).cate.iloc[:, 0],
                         dtype=float)
        np.testing.assert_allclose(low, ref, atol=1e-9)

    def test_job_start_is_the_run_date_of_the_whole_job(self, tmp_path, monkeypatch, caplog):
        """Batch: Das Laufdatum ist der Startzeitpunkt des Jobs (Europe/Berlin) — nicht der
        Moment, in dem ein einzelner Score angereichert wird. Sonst bekämen bei einem Lauf
        über Mitternacht am Monatsende zwei Scores desselben Jobs verschiedene Monate."""
        import datetime as _dt
        import run_scoring as RS
        tmp, out, raw = _dataprep(tmp_path / "dp", dt="batch")
        pre = _pre(out)
        start = _dt.datetime(2027, 1, 31, 23, 30, tzinfo=_dt.timezone.utc)     # = 1. Februar 00:30 in Berlin
        inp = _score_input(raw).drop(columns=["BESUCH_TS"])
        log = logging.getLogger("rubin.production")
        with caplog.at_level(logging.WARNING):
            df, rep = apply_enrichment_plan(inp, pre.enrichment_plan, pre.feature_columns,
                                            default_run_date=start, logger=log)
        assert rep["datetime"]["run_date"] == "2027-02-01" and rep["datetime"]["run_date_fixed"] is False
        assert set(df["BESUCH_TS_MONTH"]) == {2.0}
        assert not any("fest vorgegeben" in r.getMessage() for r in caplog.records)
        # ausdrückliche Vorgabe gewinnt und wird gegen den Job-Start gemeldet
        with caplog.at_level(logging.WARNING):
            _, rep = apply_enrichment_plan(inp, pre.enrichment_plan, pre.feature_columns, default_run_date=start,
                                           overrides={"run_date": "2027-01-31"}, logger=log)
        assert rep["datetime"]["run_date"] == "2027-01-31" and rep["datetime"]["run_date_fixed"] is True
        assert any("fest vorgegeben (2027-01-31), heute ist 2027-02-01" in r.getMessage() for r in caplog.records)

        # der Runner reicht seinen Startzeitpunkt durch
        class _Clock(_dt.datetime):
            @classmethod
            def now(cls, tz=None):
                return start if tz is not None else start.replace(tzinfo=None)

        monkeypatch.setattr(RS, "datetime", _Clock)
        bundle, _ = _bundle(tmp_path, out, mode_dt=True)
        inp.insert(0, "ID", np.arange(len(inp)))
        _, mon = _run_scoring(tmp_path, bundle, inp)
        assert mon["preprocessing"]["enrichment"]["datetime"]["run_date"] == "2027-02-01"
        assert mon["preprocessing"]["enrichment"]["datetime"]["run_date_fixed"] is False

    def test_explain_runner_enriches_raw_input(self, tmp_path, monkeypatch):
        """run_explain.py auf Rohdaten: Geo-/Zeit-Features werden erzeugt statt als
        NaN ergänzt; fehlt der Schlüssel, bricht es ab."""
        pytest.importorskip("shap")
        import run_explain
        tmp, out, raw = _dataprep(tmp_path / "dp")
        bundle, _ = _bundle(tmp_path, out, mode_dt=True)
        json.dump({"champion": "TL", "models": [{"name": "TL", "artifact_path": "models/TL.pkl", "metrics": {}}]},
                  open(bundle / "model_registry.json", "w"))
        seen = {}
        real_transform = type(_pre(out)).transform

        def spy(self, X):
            seen["cols"] = list(X.columns)
            seen["geo_nan"] = float(pd.to_numeric(X["GEO_WERT"], errors="coerce").isna().mean())
            return real_transform(self, X)

        monkeypatch.setattr(type(_pre(out)), "transform", spy)
        _score_input(raw).to_parquet(tmp_path / "x.parquet")
        monkeypatch.setattr(sys, "argv", ["run_explain.py", "--bundle", str(bundle), "--x", str(tmp_path / "x.parquet"),
                                          "--out-dir", str(tmp_path / "expl"), "--model-name", "TL", "--sample-size", "60"])
        run_explain.main()
        assert (tmp_path / "expl" / "INDEX.json").is_file()
        assert "GEO_WERT" in seen["cols"] and "BESUCH_TS_MONTH" in seen["cols"]
        assert seen["geo_nan"] == pytest.approx(1 / 6, abs=1e-6)             # nur die NOHIT-Zeilen
        _score_input(raw).drop(columns=["PLZ"]).to_parquet(tmp_path / "x2.parquet")
        monkeypatch.setattr(sys, "argv", ["run_explain.py", "--bundle", str(bundle), "--x", str(tmp_path / "x2.parquet"),
                                          "--out-dir", str(tmp_path / "expl2"), "--model-name", "TL"])
        with pytest.raises(ValueError, match="Schlüsselspalte"):
            run_explain.main()

    def test_explain_runner_takes_reference_paths_and_run_date(self, tmp_path, monkeypatch):
        """Gleiche Stellschrauben wie run_production: liegt die Referenz in der Umgebung
        woanders, muss auch die Erklärung laufen können; Batch-Zeitfeatures folgen --run-date."""
        pytest.importorskip("shap")
        import run_explain
        tmp, out, raw = _dataprep(tmp_path / "dp", dt="batch")
        bundle, _ = _bundle(tmp_path, out, mode_dt=True)
        moved = tmp_path / "ablage"
        moved.mkdir()
        (tmp / "refk.parquet").rename(moved / "k.parquet")
        (tmp / "refp.parquet").rename(moved / "p.parquet")
        seen = {}
        real_transform = type(_pre(out)).transform

        def spy(self, X):
            seen["months"] = set(X["BESUCH_TS_MONTH"])
            seen["geo_nan"] = float(pd.to_numeric(X["GEO_WERT"], errors="coerce").isna().mean())
            return real_transform(self, X)

        monkeypatch.setattr(type(_pre(out)), "transform", spy)
        _score_input(raw).drop(columns=["BESUCH_TS"]).to_parquet(tmp_path / "x.parquet")
        base = ["run_explain.py", "--bundle", str(bundle), "--x", str(tmp_path / "x.parquet"),
                "--out-dir", str(tmp_path / "expl"), "--model-name", "TL", "--sample-size", "60"]
        monkeypatch.setattr(sys, "argv", base)
        with pytest.raises(ValueError, match="run_explain.py: --kgs8-file"):   # Meldung nennt den Ausweg
            run_explain.main()
        monkeypatch.setattr(sys, "argv", base + ["--kgs8-file", str(moved / "k.parquet"),
                                                 "--plz-file", str(moved / "p.parquet"), "--run-date", "2027-05-17"])
        run_explain.main()
        assert seen["months"] == {5.0} and seen["geo_nan"] == pytest.approx(1 / 6, abs=1e-6)

    def test_run_production_cli_passes_overrides(self, tmp_path, monkeypatch):
        import run_production
        tmp, out, raw = _dataprep(tmp_path / "dp", dt="batch")
        bundle, _ = _bundle(tmp_path, out, mode_dt=True)
        json.dump({**json.load(open(bundle / "metadata.json")),
                   "feature_columns": list(pd.read_parquet(out / "X.parquet").columns)},
                  open(bundle / "metadata.json", "w"))
        moved = tmp_path / "ablage"
        moved.mkdir()
        (tmp / "refk.parquet").rename(moved / "k.parquet")
        (tmp / "refp.parquet").rename(moved / "p.parquet")
        _score_input(raw).drop(columns=["BESUCH_TS"]).to_parquet(tmp_path / "x.parquet")
        monkeypatch.setattr(sys, "argv", [
            "run_production.py", "--bundle", str(bundle), "--x", str(tmp_path / "x.parquet"),
            "--out", str(tmp_path / "scores.csv"), "--model-name", "TL",
            "--kgs8-file", str(moved / "k.parquet"), "--plz-file", str(moved / "p.parquet"),
            "--run-date", "2027-05-17"])
        run_production.main()
        got = pd.read_csv(tmp_path / "scores.csv")
        num = got.select_dtypes(include="number")
        assert len(got) == len(raw) and num.shape[1] >= 1 and np.isfinite(num.to_numpy()).all()


class TestSaspyFlow:
    def test_keep_excludes_enriched_columns_and_scores_match(self, tmp_path, monkeypatch):
        """SAS bricht einen Pull mit keep= auf nicht vorhandene Variablen ab. Die
        erst im Scoring erzeugten Spalten dürfen deshalb NICHT angefordert werden,
        die Rohspalten (Schlüssel, Zeitstempel) dagegen schon."""
        from run_scoring_saspy import load_saspy_scoring_config, run_scoring_saspy
        from tests.test_run_scoring_saspy import FakeSASsession, _install_fake_saspy

        class StrictSAS(FakeSASsession):
            def sd2df(self, table, libref, dsopts=None, **kw):
                keep = (dsopts or {}).get("keep")
                if keep:
                    unknown = {c.upper() for c in keep.split()} - {c.upper() for c in self._source.columns}
                    assert not unknown, f"SAS: Variable(n) nicht gefunden: {sorted(unknown)}"
                return super().sd2df(table, libref, dsopts=dsopts, **kw)

        tmp, out, raw = _dataprep(tmp_path / "dp")
        bundle, ref = _bundle(tmp_path, out, mode_dt=True)
        src = _score_input(raw)
        src.insert(0, "KUNDE_ID", np.arange(len(src)))
        src["BREITE_TABELLE_EXTRA"] = 1.0
        fake = StrictSAS(src)
        _install_fake_saspy(monkeypatch, fake)
        cfg = {"name": "enr_sas", "bundle": str(bundle), "saspy": {"cfgname": "t"},
               "input": {"libref": "SCORING", "table": "eingang", "chunk_size": 1000},
               "id_columns": ["KUNDE_ID"],
               "scoring": {"score_p_model": "TL", "score_b_model": None, "round_decimals": None},
               "output": {"libref": "SCOREOUT", "table": "kausalscore"},
               "monitoring": {"dir": str(tmp_path / "mon")}}
        (tmp_path / "sas.yml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        run_scoring_saspy(load_saspy_scoring_config(str(tmp_path / "sas.yml")))

        kept = set(fake.last_dsopts["keep"].split())
        assert {"KGS8", "PLZ", "BESUCH_TS", "ALTER", "KUNDE_ID"} <= kept
        assert not kept & {"GEO_WERT", "GEO_SOURCE", "BESUCH_TS_MONTH", "BREITE_TABELLE_EXTRA"}
        written = pd.concat(fake.written, ignore_index=True).sort_values("KUNDE_ID")
        np.testing.assert_allclose(written["SCORE_P"].to_numpy(dtype=float), ref, atol=1e-9)

    @staticmethod
    def _sas_run(tmp_path, monkeypatch, bundle, src, name):
        """saspy-Lauf gegen eine strenge Fake-Session, die — wie echtes SAS — die
        Spaltenliste der Tabelle per PROC CONTENTS liefert und keep= auf unbekannte
        Variablen mit einem Fehler quittiert."""
        from run_scoring_saspy import load_saspy_scoring_config, run_scoring_saspy
        from tests.test_run_scoring_saspy import FakeSASsession, _install_fake_saspy

        class SASWithContents(FakeSASsession):
            def sd2df(self, table, libref, dsopts=None, **kw):
                if str(table).lower() == "_rubin_cols":
                    return pd.DataFrame({"NAME": list(self._source.columns)})
                keep = (dsopts or {}).get("keep")
                if keep:
                    unknown = {c.upper() for c in keep.split()} - {c.upper() for c in self._source.columns}
                    assert not unknown, f"SAS: Variable(n) nicht gefunden: {sorted(unknown)}"
                return super().sd2df(table, libref, dsopts=dsopts, **kw)

        fake = SASWithContents(src)
        _install_fake_saspy(monkeypatch, fake)
        cfg = {"name": name, "bundle": str(bundle), "saspy": {"cfgname": "t"},
               "input": {"libref": "SCORING", "table": "eingang", "chunk_size": 1000},
               "id_columns": ["KUNDE_ID"],
               "scoring": {"score_p_model": "TL", "score_b_model": None, "round_decimals": None},
               "output": {"libref": "SCOREOUT", "table": "kausalscore"},
               "monitoring": {"dir": str(tmp_path / f"mon_{name}")}}
        (tmp_path / f"{name}.yml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        run_scoring_saspy(load_saspy_scoring_config(str(tmp_path / f"{name}.yml")))
        kept = set(fake.last_dsopts["keep"].split())
        written = pd.concat(fake.written, ignore_index=True).sort_values("KUNDE_ID")
        return kept, written["SCORE_P"].to_numpy(dtype=float), fake

    def test_table_with_finished_columns_wins_like_in_the_file_flow(self, tmp_path, monkeypatch):
        """Übergang bei bestehenden SAS-Strecken: Die Eingangstabelle trägt die Geo-Spalten
        noch fertig angespielt. Regel wie im Datei-Flow — Vorhandenes gewinnt. Vorher zog
        der Pull sie nie mit (immer neu aus der Referenz) und verlangte den Schlüssel per
        keep=, auch wenn die Tabelle ihn gar nicht hat (SAS-Abbruch)."""
        from rubin.pipelines.production_pipeline import ProductionPipeline
        tmp, out, raw = _dataprep(tmp_path / "dp")
        bundle, ref = _bundle(tmp_path, out, mode_dt=True)
        ready = _score_input(raw).drop(columns=["PLZ", "KGS8"])        # Zeit bleibt roh und wird abgeleitet
        ready.insert(0, "KUNDE_ID", np.arange(len(ready)))
        ready["GEO_WERT"] = 7.0                                       # fertig in der Tabelle, ≠ Referenz
        ready["GEO_SOURCE"] = "plz"
        kept, got, fake = self._sas_run(tmp_path, monkeypatch, bundle, ready, "fertig")
        assert {"GEO_WERT", "GEO_SOURCE", "BESUCH_TS", "ALTER", "KUNDE_ID"} <= kept
        assert not kept & {"PLZ", "KGS8", "BESUCH_TS_MONTH"}
        assert any("proc contents data=SCORING.eingang" in c for c in fake.submitted)
        pipe = ProductionPipeline(str(bundle))
        enriched, _ = pipe.apply_enrichment(ready.drop(columns=["KUNDE_ID"]))
        Xp = pipe.preprocessor.transform(pipe.prepare_input(enriched))
        from rubin.training import _predict_effect
        from rubin.utils.categorical_patch import patch_categorical_features
        with patch_categorical_features(Xp, base_learner_type="lgbm"):
            want = np.asarray(_predict_effect(pipe.models["TL"], Xp), dtype=float).ravel()
        np.testing.assert_allclose(got, want, atol=1e-9)
        assert not np.allclose(got, ref)                               # die Tabellenwerte wirken, nicht die Referenz

    def test_raw_table_scores_like_training_and_missing_key_is_named(self, tmp_path, monkeypatch):
        tmp, out, raw = _dataprep(tmp_path / "dp")
        bundle, ref = _bundle(tmp_path, out, mode_dt=True)
        src = _score_input(raw)
        src.insert(0, "KUNDE_ID", np.arange(len(src)))
        kept, got, _ = self._sas_run(tmp_path, monkeypatch, bundle, src, "roh")
        assert {"KGS8", "PLZ", "BESUCH_TS"} <= kept and not kept & {"GEO_WERT", "BESUCH_TS_MONTH"}
        np.testing.assert_allclose(got, ref, atol=1e-9)
        # Tabelle ohne Schlüssel und ohne fertige Spalten: klare Ursache statt SAS-Fehler beim Pull
        with pytest.raises(ValueError, match="Schlüsselspalte"):
            self._sas_run(tmp_path, monkeypatch, bundle, src.drop(columns=["PLZ"]), "ohne_plz")


class TestRealAnalysisExport:
    @staticmethod
    def _binary_dataprep(tmp):
        import tests.test_enrichment_replay as me
        orig = me._raw

        def raw_binary(n=900):
            d = orig(n)
            rng = np.random.default_rng(3)
            d["Y"] = (rng.random(n) < 0.25 + 0.2 * d["T"] * (d["PLZ"] == "80331")).astype(int)
            return d

        me._raw = raw_binary
        try:
            return _dataprep(tmp)
        finally:
            me._raw = orig

    @staticmethod
    def _analysis_config(tmp_path, out):
        cfg = {"mlflow": {"experiment_name": "t"}, "constants": {"SEED": 7, "work_dir": str(tmp_path / "runs")},
               "data_files": {"x_file": str(out / "X.parquet"), "t_file": str(out / "T.parquet"),
                              "y_file": str(out / "Y.parquet")},
               "models": {"models_to_train": ["SLearner", "TLearner"], "ensemble": False},
               "base_learner": {"type": "lgbm", "fixed_params": {"n_estimators": 20}},
               "tuning": {"enabled": False},
               "bundle": {"enabled": True, "base_dir": str(tmp_path / "bundles"), "bundle_id": "b1"}}
        (tmp_path / "a.yml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        return str(tmp_path / "a.yml")

    def test_export_warns_when_dataprep_predates_the_plan(self, tmp_path, caplog):
        """Übergang nach dem Update: X/Preprocessor stammen aus einer Datenvorbereitung VOR
        diesem Baustein (kein Plan), nur die Analyse läuft neu. Das Bundle nutzt dann Geo-/
        Zeit-Features, die das Scoring nicht aus Rohspalten erzeugen kann — der Export sagt es."""
        from rubin.pipelines.analysis_pipeline import AnalysisPipeline
        from rubin.pipelines.production_pipeline import ProductionPipeline
        from rubin.settings import load_config
        tmp, out, raw = self._binary_dataprep(tmp_path / "dp")
        pre = _pre(out)
        pre.enrichment_plan = None                                   # so sieht ein älterer DataPrep-Stand aus
        pickle.dump(pre, open(out / "preprocessor.pkl", "wb"))
        with caplog.at_level(logging.WARNING):
            AnalysisPipeline(load_config(self._analysis_config(tmp_path, out))).run()
        msgs = [r.getMessage() for r in caplog.records if "KEINEN Anreicherungs-Plan" in r.getMessage()]
        assert len(msgs) == 1 and "neu laufen lassen" in msgs[0]
        bundle = tmp_path / "bundles" / "b1"
        assert ProductionPipeline(str(bundle)).enrichment_plan is None
        assert json.load(open(bundle / "metadata.json"))["enrichment"] is None

    def test_dataprep_analysis_bundle_scoring_chain(self, tmp_path, caplog):
        """Die echte Kette: Datenvorbereitung → AnalysisPipeline mit Bundle-Export →
        run_scoring auf ROHDATEN. Das von der Analyse exportierte Bundle trägt den
        Plan, und die Scores sind exakt die des Champions auf den Trainings-Features."""
        from rubin.pipelines.analysis_pipeline import AnalysisPipeline
        from rubin.pipelines.production_pipeline import ProductionPipeline
        from rubin.settings import load_config
        from rubin.training import _predict_effect
        from rubin.utils.categorical_patch import patch_categorical_features

        tmp, out, raw = self._binary_dataprep(tmp_path / "dp")
        with caplog.at_level(logging.INFO):
            AnalysisPipeline(load_config(self._analysis_config(tmp_path, out))).run()
        assert any("Anreicherungs-Plan übernommen" in r.getMessage() for r in caplog.records)

        bundle = tmp_path / "bundles" / "b1"
        pipe = ProductionPipeline(str(bundle))
        assert set(pipe.enrichment_input_columns()) == {"KGS8", "PLZ", "BESUCH_TS"}
        meta = json.load(open(bundle / "metadata.json"))["enrichment"]          # lesbar, ohne den Pickle zu öffnen
        assert set(meta["input_columns_required"]) == {"KGS8", "PLZ", "BESUCH_TS"}
        assert meta["kgs8_file"].endswith("refk.parquet") and meta["geo_source_mode"] == "finer"
        assert meta["datetime_scoring_mode"] == "api" and "GEO_WERT" in meta["features_created"]
        assert meta["geo_match_rate_training"] == pytest.approx(5 / 6, abs=1e-4)
        Xb = pd.read_parquet(out / "X.parquet")[pipe.preprocessor.feature_columns]
        with patch_categorical_features(Xb, base_learner_type="lgbm"):
            ref = np.asarray(_predict_effect(pipe.models[pipe.champion_model_name], Xb), dtype=float).ravel()

        from run_scoring import load_scoring_config, run_scoring
        import pyreadstat
        inp = _score_input(raw)
        inp.insert(0, "ID", np.arange(len(inp)))
        inp.to_parquet(tmp_path / "in.parquet")
        sc = {"name": "real", "bundle": str(bundle), "input": {"path": str(tmp_path / "in.parquet")},
              "id_columns": ["ID"], "output": {"xpt_path": str(tmp_path / "o.xpt")},
              "scoring": {"round_decimals": None}, "monitoring": {"dir": str(tmp_path / "mon")}}
        (tmp_path / "s.yml").write_text(yaml.safe_dump(sc), encoding="utf-8")
        run_scoring(load_scoring_config(str(tmp_path / "s.yml")))
        res, _ = pyreadstat.read_xport(str(tmp_path / "o.xpt"))
        np.testing.assert_allclose(res.sort_values("ID")["SCORE_P"].to_numpy(), ref, atol=1e-9)
        mon = json.load(open(sorted((tmp_path / "mon").glob("*_latest.json"))[-1]))
        assert mon["preprocessing"]["missing_expected_columns"] == []
