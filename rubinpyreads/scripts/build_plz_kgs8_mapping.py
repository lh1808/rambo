#!/usr/bin/env python3
"""Baut die mitgelieferte PLZ↔KGS8-Zuordnungstabelle neu auf.

Quelle: OpenPLZ API Data (github.com/openpotato/openplzapi.data) —
OpenStreetMap-Extrakt (ODbL) mit ~1,2 Mio deutschen Straßen, jede mit PLZ
und 8-stelligem Regionalschlüssel (= KGS8/AGS). Aggregation auf distinct
(PLZ, KGS8)-Paare mit Straßen-Gewicht; Rauschfilter: ein Partner zählt für
die Kardinalitäten erst ab 3 Straßen oder 1 % Anteil (einzelne OSM-Fehl-
zuordnungen erzeugen sonst falsche m:n-Beziehungen).

Nutzung (jährlicher Refresh wegen Gebietsreformen empfohlen):
    python scripts/build_plz_kgs8_mapping.py [--out rubin/data/geo/plz_kgs8_zuordnung.parquet]

Benötigt Netz-Zugriff auf github.com (flacher Clone, ~120 MB).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = "https://github.com/openpotato/openplzapi.data"
STREETS = "src/de/osm/streets.updated.csv"


def build(out_path: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["git", "clone", "--depth", "1", REPO, str(Path(td) / "d")], check=True)
        df = pd.read_csv(Path(td) / "d" / STREETS,
                         dtype={"PostalCode": str, "RegionalKey": str},
                         usecols=["PostalCode", "RegionalKey"]).dropna()
    df["PLZ"] = df["PostalCode"].str.strip().str.zfill(5)
    df["KGS8"] = df["RegionalKey"].str.strip().str.zfill(8)
    df = df[df["PLZ"].str.fullmatch(r"\d{5}") & df["KGS8"].str.fullmatch(r"\d{8}")]

    pairs = df.groupby(["PLZ", "KGS8"]).size().rename("n_streets").reset_index()
    pairs["share_in_plz"] = pairs["n_streets"] / pairs.groupby("PLZ")["n_streets"].transform("sum")
    pairs["share_in_kgs8"] = pairs["n_streets"] / pairs.groupby("KGS8")["n_streets"].transform("sum")

    rel = pairs[(pairs.n_streets >= 3) | (pairs.share_in_plz >= 0.01) | (pairs.share_in_kgs8 >= 0.01)]
    pairs = (pairs
             .merge(rel.groupby("PLZ")["KGS8"].nunique().rename("n_kgs8_je_plz"), on="PLZ", how="left")
             .merge(rel.groupby("KGS8")["PLZ"].nunique().rename("n_plz_je_kgs8"), on="KGS8", how="left"))
    pairs[["n_kgs8_je_plz", "n_plz_je_kgs8"]] = pairs[["n_kgs8_je_plz", "n_plz_je_kgs8"]].fillna(1).astype(int)
    pairs["finer_source"] = np.where(pairs.n_plz_je_kgs8 > pairs.n_kgs8_je_plz, "plz",
                              np.where(pairs.n_kgs8_je_plz > pairs.n_plz_je_kgs8, "kgs8", "tie"))
    pairs["built_at"] = _dt.date.today().isoformat()

    # Validierungs-Anker (brechen laut, wenn die Quelle kaputt ist)
    assert pairs.PLZ.nunique() > 7500, "zu wenige PLZ — Quelle unvollständig?"
    assert pairs.KGS8.nunique() > 9500, "zu wenige Gemeinden — Quelle unvollständig?"
    muc = pairs[pairs.KGS8 == "09162000"].PLZ.nunique()
    assert muc > 50, f"München hat nur {muc} PLZ — Quelle/Schlüssel prüfen"

    out = pairs[["PLZ", "KGS8", "n_streets", "share_in_plz", "share_in_kgs8",
                 "n_kgs8_je_plz", "n_plz_je_kgs8", "finer_source", "built_at"]].sort_values(["PLZ", "KGS8"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    print(f"geschrieben: {out_path} ({len(out)} Paare, {out.PLZ.nunique()} PLZ, "
          f"{out.KGS8.nunique()} KGS8; München-PLZ: {muc})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "rubin" / "data" / "geo" / "plz_kgs8_zuordnung.parquet"))
    args = ap.parse_args()
    try:
        build(Path(args.out))
    except subprocess.CalledProcessError:
        sys.exit("git clone fehlgeschlagen — Netz-Zugriff auf github.com nötig.")
