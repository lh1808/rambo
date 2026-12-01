PLZ <-> KGS8 Zuordnungstabelle (m:n)
=====================================
Quelle: OpenPLZ API Data (github.com/openpotato/openplzapi.data),
        Datei src/de/osm/streets.updated.csv — Extrakt aus OpenStreetMap
        (germany-latest.osm.pbf, Geofabrik), 1,2 Mio Straßen mit PLZ und
        8-stelligem Regionalschlüssel (= KGS8/AGS).
Lizenz der Quelldaten: OpenStreetMap-Daten, ODbL (Open Database License).
Erzeugt: 2026-12-01, Aggregation der Straßen auf distinct (PLZ, KGS8)-Paare.

Spalten:
  PLZ            5-stellig, zero-gepaddet (String!)
  KGS8           8-stellig, zero-gepaddet (String!)
  n_streets      Anzahl OSM-Straßen des Paars (Gewichts-/Relevanz-Proxy)
  share_in_plz   Anteil des Paars an allen Straßen der PLZ
  share_in_kgs8  Anteil des Paars an allen Straßen der Gemeinde
  n_kgs8_je_plz  wie viele Gemeinden diese PLZ überspannt (rauschbereinigt:
                 Partner zählt ab 3 Straßen oder 1% Anteil)
  n_plz_je_kgs8  wie viele PLZ diese Gemeinde hat (rauschbereinigt)
  finer_source   welche Ebene lokal feiner ist: plz | kgs8 | tie
                 (plz wenn n_plz_je_kgs8 > n_kgs8_je_plz, kgs8 umgekehrt)

Eckdaten: 12.819 Paare, 8.159 PLZ, 10.712 KGS8.
Validierung: München 09162000 = 75 PLZ (alle plz-finer), Berlin = 191 PLZ,
PLZ 54636 (Eifel) überspannt 39 Gemeinden (kgs8-finer); führende Nullen ok.
550 KGS8 haben mehrere PLZ (Städte); 1.453 PLZ überspannen mehrere KGS8 (Land);
Rest ist 1:1 (tie).
