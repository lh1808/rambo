# production/ — Produktiv-Scoring

Generisches Scoring gegen ein rubin-Bundle mit SAS-Rückschreibung (XPT) und
Monitoring-JSON.

**Schritt-für-Schritt-Anleitung zur Produktivsetzung** (welche Dateien
anlegen/anpassen, Pflicht- vs. Kann-Felder, Erstlauf-Checkliste, Betrieb):
[PRODUKTIVSETZUNG.md](PRODUKTIVSETZUNG.md).

## Nutzung

**Ein Einstieg** (`run_scoring.py`), zwei Transporte — der `runner:`-Key der
Config entscheidet, saspy-Configs werden intern delegiert. Gleicher
Scoring-Kern (`score_dataframe`) für beide:

| `runner:` | Input | Output | Vorlage | Beispiel-Use-Case |
|---|---|---|---|---|
| `file` (Default) | Datei (parquet/csv/sas7bdat) | SAS-XPT (+ optional CSV) | `scoring_template_file.yml` | `scoring_hr.yml` |
| `saspy` | SAS-Library (via saspy `sd2df`) | SAS-Library (via `df2sd` + `PROC APPEND`) | `scoring_template_saspy.yml` | — |

Pro Use-Case entsteht eine `scoring_<usecase>.yml` in diesem Ordner als
Kopie der passenden Vorlage — versioniert und reviewbar wie Code. Die
Vorlagen kommentieren alle Optionen und markieren jedes Feld als PFLICHT
oder optional (mit Default).

**Output-Spalten** (beide Flows identisch, Reihenfolge per `column_order`):
die `id_columns` (unverändert durchgereicht) · `SCORE_P` (gewähltes
Hauptmodell; bei Multi-Treatment `SCORE_P1`, `SCORE_P2`, …) · optional
`SCORE_B` (Zweitmodell, z. B. Surrogate) · optional `CATE_<Name>` je
`extra_models`-Eintrag · die `meta_columns` (konstante Werte) · `TIMESTAMP`
(automatisch, Format per `timestamp_format`).

```bash
pixi run -e prod python production/run_scoring.py --config production/scoring_hr.yml
# Pfad-Overrides ohne Config-Änderung:
python production/run_scoring.py --config production/scoring_hr.yml \
    --input neuer_datensatz.parquet --bundle runs/bundles/<id> --output ziel.xpt
```

## Domino-Job

`run_scoring.sh` ist das generische Job-Einstiegsskript (Use-Cases über `SCORING_CONFIGS`): Master versioniert hier im
Repo, die **ausgeführte Kopie liegt auf dem Domino File System** (z. B.
`/mnt/Production/<usecase>/run_scoring.sh`) — nach Repo-Änderungen
dorthin synchronisieren. Ablauf: frischer Clone (pinnbar via `GIT_REF`,
für Prod-Läufe Tag/Commit statt `master` empfohlen) → pixi-Install
(`pixi install --frozen -e prod`: exakter Stand des **eingecheckten** `pixi.lock`,
ohne Re-Solve und ohne externe Mapping-/Repodata-Zugriffe; fehlt das Lockfile im
geklonten Stand, bricht das Skript mit klarer Meldung ab — ein Fallback-Resolve
auf dem Executor bräuchte u. a. das externe Conda↔PyPI-Mapping und scheiterte
dort früher mit Netzfehlern; kein `pixi add` auf dem Executor) →
Scoring-Schleife (ein eigener Python-Prozess pro Config; ein Einstieg —
`run_scoring.py` routet intern anhand des `runner:`-Keys). Parametrisierung über eine
**Job-Datei** (`production/jobs/job_<uc>.conf`, flache `KEY="wert"`-Syntax,
per `source` geladen; Flags als Test-Override, `--help` zeigt alle; Env wird
nicht gelesen). Läuft unter einem
Service-User: nur dessen SSH-Deploy-Key wird gebraucht, keine Git-Identity
(die ist nur für Commits nötig). `set -euo pipefail` propagiert jeden Fehler
als roten Domino-Job.

## Geo- und Zeit-Features

Bundles, deren Datenvorbereitung Regionaldaten angespielt (KGS8/PLZ) oder
Datetime-Features abgeleitet hat, tragen den Plan dieser Schritte. Das Scoring
wiederholt sie auf den **Rohspalten** des Inputs — der Input braucht also die
Schlüsselspalte(n) bzw. (bei API-Modellen) den Zeitstempel, nicht die fertigen
Features. Die Referenzdateien werden unter dem Pfad aus dem Bundle gelesen;
`enrichment.kgs8_file` / `enrichment.plz_file` überschreiben ihn. Batch-Modelle
nehmen Monat/Quartal aus dem Laufdatum des Jobs (`enrichment.run_date` für
Nachläufe). Fehlen Rohspalten oder passt die Referenz nicht zum Training, bricht
der Lauf ab. Ausführlich: `PRODUKTIVSETZUNG.md`, „Geo- und Zeit-Features im Scoring".

## Ablage-Konvention

- **XPT**: fester Zielpfad, wird bei jedem Lauf **überschrieben** — die
  Historisierung übernimmt das aufnehmende System.
- **Monitoring**: `<xpt-Verzeichnis>/monitoring/` (per `monitoring.dir`
  umlegbar). Pro Lauf eine zeitgestempelte JSON
  (`<name>_<YYYY-DDD>_<HHMMSS>.json`, bleibt liegen → Drift-Historie) plus
  eine überschriebene `<name>_latest.json` für schnellen Zugriff.

## Monitoring-Inhalt (pro Lauf)

Laufzeit/Zeitstempel; Input (Pfad, Zeilen, Spalten); Bundle (Champion,
Erstellzeitpunkt, ML-Paketversionen, Versions-Abweichungen zur Laufzeit);
Preprocessing (fehlende erwartete Spalten, verworfene Zusatzspalten,
Anreicherung: Geo-Anspielung/Datetime-Ableitung angewendet ja/nein, verwendete
Referenzdateien, Anteil Zeilen ohne Geo-Treffer, Laufdatum bei Batch-Zeitfeatures;
Inf→NaN-Zellen, **−1-Rate pro kategorialer Spalte** = Anteil im Training
unbekannter Ausprägungen/Missings, das direkteste Drift-Signal); Score-
Statistiken pro Spalte (min/p25/median/mean/p75/max/std, NaN-Anzahl);
Output-Details. Erhöhte −1-Raten (>1 %) werden zusätzlich als Warnung geloggt.

## saspy-Einstieg (SAS-Library → Bundle → SAS-Library)

Für Umgebungen, in denen Input und Output als SAS-Datasets in Libraries
liegen: `run_scoring_saspy.py` zieht die Tabelle gechunkt per `sd2df`
(`firstobs`/`obs`-Dataset-Optionen, optional `where`), scort gegen das
Bundle und schreibt gechunkt per `df2sd` + `PROC APPEND` zurück
(`write_mode: replace` löscht die Zieltabelle vorab, `append` hängt an).
Jeder `submit` wird auf `ERROR:` im SAS-Log geprüft und schlägt hart fehl.

```bash
pixi run -e prod scoring-saspy -- --config production/scoring_<usecase>.yml
# Overrides: --bundle <dir> --table-in <tabelle> --table-out <tabelle>
```

Voraussetzungen: `saspy` (im prod-Environment enthalten; pip:
`pip install -e ".[saspy]"`) und eine saspy-Verbindungskonfiguration
(`sascfg_personal.py`, siehe saspy-Doku) — der `cfgname` wird in der
Scoring-Config referenziert, Credentials gehören nicht in die Config.
Die Librefs (`input.libref`, `output.libref`) müssen in der SAS-Session
zugewiesen sein (z. B. per autoexec).

Kein XPT-Umweg: SAS-Datasets erlauben 32-Zeichen-Namen, die V5-Kürzung
des Datei-Einstiegs entfällt. Monitoring-JSON wird identisch geschrieben
(`monitoring.dir` ist hier Pflicht).


## Mehrere Kausalscores in einem Job

`run_scoring.sh` fährt beliebig viele Scores sequentiell — jeder in einem
**eigenen Python-Prozess**, sodass das Betriebssystem zwischen den Scores
sämtlichen Speicher freigibt (Modelle, Frames, Heap-Fragmentierung); ein
langer Multi-Score-Job kann dadurch nicht durch akkumulierte Zustände in
einen OOM laufen.

```bash
# Job-Definition in Domino (eine Zeile; alle Parameter in der Job-Datei):
bash production/run_scoring.sh production/jobs/job_ph.conf
# Job-Datei (production/jobs/job_<uc>.conf, KEY="wert"): SCORING_CONFIGS
# (Leerzeichen-Liste → gemischte file/saspy-Jobs möglich; Routing macht
# run_scoring.py anhand des runner:-Keys), GIT_REF, REQUIRE_PINNED_REF,
# CONTINUE_ON_ERROR (1 = alle versuchen, Exit ≠ 0 wenn einer scheitert).
# Lokaler Trockenlauf ohne Clone/Pixi:
#   bash production/run_scoring.sh production/jobs/job_<uc>.conf --skip-setup --run-cmd "python"
```

Unterschiedliche Feature-Teilmengen pro Score sind der Normalfall und
unproblematisch: Jeder Lauf liest über sein Bundle nur die benötigten
Spalten aus der Gesamttabelle (`input.pull_only_needed_columns`, Default an;
Datei-Flow: parquet `columns=`/csv `usecols=`, saspy-Flow: `keep=`-Option).

**Zwei Modi für mehrere Scores** — je nachdem, was teuer ist:
*Getrennte Configs* in `SCORING_CONFIGS` (ein Prozess pro Score) isolieren
Speicher maximal, laden die Quelle aber pro Score. Ist das **Laden** der
Engpass (große Datei, saspy-Transport) und die Quelle dieselbe, definiert
EINE Config eine **`scores:`-Liste**: ein Prozess lädt einmal (Spalten =
Union aller Bundle-Features + IDs) und verarbeitet pro Bundle
unterschiedlich — Preis: die Tabelle bleibt über alle Scores im Speicher.
Beide Modi sind kombinierbar (eine scores-Config ist ein Eintrag in
`SCORING_CONFIGS`). Details: Vorlagen und PRODUKTIVSETZUNG.md.
Fehlt eine erwartete Spalte im Input, taucht sie im Monitoring als
`missing_expected_columns` auf. Innerhalb eines Laufs werden die großen
Zwischenstände aktiv freigegeben (Eingabetabelle nach dem Scoren,
transformierte Feature-Matrix vor dem Output-Bau); Modell-Pickles werden
lazy geladen — nur Champion/Surrogate/extra_models, nicht das ganze Bundle.


## Modellauswahl (unabhängig vom Champion)

Welche Modelle scoren, bestimmt ausschließlich die YAML — der Champion ist
nur der Default-Alias: `scoring.score_p_model` und `scoring.score_b_model`
akzeptieren jeden Modellnamen aus dem Bundle (z. B. `Ensemble`, `DRLearner`,
`SurrogateTree`), `scoring.extra_models` ergänzt beliebig viele weitere als
`CATE_<Name>`-Spalten. Da der Bundle-Export immer alle trainierten Modelle
refittet und mitliefert, ist jeder Challenger direkt produktiv wählbar —
ohne Re-Export, ohne Champion-Wechsel. Die verfügbaren Namen stehen in
`model_registry.json`/`metadata.json` des Bundles und werden beim
Scoring-Start geloggt; ein unbekannter Name schlägt hart fehl und listet
die vorhandenen. Das Monitoring-JSON dokumentiert pro Lauf, welches Modell
hinter `SCORE_P`/`SCORE_B` stand.

## Design-Entscheidungen

Keine Batch-Skalierung (ein pro Lauf gefitteter Scaler würde Scores zwischen
Läufen unvergleichbar machen); nur Rundung (`round_decimals`). `SCORE_B` (Surrogate) ist optional. Fachliche
Sonderregeln (z. B. Einzelwert-Ersetzungen) gehören in DataPrep, nicht ins
Scoring — der Scoring-Input muss im selben Roh-Zustand ankommen wie der
DataPrep-Input beim Training.
