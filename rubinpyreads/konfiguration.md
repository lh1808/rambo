# Globale Konfiguration (config.yml)

In **rubin** wird das Verhalten der Analyse‑ und Production‑Pipelines über eine zentrale YAML‑Datei gesteuert
(`config.yml`). Ziel ist eine Konfiguration, die

- reproduzierbar (gleicher Run → gleiche Einstellungen),
- nachvollziehbar (jede Stellschraube ist dokumentiert),

bleibt.

## Grundprinzip: Was wird wo konfiguriert?

- **In `config.yml`** stehen alle fachlich/technisch sinnvollen Pipeline‑Einstellungen (Datenpfade, Feature‑Filter,
  Modellliste, Base‑Learner, Tuning, Champion‑Auswahl, Explainability‑Voreinstellungen, optionale lokale Outputs).
- **Auf der Kommandozeile** werden nur *Run‑Parameter* gesetzt, die typischerweise von Job zu Job variieren
  (Pfad zur Konfigdatei sowie optional gezielte Overrides wie Bundle‑Export oder Bundle‑Zielordner).

### Priorität (wichtig in der Praxis)

1. **Kommandozeile** (z. B. `--config`, `--bundle-dir`)  
2. **`config.yml`** (alle inhaltlichen Einstellungen, inkl. Bundle-Block)  
3. **Voreinstellungen in `settings.py`** (wenn ein Feld in der YAML fehlt)

## Minimales Beispiel

Hinweis zur Validierung

Die YAML wird beim Laden **strikt validiert**. Unbekannte Schlüssel (z. B. Tippfehler wie `baselearner` statt `base_learner`) führen zu einer klaren Fehlermeldung.
Das ist bewusst so gewählt, um stille Fehlkonfigurationen früh zu vermeiden.


```yaml
data_files:
  x_file: "data/X.parquet"
  t_file: "data/T.parquet"
  y_file: "data/Y.parquet"

mlflow:
  experiment_name: "rubin"

constants:
  SEED: 42
  tuning_seed: 18

models:
  models_to_train: ["SLearner", "TLearner"]

base_learner:
  type: "catboost"
  fixed_params: {}

tuning:
  enabled: false
  search_space: {}

selection:
  metric: "qini"
  higher_is_better: true
  manual_champion: null
```

---

# Referenz: Alle Konfigurationsbereiche

## `study_type` – Studientyp

```yaml
study_type: "rct"   # "rct" (Default) | "observational"
```

Bestimmt, ob die Daten aus einem randomisierten Experiment (RCT) oder aus Beobachtungsdaten stammen. Dies beeinflusst:

- **Modell-Empfehlungen:** Bei Beobachtungsdaten werden nur Modelle mit Confounding-Korrektur empfohlen (NonParamDML, ParamDML, DRLearner, CausalForestDML). SLearner, TLearner und CausalForest sind weiterhin auswählbar, aber ohne Confounding-Schutz.
- **Evaluationen:** Bei Beobachtungsdaten wird der naive Policy Value nicht berechnet (durch Selektionsbias verzerrt) und die Treatment Balance Curve übersprungen (zeigt nur Confounding-Muster). Die DR-korrigierten Policy Values aus dem DRTester bleiben verfügbar.
- **Propensity-Tuning & Training:** Bei RCT verfolgt rubin eine zweistufige Propensity-Strategie: (1) BLT tuned das Propensity-Modell mit 20 Trials als **Diagnose-Check** — Skill ≈ 0 bestätigt die Randomisierung. (2) Beim **Training** wird für alle Propensity-Rollen (`model_t`, `model_propensity`, `propensity_model`) ein `DummyClassifier(strategy="prior")` eingesetzt, der P(T|X) = mean(T) als Konstante vorhersagt. Dies verhindert Overfitting der Propensity auf Rauschen und garantiert unverzerrte DML-Residuen und DR-Gewichte. Details: siehe [Tuning-Dokumentation](tuning_optuna.md#propensity-tuning-bei-rct).
- **Report-Interpretation:** Angepasste Texte erklären, wie die Metriken im jeweiligen Kontext zu interpretieren sind.

Kein Modell wird blockiert — der Studientyp steuert Defaults, Warnungen und Evaluationen, nicht die Auswahl.

### Mechanismen der Confounding-Korrektur

| Modell | Mechanismus | Confounding-Korrektur |
|---|---|---|
| **NonParamDML, ParamDML** | Orthogonalisierung (Partialling-Out) | Nuisance-Residuen bereinigen Y und T um Kovariaten-Einfluss. CATE wird auf orthogonalisierten Residuen geschätzt. Doubly robust. |
| **DRLearner** | DR-Pseudo-Outcomes (AIPW) | Kombiniert Outcome- und Propensity-Schätzung zu einem doubly-robust Pseudo-Outcome. Konsistent bei Misspecification einer Nuisance-Stufe. |
| **CausalForestDML** | DML-Orthogonalisierung + Honest Splitting | Orthogonalisierte Residuen + Causal Forest mit ehrlicher Schätzung. Valide Konfidenzintervalle. |
| **XLearner** | Propensity-Gewichtung | CATE aus zwei Gruppen, gewichtet mit Propensity. Teilweise Korrektur, weniger robust als DML/DR. |
| **SLearner, TLearner, CausalForest** | Keine | Schätzen Korrelation, nicht Kausalität. Bei Beobachtungsdaten nur als Baseline geeignet. |

Referenzen: Chernozhukov et al. (2018) — DML, Kennedy (2023) — DRLearner, Athey & Wager (2019) — CausalForestDML, Künzel et al. (2019) — XLearner.

---

## `data_files` – Eingabedateien

```yaml
data_files:
  x_file: "data/X.parquet"
  t_file: "data/T.parquet"
  y_file: "data/Y.parquet"
  # Optional: historischer Score (Vergleichsbasis). Wenn gesetzt, werden die gleichen
  # Uplift-Auswertungen zusätzlich auch für diesen Score gerechnet.
  s_file: null
  # Optional: Referenz der Ziel-Datentypen (z. B. aus DataPrep als dtypes.json).
  dtypes_file: null

  # Optional: Externe Evaluationsdaten (für validate_on: "external").
  # Wenn gesetzt, wird auf diesen Daten evaluiert, während die obigen Daten
  # vollständig zum Training verwendet werden.
  eval_x_file: null
  eval_t_file: null
  eval_y_file: null
  eval_s_file: null   # optional: historischer Score im Eval-Datensatz

  # Optional: Boolean-Maske für "Train Many, Evaluate Some".
  # Wird von DataPrep bei eval_file_index erzeugt.
  eval_mask_file: null  # z. B. "data/processed/eval_mask.npy"

# Optional: Einstellungen zum historischen Score (gilt nur, wenn data_files.s_file gesetzt ist)
historical_score:
  # Name, unter dem der historische Score in Ausgaben/Artefakten geführt wird.
  name: "historical_score"
  # Spaltenname im s_file (Standard: "S")
  column: "S"
  # True: große Werte sind "gut" (Top-Scores zuerst behandeln)
  # False: kleine Werte sind "gut" (intern wird der Score invertiert)
  higher_is_better: true
```

- `x_file`: Feature‑Tabelle (Spalten = Merkmale, Zeilen = Beobachtungen)
- `t_file`: Treatment‑Vektor (0/1 bei Binary Treatment)
- `y_file`: Outcome‑Vektor (0/1 bei Binary Outcome)
- `s_file` (optional): historischer Score als Vergleichsbasis (CSV oder Parquet mit Score-Spalte, Standard "S")
- `eval_x_file`, `eval_t_file`, `eval_y_file` (optional): Separater Evaluationsdatensatz für `validate_on: "external"`. Wenn gesetzt, wird auf diesen Daten evaluiert, während `x_file`/`t_file`/`y_file` vollständig zum Training verwendet werden. Kein Data-Leakage, da das Preprocessing in der DataPrep getrennt auf den Trainingsdaten gefittet und nur transformierend auf die Eval-Daten angewendet wird.
- `eval_s_file` (optional): Historischer Score im Eval-Datensatz (für Benchmark-Vergleich auf externen Daten)
- `eval_mask_file` (optional): Boolean-Maske (.npy) für „Train Many, Evaluate Some". Training und Cross-Prediction laufen auf allen Daten. Evaluation (Metriken, Plots) wird nur auf den markierten Zeilen berechnet. Wird automatisch von DataPrep erzeugt, wenn `eval_file_index` gesetzt ist. MLflow loggt `tmes_total_n` und `tmes_eval_n`.

### Historischer Score (Vergleichsbasis)

Wenn `data_files.s_file` gesetzt ist, werden Uplift-Kennzahlen (Qini, AUUC, Uplift@k, Policy Value)
Modelle quantifizieren möchte.

Wichtig ist dabei die Interpretation der Score-Richtung:

- `higher_is_better: true` bedeutet: große Score-Werte sind "gut" (die Top-Scores sind die zuerst zu behandelnden Fälle).
- `higher_is_better: false` bedeutet: kleine Score-Werte sind "gut". In diesem Fall invertiert rubin den Score intern,
  damit die Sortierung in den Uplift-Metriken korrekt ist.

> **Achtung Rang-/Klassen-Scores:** Historische Scores, bei denen Klasse **1 die beste** ist
> (klassische Scorekarten-Ränge), brauchen `higher_is_better: false` — der Default ist `true`.
> rubin prüft das inzwischen selbst: Korreliert der orientierte Score in der **Kontrollgruppe**
> negativ mit dem Outcome, warnt die Analyse („verkehrte Orientierung — higher_is_better prüfen").
>
> **Achtung Imputations-Blöcke:** Stellt ein einzelner Score-Wert einen großen Teil der Zeilen
> (typisch: upstream wurde für Kunden ohne Score der Mittelwert eingesetzt), ist dieser Block im
> Ranking unsortierbar und **deckelt den Qini des historischen Scores strukturell** — und senkt
> zugleich das erreichbare Qini-Niveau der Gesamtpopulation, an dem auch die Modelle zu messen
> sind. rubin warnt ab >20 % Anteil eines Einzelwerts. Besser: score-lose Zeilen upstream als
> fehlend lassen (rubin sortiert fehlende Scores ans Ende der historischen Rangliste) oder den
> Vergleich zusätzlich auf Zeilen mit echtem Score lesen.

---

## `evaluation` – Qini-Einordnung: Rauschband & Segment-Benchmark (optional)

```yaml
evaluation:
  qini_noise_band: true          # Default: an
  qini_noise_permutations: 200
  benchmark_segments: ["NEUKUNDE_FLAG", "LEAD_ART"]   # Default: [] = aus
  benchmark_max_levels: 25
```

Zwei Referenzpunkte, die jede Qini-Zahl im Report interpretierbar machen — besonders wichtig
bei niedrigen Response-Raten, wo das Bernoulli-Rauschen des Qini so groß ist wie realistische
Effekte:

**Qini-Rauschband (`qini_noise_band`)** — Permutations-Nullverteilung auf den Eval-Daten:
Y und T bleiben fest, der Score wird B-mal rein zufällig vergeben. Das 95%-Envelope der
Null-Kurven erscheint als graue Zone in allen Qini-Plots; `qini_noise_sd/lo/hi` gehen nach
mlflow, und die Heterogenitäts-Bewertung im Report stuft herab, wenn der Champion-Qini im
Band liegt. Bei Gruppen-Folds wird **gruppenweise** permutiert (jede Gruppe erbt EINEN
Score) — zeilenweises Permutieren unterschätzte das Band bei geclusterten Daten. Das Band
hängt nur von (Y, T, n) ab und gilt für alle Scores des Laufs gleichermaßen.
Wichtig für die Lesart: **Trainings-/Tuning-OOF-Metriken sind zusätzlich selektionsverzerrt**
(Maximum über viele Trials/Modelle, Gewinner-Fluch) — ein Training-OOF-Qini von ~σ·√(2·ln K)
entsteht schon ohne jedes Signal und ist nie mit den Eval-Werten vergleichbar.

**Segment-Benchmark (`benchmark_segments`)** — das ehrliche „Mini-Oracle": Diskrete Spalten
aus X (case-insensitiv, max. `benchmark_max_levels` Ausprägungen je Spalte, Kreuzprodukt =
Segmente). Die Spalten werden **vor der Feature-Selektion gesichert**: Entfernt die Selektion
sie aus X, bleiben sie für den Benchmark trotzdem nutzbar (er braucht sie nur zum
Segmentieren, nicht als Modell-Feature) — der Report weist die Wiederherstellung aus. Sollen
sie zusätzlich Modell-Feature bleiben, gehören sie in `feature_selection.always_keep` (bewusst
getrennte Hebel: ein Benchmark-Segment wie die Lead-Art muss kein Modell-Feature sein). Jede Eval-Zeile erhält den geschätzten Treatment-Effekt ihres Segments als Score;
der Benchmark läuft als eigene Zeile durch die normale Evaluation (Modellvergleich,
per-File-Qini, Plots) und beantwortet: *Wie viel Qini wäre allein die Kenntnis dieser
Segmente wert?* — der Deckel, an dem die Modelle zu messen sind. Drei Ehrlichkeits-Regeln:

1. Segment-ATEs kommen **nie aus den Eval-Zeilen** (cross: out-of-fold über GroupAware-KFold;
   TMES: aus den Zeilen außerhalb der Eval-Maske; external: aus den Trainingsdaten).
2. Standardfehler sind bei Gruppen-Folds **cluster-robust** (zeilenweise SEs überverkaufen
   Signifikanz).
3. **Pre-Test-Shrinkage** (Cochrans Q + DerSimonian-Laird): Verwirft der Homogenitätstest
   nicht (p ≥ 0.05), kollabiert der Score exakt auf den Gesamt-ATE und sein Qini ehrlich
   auf ~0; sonst werden unsichere Zell-ATEs präzisionsgewichtet Richtung Gesamt-ATE gezogen —
   kleine Segmente mit großen Zufalls-Effekten (der klassische „3,6pp ± 4,0"-Fall) können
   den Benchmark nicht kapern.

**Priorisierung & Depriorisierung je Segment** (`benchmark_min_effect`, Default 0): Die
ΔATE-Tabelle beantwortet je Segment zwei getrennte Fragen. *Absolut:* Liegt das 95%-CI komplett
über der Relevanzschwelle → „wirksam belegt"; komplett darunter → „unter Schwelle belegt" (der
einzige Zustand, der Depriorisieren/Abschalten rechtfertigt); sonst „unentscheidbar" — nicht
belegt wirksam ist NICHT belegt unwirksam. Bei Schwelle 0 heißt das schlicht „wirkt überhaupt";
mit bekannten Kosten trägt man den Break-even-Effekt ein. *Relativ:* Jedes Segment wird gegen
alle übrigen Zeilen kontrastiert (eigenes CI, cluster-robuste SEs); die Richtung ▲/▼ gilt erst
nach **Benjamini-Hochberg-Korrektur** über alle Segmente als belegt — beide p-Werte (roh/adj.)
stehen in der Tabelle, sodass man sieht, wie knapp ein Segment an der Belegbarkeit ist.
Roh-auffällige, aber unkorrigiert nicht belegte Segmente erscheinen als (▲)/(▼)-Tendenz —
Kandidaten für eine vorregistrierte Einzelhypothese in der nächsten Welle (ohne
Multiplizitätsstrafe), nie als nachträglicher Beleg. Ein **Forest-Plot** (Punkt + CI je Segment,
Linien bei Schwelle und Gesamt-ATE) zeigt beides grafisch; alle Regeln stehen im Report in
ausklappbaren Erklärkästen direkt an der Tabelle. Diese Spalten sind reine Diagnose — der
Benchmark-SCORE (Q-Test + Shrinkage) bleibt unverändert.

Der Report zeigt die ΔATE-Tabelle je Segment (n, T-Rate, ΔATE, SE, z, geshrunkener ATE),
den Homogenitätstest-p-Wert und eine automatische Drei-Stufen-Diagnose: Benchmark im
Rauschband → aus den Segmenten ist nichts zu holen; Benchmark darüber, Modell darunter →
Lern-Problem (Hebel: `feature_selection.always_keep`, Imputation, Regularisierung); Modell ≈
Benchmark → bekannte Moderation eingefangen. Multi-Treatment wird (noch) nicht unterstützt.

**Warum konfigurierbar?**  
Dateipfade unterscheiden sich zwischen lokalen Läufen, Batch‑Jobs und CI‑Umgebungen. Die Pipeline soll dafür
nicht angepasst werden müssen.

---

## `data_prep` – Datenaufbereitung (optional)

Die DataPrepPipeline ist optional. Sie wird genutzt, wenn die Rohdaten erst in die drei
Standarddateien `X.parquet`, `T.parquet`, `Y.parquet` (und optional `S.parquet`) überführt werden sollen.

Wichtig: Die Analyse-Pipeline benötigt weiterhin `data_files`. Typischer Workflow ist daher:

1. DataPrep ausführen (schreibt `X.parquet`, `T.parquet`, `Y.parquet`, `preprocessor.pkl`, … in `data_prep.output_path`)

**Pfad-Kontrakt:** DataPrep schreibt ALLE Artefakte mit festen Namen nach `output_path` (X/Y/T/S.parquet, `eval_mask.npy`, `file_source.parquet`, `dataprep_config.yml`, Preprocessor). Die Analyse liest über `data_files.*` und sucht Nebenartefakte im Verzeichnis von `x_file` (Fallback: Verzeichnis der `eval_mask_file`). `data_files`-Pfade sollten deshalb auf `output_path/<Name>.parquet` zeigen — bei Abweichung warnt DataPrep beim Lauf.
2. `data_files.*` auf diese Ausgabedateien zeigen lassen (entweder im selben `config.yml` oder in einem
   zweiten, identischen Analyse-Config-File)
3. Analyse-Pipeline starten

Bei **externer Validierung** (`validate_on: "external"`) zusätzlich:

1. `eval_data_path` in `data_prep` setzen → DataPrep fittet Preprocessor auf Train-Daten und transformiert Eval-Daten getrennt
2. Ausgabe: zusätzlich `X_eval.parquet`, `T_eval.parquet`, `Y_eval.parquet` im gleichen Output-Verzeichnis
3. `data_files.eval_x_file` etc. auf diese Dateien setzen

Beispiel:

```yaml
data_prep:
  data_path: ["/pfad/zur/input.sas7bdat"]
  delimiter: ","
  chunksize: 300000
  sas_encoding: "ISO-8859-1"

  feature_path: "/pfad/zum/Feature_Dictionary.xlsx"  # Optional: Wenn nicht gesetzt, werden alle Spalten (außer Target/Treatment) als Features verwendet
  info_path: null

  target: "TA_HR_ABSCHLUSS_CNT"              # Einzelne Spalte oder Liste: ["SPALTE_A", "SPALTE_B"] → werden aufsummiert
  treatment: "KONTROLLGRUPPE_FLG"
  # Mapping-Keys MÜSSEN Strings sein (YAML-Zahlen als Key werden von der
  # Config-Validierung abgelehnt). Numerische Spalten sind trotzdem kein
  # Problem: rubin matcht die Keys typ-robust — "2" greift auch auf einer
  # float64-/int64-Spalte mit 2.0 bzw. 2. Greift ein konfiguriertes Mapping
  # nicht (Rohwert bleibt nach dem Replace erhalten), bricht DataPrep sofort
  # mit einer klaren Fehlermeldung ab statt still weiterzulaufen.
  target_replacement: {"0": 0, "1": 1}
  treatment_replacement: {"J": 0, "N": 1}

  score_name: "HIST_SCORE_WERT"
  score_as_feature: true

  multiple_files_option: "treatment_only"  # "merge" | "treatment_only"
  control_file_index: 0
  balance_treatments: false               # Treatment-Raten angleichen (Auswahl nach effektiver Stichprobe N·p·(1−p))
  balance_min_arm_abs: 0                   # optional: absolute Mindestanzahl je Arm (0 = aus)
  balance_min_arm_frac: 0.0               # optional: Mindestanteil je Arm rel. zum kleineren Ausgangs-Arm (0 = aus)
  balance_max_loss_frac: 1.0              # optional: max. erlaubter Zeilenverlust-Anteil (1.0 = aus)
  balance_target_grid_step: 0.0           # optional: Gitter-Schrittweite für Zielraten Richtung 0.5 (0 = nur min/max)
  eval_file_index: null                   # Index der Datei für "Train Many, Evaluate Some" (0-basiert)

  binary_target: true
  fill_na_method: "median"  # "median" | "mean" | "zero" | "mode" | "max" | null

  deduplicate: true                   # Kunden auf 1 Eintrag pro ID reduzieren

**Verhalten bei mehreren Dateien:** Bei ID-Überschneidungen zwischen Dateien wird je ID ein **zufälliger Vertreter** behalten (seed-reproduzierbar über `constants.SEED`, die ursprüngliche Zeilenordnung bleibt erhalten) — nicht „erste Datei gewinnt“. Das verhindert Selektionsbias gegen spätere Dateien (z. B. das TMES-Eval-File); das Log zeigt die Zeilen je Datei vor und nach der Deduplizierung.

**Nachvollziehbarkeit (row_provenance.parquet):** DataPrep legt neben X/Y/T eine Zuordnung ab, welche Original-Zeilen Deduplizierung und Treatment-Balance überlebt haben — Spalten: `orig_row` (0-basierte Zeilennummer innerhalb der jeweiligen Quelldatei), `file` (Basename; bei mehreren Dateien) und die ID-Spalte (bei aktivem `deduplicate`). Zeile *i* von `X.parquet` entspricht exakt Original-Zeile `orig_row[i]` der Datei `file[i]` — damit ist auch rekonstruierbar, *welches* Duplikat einer ID behalten wurde.
  deduplicate_id_column: "PARTNER_ID" # Spalte mit der Kunden-ID

  # Alternative zur Deduplizierung bei ECHTEN Mehrfach-Samples je Einheit:
  group_column: null                  # z. B. "PARTNER_ID" → Gruppen-Folds statt Löschen

  # Optional: KGS8-Anreicherung (Regional-Features aus festem Referenzdatensatz)
  kgs8_enrich: false                  # UI-Haken „KGS8-Features anspielen"
  kgs8_file: null                     # Pfad zum Referenzdatensatz (.parquet/.csv/.xlsx/.sas7bdat)
  kgs8_column: "KGS8"                 # Schlüsselspalte in den Eingangsdaten (case-insensitiv)
  kgs8_ref_column: null               # Schlüsselspalte im Referenzdatensatz (Default: wie kgs8_column)
  kgs8_prefix: ""                     # optionales Präfix für angespielte Spalten

  # Optional: Datetime-Features (Extraktion aus Datums-/Zeitspalten)
  datetime_features: false            # UI-Haken „Datetime-Features extrahieren"
  datetime_production: null           # Spalten, deren Ableitungen Modell-Features werden
  datetime_analysis: null             # Spalten nur für Auswertungen (analysis_columns.parquet)
  datetime_default_role: analysis     # Rolle für erkannte, nicht gelistete Zeitspalten: analysis | drop | production | both
  datetime_scoring_mode: null         # dokumentierte Ausspielungsart des Modells: api | batch (batch → nur historische Zeitspalten in die Produktion; Warnung erinnert)

  # Optional: Separater Eval-Datensatz. Der Preprocessor wird nur auf den
  # Train-Daten (data_path) gefittet und auf die Eval-Daten nur transformierend angewendet.
  eval_data_path: null                # z. B. ["/pfad/zur/eval_data.csv"]

  output_path: "data/prep_output"

  log_to_mlflow: true
  mlflow_experiment_name: "data_prep_experiment"
  mlflow_run_name: null  # null = automatisch (z. B. "Datenaufbereitung – roter-falke")
```

**Warum konfigurierbar?**
- DataPrep enthält viele "globale" Stellschrauben (Pfadlisten, Replacement-Maps, Encoding, Output-Pfade),
  die zwischen Use Cases variieren.
- In der Praxis ist es wichtig, dass diese Parameter *nicht* als Code-"Globals" gepflegt werden,

**Deduplizierung:** Wenn `deduplicate: true`, wird der Datensatz direkt nach dem Einlesen auf einen Eintrag pro `deduplicate_id_column` reduziert (je ID wird ein zufälliger Vertreter behalten — seed-reproduzierbar, siehe unten). Dies geschieht *vor* der Feature-Reduktion über das Feature-Dictionary, da die ID-Spalte typischerweise kein Feature ist. Anzahl entfernter Duplikate wird geloggt.

**KGS8-Anreicherung (`kgs8_enrich`):** Spielt Features aus einem festen Referenzdatensatz (eine Zeile je 8-stelliger KGS8-Nummer plus Feature-Spalten) per Left-Join an jedes Sample an — in der UI als Haken „KGS8-Features anspielen" in der Datenvorbereitung. Verhalten im Einzelnen: (1) **Schlüssel-Normalisierung** beidseitig (String, Whitespace entfernt, Float-Artefakte wie `1001000.0` bereinigt, rein numerische Schlüssel auf 8 Stellen mit führenden Nullen aufgefüllt — die klassische Verlustquelle beim CSV-/Excel-Import von Gemeindeschlüsseln); (2) **Zeilenzahl und -ordnung bleiben unverändert**, Samples ohne Treffer erhalten NaN und laufen durch die normale `fill_na_method`-Behandlung; das Log zeigt die Trefferquote (Warnung unter 90 %); (3) die angespielten Spalten werden **zwingend als Features aufgenommen** — auch bei Feature-Dictionary oder expliziter `features`-Liste, die die frisch angespielten Spalten nicht kennen können; `exclude_features` kann einzelne weiterhin gezielt ausschließen; kategorische Spalten werden per dtype erkannt; (4) **bestehende Spalten werden nie überschrieben** (Kollisionen werden mit Warnung übersprungen; bei Bedarf `kgs8_prefix` setzen); doppelte Schlüssel im Referenzdatensatz: Warnung, es gewinnt deterministisch die erste Zeile; (5) bei `eval_data_path` wird der **externe Eval-Datensatz identisch angereichert** (sonst Feature-Mismatch); (6) im **Automatik-Modus** (kein Feature-Dictionary, keine explizite `features`-Liste) wird die KGS8-Schlüsselspalte selbst **nicht** als Feature übernommen — sie ist eine Join-ID wie die Dedup-/Gruppen-Spalte (bei Dictionary/`features`-Liste entscheidet weiterhin der Nutzer; ohne `kgs8_enrich` bleibt das Verhalten unverändert). Hinweis bei mehreren Eingangsdateien: Fehlt die Schlüsselspalte in einzelnen Dateien, erhalten deren Zeilen NaN in den angespielten Spalten — sichtbar an der Trefferquote im Log. Ergebnis-Metadaten (Spaltenzahl, Trefferquote, Spaltenliste) stehen als `kgs8_info` in der `dataprep_config.yml`-Kopie, in MLflow (`kgs8_match_rate`, `kgs8_features_added`) und in der Report-Sektion „Datenaufbereitung".

**PLZ-Anreicherung (`plz_enrich`) und kombinierte Geo-Logik:** Spiegelbild der KGS8-Anreicherung mit einem zweiten festen Referenzdatensatz auf Postleitzahl-Ebene (`plz_file`, `plz_column` Default `PLZ`, `plz_ref_column`, `plz_prefix`; Normalisierung auf 5 Stellen mit führenden Nullen — Dresden `01067` verliert beim CSV-/Excel-Import sonst die Null). Alle KGS8-Verhaltensregeln (Left-Join, NaN bei Nichttreffer, Force-Include, Kollisionsschutz, Eval identisch, Schlüsselspalte im Automatik-Modus ausgeschlossen) gelten identisch; Metadaten als `plz_info`. **Sind BEIDE Anreicherungen aktiv**, wählt die Pipeline pro Sample die lokal **feinere** Quelle (`geo_source_mode: finer`, Default): In Städten hat eine Gemeinde viele PLZ (München: 1 KGS8, ~75 PLZ) → PLZ-Werte sind schärfer; auf dem Land überspannt eine PLZ mehrere Gemeinden (54636 in der Eifel: 39) → KGS8 gewinnt. Regel je Sample: PLZ, wenn `n_plz(gemeinde) > n_kgs8(plz)`, KGS8 im umgekehrten Fall, Gleichstand (1:1) → `geo_tie_source` (Default `kgs8`). Die Kardinalitäten kommen aus der **mitgelieferten PLZ↔KGS8-Zuordnungstabelle** `rubin/data/geo/plz_kgs8_zuordnung.parquet` (OSM-basiert via OpenPLZ-Daten, ODbL — siehe README dort; Refresh wegen Gebietsreformen per `scripts/build_plz_kgs8_mapping.py`, eigener Pfad per `geo_mapping_file`); fehlt jede Tabelle, greifen die in den TRAININGSDATEN beobachteten Paare (laute Warnung — bei kleinen Stichproben unterschätzt). Beide Referenzen müssen **dieselben Feature-Spalten** tragen (verglichen wird die Schnittmenge, Warnung bei Differenzen; keine gemeinsamen Spalten → Fehler); `kgs8_prefix` wirkt im Kombi-Modus auf den gemeinsamen Satz. Hat die gewählte Quelle für ein Sample keinen Treffer, greift automatisch die andere; ohne beide bleibt NaN. Zusätzlich entsteht **`GEO_SOURCE`** (plz|kgs8|none) als kategoriales Feature — ein ehrlicher Stadt/Land-Proxy, über `exclude_features` abwählbar; die Explainability zeigt die Labels automatisch. `geo_source_mode: kgs8|plz` erzwingt bei Bedarf eine Quelle. Quellen-Verteilung, Trefferquote und Kardinalitäten-Herkunft stehen als `geo_info` in der Config-Kopie, in MLflow (`geo_source_plz/kgs8/none`, `geo_match_rate`) und im Report. **HUK-Vorbelegung in der UI:** Die Pfadfelder sind mit den Nexiga-Standarddateien vorbelegt (`.../Geodaten/Nexiga/Output/Nexiga_KGS8_2025.parquet` bzw. `Nexiga_PLZ5_2025.parquet`), die PLZ-Spalte der Eingangsdaten mit `PLZ1` und die Referenz-Spalte mit `PLZ_5` — Haken setzen genügt im Standardfall; alle Werte bleiben editierbar. Die Sektion sitzt hinter Feature-Auswahl und Datetime-Sektion (reine Zusatz-Anreicherung ohne Wechselwirkung mit der Auswahl) und ist eingeklappt: Ein Master-Haken „Regionaldaten anspielen“ aktiviert beide Ebenen und klappt die Details auf — einzelne Ebenen sind innen abwählbar (Solo-Modus). Für beide Ebenen gibt es je ein Feld für die Schlüsselspalte in den Eingangsdaten UND im Referenzdatensatz (emittiert nur bei Abweichung; Nexiga: KGS8 beidseitig gleich, PLZ1→PLZ_5). Die Schlüsselspalten (KGS8/PLZ1) werden beim Aktivieren in der Feature-Auswahl automatisch abgewählt und als „Join-ID“ gekennzeichnet — bewusst wieder anhakbar, wenn sie zusätzlich als Feature dienen sollen (die Emission folgt dem Haken).

**Geo- und Zeit-Features im Scoring:** Die Datenvorbereitung speichert, wie die angespielten Geo-Spalten und die Produktions-Zeitfeatures entstanden sind, als Plan am `preprocessor.pkl` — er reist mit ins Bundle. Das Scoring (`production/run_scoring.py`, saspy-Flow, `ProductionPipeline.score`) wiederholt die Schritte auf den Rohspalten mit denselben Methoden: Geo über die Schlüsselspalte(n) und die Referenzdateien (Pfad aus dem Bundle, in der Scoring-Config unter `enrichment.kgs8_file` / `plz_file` überschreibbar; die finer-Entscheidung nutzt die im Training eingefrorenen Kardinalitäten, die Zuordnungstabelle wird im Scoring nicht gelesen), Zeit je nach `datetime_scoring_mode`: `api` → aus der Zeitstempel-Spalte des Inputs, `batch` → Monat/Quartal aus dem Laufdatum des Jobs (`enrichment.run_date` überschreibt). Fehlen Schlüssel- bzw. Zeitspalte, bricht das Scoring ab, statt die Features als NaN zu ergänzen. Details: `production/PRODUKTIVSETZUNG.md`, Abschnitt „Geo- und Zeit-Features im Scoring".

**Datetime-Features (`datetime_features`):** Erkennt Datums-/Zeitspalten (datetime64 aus Parquet/SAS automatisch; explizit gelistete String-Spalten aus CSV werden geparst, bei <90 % lesbaren Werten mit Warnung übersprungen) und extrahiert numerische Features — die **rohe Zeitspalte wird danach immer verworfen**, sie darf nie in X. Zeitzonen-bewusste Spalten werden vor der Extraktion nach Europe/Berlin konvertiert — auch Text mit UTC-Offset, wenn Sommer- und Winterzeit-Offsets (`+02:00`/`+01:00`) in einer Spalte gemischt vorkommen; Text ohne Zone gilt als lokale Uhrzeit. Eine als Zeitspalte gelistete **Zahlenspalte** (Epoch-Sekunden, SAS-Zahl ohne Datumsformat, `JJJJMMTT`) bricht mit klarer ValueError ab: Zahlen sind als Datum nicht eindeutig lesbar und ergäben für jede Zeile Januar 1970. Derselbe Parser liest die Zeitspalte im Scoring. Zwei Rollen, je Spalte über `datetime_production`/`datetime_analysis` zugewiesen (nicht gelistete erkannte Spalten erhalten `datetime_default_role`):
- **production** → Ableitungen werden Modell-Features (zwingend aufgenommen, auch bei Feature-Dictionary oder expliziter `features`-Liste; über `exclude_features` abwählbar). **Welche Ableitungen entstehen, steuert `datetime_scoring_mode`** — global für alle Zeitspalten (ein Modell wird als Ganzes so oder so ausgespielt) und **Pflicht**, sobald eine Spalte die Rolle production/both hat (sonst klare ValueError). Die Staleness-Regel dahinter: Ein Kalendermerkmal ist nutzbar, wenn seine Periode deutlich länger ist als der Score-Erneuerungstakt. `api` (Score im Moment des Ereignisses): `<COL>_MONTH`, `<COL>_DAY_OF_WEEK` (ISO 1–7), `<COL>_IS_WEEKEND`, `<COL>_HOUR_OF_DAY` (nur bei echten Uhrzeiten) — die Situation des Ereignisses ist beim Scoring bekannt. `batch` (Score z. B. wöchentlich vorberechnet): nur `<COL>_MONTH` und `<COL>_QUARTER` — Uhrzeit und Wochentag des *künftigen* Ereignisses sind beim Batch-Lauf unbekannt, nur die träge Kalenderposition („wann im Jahr") gilt über den Batch-Zeitraum hinweg. Dauer-/Recency-Ableitungen gegen einen Stichtag (`_DAYS_TO_ANCHOR`) gab es zwischenzeitlich; sie wurden auf Nutzerentscheid entfernt (Besuchs-zentrierter Prozess). **Periodenabdeckungs-Hinweis (fachliche Prüfung je Use Case, keine UI-Regel):** Zyklik generalisiert nur, wenn der Trainingszeitraum mindestens eine volle Periode abdeckt — `_HOUR_OF_DAY` braucht einen Tag und `_DAY_OF_WEEK` eine Woche (bei Web-Tracking praktisch immer erfüllt), `_MONTH`/`_QUARTER` aber ~ein Jahr Daten. Decken die Daten z. B. nur 3 Monate ab, sieht das Modell nur diese Monatswerte: `_MONTH` ist dann de facto eine Kohorte (mit demselben Treatment-Proxy-Risiko wie `_YEAR_MONTH` bei gepoolten Wellen) und beim Scoring in anderen Monaten unbekanntes Terrain — in dem Fall `_MONTH`/`_QUARTER` über `exclude_features` abwählen oder den Kohorten-Vergleich dem Segment-Benchmark überlassen.
- **analysis** → `<COL>_YEAR`, `<COL>_QUARTER`, `<COL>_MONTH`, `<COL>_YEAR_MONTH` ("YYYY-MM") landen **nicht** in X, sondern in `analysis_columns.parquet` neben X/Y/T (bei `eval_data_path` zusätzlich `analysis_columns_eval.parquet`). Die Analyse löst `evaluation.benchmark_segments`-Spalten automatisch auch aus dieser Datei auf — Effekt je Kohorte/Zeitscheibe im Segment-Forest, ohne dass absolute Zeit je ein Modell-Feature werden kann (beim Scoring out-of-range, in gepoolten Wellen ein Treatment-Proxy).
- **drop** → Spalte wird ersatzlos verworfen.
- **both** (Spalte steht in BEIDEN Listen, oder `datetime_default_role: both`) → beide Rollen aus derselben Spalte: Zyklik-Ableitungen in X **und** `_YEAR`/`_QUARTER`/`_YEAR_MONTH` im Analyse-Seitenkanal (`_MONTH` nur einmal, in X — dort ist er als Benchmark-Segment direkt auflösbar). Der Normalfall für die zentrale Ereignis-Zeitspalte eines Echtzeit-Modells.
**Wechselwirkung mit der Feature-Auswahl (Reihenfolge):** Die Datetime-Betrachtung kommt logisch NACH der Feature-Auswahl (die UI-Sektion sitzt entsprechend hinter „Features manuell bearbeiten"). Ist eine explizite `features`-Liste gesetzt, werden dort abgewählte Zeitspalten von der Default-Rolle **nicht mehr betrachtet**; eine explizite Listung in `datetime_production`/`datetime_analysis` gewinnt dagegen immer (bewusste Entscheidung). Die Extraktion läuft nur bei aktiv gesetztem `datetime_features` — bleibt sie aus, obwohl Zeitspalten unter den ausgewählten Features sind, warnen UI und Pipeline laut (**rohe Zeitstempel sind für die Modelle unbrauchbar und müssen bearbeitet werden**: Extraktion aktivieren oder abwählen). `datetime_scoring_mode` steht zusätzlich in Config-Kopie (`datetime_info.scoring_mode`) und Log. Die **UI** bedient das bewusst vereinfacht: eine Checkbox-Liste (Optik der Feature-Liste) bestimmt, welche Zeitspalten dazuzählen — nicht angehakte erkannte Spalten verwirft sie über `datetime_default_role: drop` —, String-Datumsspalten aus CSV werden über ein kleines „+“-Feld ergänzt, und EINE Entscheidung als Zweiteilung: **Was ist beim Scoring bekannt?** — „Volle Zyklik (API-Ausspielung oder keine)“ vs. „Träge Kalenderposition (Batch)“. Beide Karten emittieren die both-Rolle (alle angehakten Spalten in BEIDE Listen) mit dem jeweiligen `datetime_scoring_mode`: Die Zyklik des gewählten Sets wird Modell-Feature, und Jahr/Quartal/Kohorte entstehen IMMER zusätzlich als Benchmark-Segmente im Seitenkanal (ohne Doppelanlagen; kostet nichts, berührt das Modell nie — der Effekt-je-Kohorte-Check ist auch vor einem Deployment ein Validitätscheck). Eine separate „Nur Analyse“-Karte gibt es bewusst nicht mehr: Ein nie ausgespieltes Modell hat dieselbe Informationslage wie ein API-Modell und nutzt dieselbe Karte — wird es später doch per API ausgespielt, muss nichts neu laufen. Misch-Rollen je Spalte und die reine Seitenkanal-Rolle (nur `datetime_analysis`, Modelle zeitblind) bleiben der YAML vorbehalten.
Das Extraktionsergebnis steht als `datetime_info` in der `dataprep_config.yml`-Kopie, in MLflow (`datetime_production_features`, `datetime_analysis_features`) und als Verarbeitungsschritt im Report. External-Eval-Daten werden exakt nach dem Train-Plan verarbeitet (identische Spalten).

**Datetime-Features: die drei Einsatzvarianten (API / Batch / Analyse).** Ob ein Feature valide ist, entscheiden drei Fragen: Ist die Information zum *Score-Berechnungszeitpunkt* verfügbar? Ist sie bis zum *Verwendungszeitpunkt* noch gültig? Ist sie pre-treatment? Daraus folgen drei Konstellationen:

1. **Echtzeit-/API-Modell** (`datetime_scoring_mode: api` — Score wird im Moment des Ereignisses berechnet, z. B. Webbesuch steuert ein Angebot): Alle Merkmale des aktuellen Ereignisses sind valide — volle Zyklik (`_HOUR_OF_DAY`, `_DAY_OF_WEEK`, `_IS_WEEKEND`, `_MONTH`) plus Kontext (Device, Browser); Kundenhistorie/Bestand/KGS8 nur, wenn live abrufbar und der Besucher identifizierbar ist. Konfiguration: Ereignis-Zeitspalte in **beide** Listen (Rolle both) — Zyklik ins Modell, Kohorte in die Analyse.
2. **Batch-Modell** (`datetime_scoring_mode: batch` — Score wird z. B. wöchentlich vorberechnet und am Ereignis nur abgerufen): Der Score existiert, BEVOR das Ereignis passiert — schnelle Merkmale des künftigen Ereignisses (Uhrzeit, Wochentag) sind unbekannt und werden darum **gar nicht erst abgeleitet**, auch nicht im Training (sonst Training-Serving-Mismatch). Nutzbar ist die **träge Kalenderposition** (`_MONTH`, `_QUARTER` — „wann im Jahr"), deren Periode den Batch-Takt weit übersteigt, plus Kundenzustands-Merkmale zum Batch-Lauf (Bestand, KGS8). Zusatzbedingung: Besucher-Wiedererkennung, wenn die Scores kundenindividuell sein sollen. Konfiguration: Ereignis-Zeitspalte → `datetime_production` (Set wird automatisch auf Monat/Quartal beschränkt) und/oder `datetime_analysis` für die Kohorten-Auswertung.
3. **Reine Analyse** (kein Scoring): Alles verwendbar, auch absolute Zeit — Grenzen sind nur pre-treatment und Multiplizität (Benjamini-Hochberg im Segment-Benchmark). Konfiguration (so emittiert es auch die UI-Karte „Volle Zyklik — API-Ausspielung oder keine“): Spalten in **beide** Listen plus `datetime_scoring_mode: api` — volle Zyklik als Modell-Features (das nie ausgespielte Modell darf Zeit-Heterogenität selbst entdecken), Jahr/Quartal/Kohorte in den Seitenkanal. Absolute Zeit bleibt auch hier bewusst aus X (in gepoolten Wellen ein Treatment-Proxy; Kohorten-Effekte beantwortet der Segment-Benchmark mit Unsicherheiten und Multiplizitätskorrektur). Wer die Modelle komplett zeitblind halten will: nur `datetime_analysis` befüllen bzw. `datetime_default_role: analysis` — dann wandert alles ausschließlich in den Seitenkanal. Die Analyse-Rolle ist zugleich die **Entscheidungshilfe zwischen 1 und 2**: Zeigt der Segment-Benchmark belastbare Effekt-Unterschiede nach Ereigniszeit, lohnt die Echtzeit-Variante — nur sie kann diese Heterogenität ausspielen.

**Drei Optionen für Mehrfach-Samples je Einheit:** (1) *nichts tun* — Standard, richtig wenn Zeilen unabhängige Einheiten sind; (2) *`deduplicate` + `deduplicate_id_column`* — echte Duplikate auf einen zufälligen Vertreter reduzieren; (3) *`group_column`* — alle Samples behalten, aber in den Folds zusammenhalten. Die Web-UI zeigt (2) und (3) als Alternativen in der Bereinigungs-Sektion.

**Gruppen-Folds statt Deduplizierung (`group_column`):** Trägt eine Einheit mehrere ECHTE Beobachtungen (z. B. 2–3 Leads pro Partner mit unterschiedlichen Lead-Arten/Features, Treatment je Partner konstant), würde Deduplizierung Information wegwerfen. `group_column` behält alle Zeilen und schließt stattdessen den Leakage-Kanal: DataPrep schreibt `groups.parquet` (eine Gruppen-ID je überlebender Zeile) neben X/Y/T, und die Analyse erkennt die Datei automatisch (alternativ explizit via `data_files.groups_file`). Ab dann gilt durchgängig **StratifiedGroupKFold**: alle Zeilen einer Gruppe liegen im selben Fold — in der Cross-Prediction (OOF-Metriken), im Base-Learner-/Final-Model-/CausalForest-Tuning (inkl. der unabhängigen Scorer-Nuisances) und in EconMLs internem Cross-Fitting (`fit(groups=…)`, DML/DR-Familie) und im DRTester-Nuisance-Cross-Fitting. Der Analyse-Report zeigt den aktiven Modus in der Sektion „Datenaufbereitung“ (Gruppen-CV-Kachel mit Gruppenstatistik bzw. Deduplizierungs-Tag). Ohne Gruppen-Datei ändert sich nichts (seed-identische Folds wie bisher). Die Gruppen-Spalte wird nie als Feature übernommen; Zeilen ohne Gruppen-ID werden als eigene Einzel-Gruppen behandelt. Hinweise: Der reine `CausalForest` (GRF) hat kein Cross-Fitting — dort wirken die Gruppen auf die äußeren Folds; Honest Splitting bleibt zeilenbasiert. Bei `eval_data_path` (External Eval) prüft DataPrep zusätzlich, ob Gruppen aus den Trainingsdaten auch in den Eval-Daten vorkommen, und warnt laut — diese Überschneidung kann kein Fold schließen. Zum Estimand: Beim produktiven Scoring **je Zeile/Lead** ist die ungewichtete Schätzung konsistent; eine 1/n-Gewichtung je Gruppe wäre nur für Aussagen **je Partner** nötig (nicht implementiert).

**MLflow-Logging:** Bei `log_to_mlflow: true` wird ein eigener MLflow-Run mit zufällig generiertem Namen erzeugt (z. B. „Datenaufbereitung – roter-falke"). Experiment-Name und Run-Name werden als `.mlflow_experiment` und `.mlflow_run_name` im Output-Verzeichnis persistiert. Die Web-UI übernimmt den Experiment-Namen automatisch auf die Konfigurationsseite.

---


**Schutzliste (`feature_selection.always_keep`, optional):** Diese Features entfernt die Selektion NIE — weder der Korrelationsfilter (sie gewinnen jede Paar-Entscheidung; korrelieren zwei geschützte miteinander, bleiben beide mit Warnung) noch das Feature-Budget (sie zählen gegen `max_features`). Abgleich case-insensitiv, unbekannte Namen werden mit Warnung ignoriert, mlflow-Param `feature_selection_always_keep` und Report-Zeile dokumentieren den Einsatz. **Wofür:** Features mit fachlich bekannter kausaler Rolle, die datengetriebene Importances strukturell unterbewerten. Der dokumentierte Realfall: Eine binäre Missing-Flag (Neukunden-Kennzeichen, hohe Effekt-Heterogenität) wird bei `fill_na_method: max` von den Imputations-Punktmassen der anderen Spalten dupliziert — jede imputierte Spalte trägt die Flag-Information am Max-Punkt selbst (gemessen |r| bis 0.9), die Importance der Flag verdünnt sich über viele Spalten, und im Korrelationspaar verliert sie die Keeper-Wahl. Median-Imputation hat dieses Problem nicht (Punktmasse in der Verteilungsmitte, |r|≈0).

**Use-Case-Ausschlüsse** (`exclude_features`, optional): Das zentrale
Feature-Dictionary bleibt die eine Wahrheit, *was grundsätzlich Input ist*;
diese Liste nimmt davon für einen Use Case gezielt Spalten aus — ohne das
Dictionary zu kopieren:

```yaml
data_prep:
  feature_path: dictionaries/features_bestand.xlsx
  exclude_features: [GINT_KFZ_SCHLUESSEL_NR_HERST, AKQ_WERBEWIDERSPRUCH]
```

Nur Ausschluss (Aufnahme von Nicht-Inputs geht bewusst übers Dictionary
selbst). Case-insensitiv; unbekannte Namen erzeugen eine **Warnung**
(Tippfehler — oder das Feature wurde im Dictionary inzwischen
umbenannt/entfernt), keinen Abbruch. Target/Treatment/Score sind geschützt.
Die effektiv angewandte Liste wird **separat weggeloggt**: als
`exclude_features_used.txt` im DataPrep-Output (ein Name pro Zeile — schnell
greifbar, in Git diffbar) und in der `dataprep_config.yml`-Kopie des Laufs —
bei Retraining lassen sich exakt dieselben Ausschlüsse wieder anwenden,
auch wenn sich das Dictionary zwischenzeitlich geändert hat. Der
Analyse-Report zeigt die Ausschlüsse in der Datenaufbereitungs-Sektion.
In der **Web-UI** werden die Ausschlüsse als geschriebene Liste erfasst
(Komma- oder zeilengetrennt, unter dem Dictionary-Pfad) — „Gegen Dictionary
prüfen" gleicht die Namen gegen die INPUT-Spalten des Dictionaries ab und
markiert unbekannte Einträge. Einträge der Liste sind in der
Spalten-Checkboxliste (die z. B. durch „Dictionary anwenden" bereits
vorbelegt ist) **live gesperrt**: ausgegraut, nicht anwählbar — auch nicht
über „Alle". Reaktivieren geht ausschließlich durch Entfernen aus der
Liste; so gibt es eine einzige Quelle der Wahrheit und keine
widersprüchlichen Zustände zwischen Liste, Checkboxen und Logs. Die Liste
kann nur abwählen, nie hinzufügen; alles Übrige der Spaltenauswahl bleibt
unverändert bedienbar. Der Dictionary-**Export** übernimmt die
Use-Case-Ausschlüsse bewusst **nicht** (sie blieben dort INPUT): Das Delta
gehört in die Use-Case-Config, nicht in die globale Dictionary-Wahrheit —
die UI weist beim Export darauf hin.

## `mlflow` – Experiment‑Tracking

```yaml
mlflow:
  experiment_name: "rubin"
```

- `experiment_name`: Name des MLflow‑Experiments

**Hinweis:**  
MLflow wird in der Analyse genutzt (Training/Evaluation). Die Production‑Pipeline ist bewusst unabhängig vom
Tracking und arbeitet ausschließlich mit Bundles.

---

## `constants` – Reproduzierbarkeit, Parallelisierung & Arbeitsverzeichnis

```yaml
constants:
  SEED: 42
  tuning_seed: 18    # Separater Seed für Tuning-CV-Folds
  parallel_level: 3  # 1–4
  work_dir: null      # Arbeitsverzeichnis für alle Artefakte
```

- `SEED`: globaler Seed (Cross-Prediction-Splits, Modell-Internals, DRTester, SHAP)
- `tuning_seed`: separater Seed für Tuning-CV-Folds. Muss sich von `SEED` unterscheiden, damit Hyperparameter auf *anderen* Folds bewertet werden als die spätere Evaluation. Verhindert Val-Set-Overfitting. Default: 18.
- `parallel_level`: steuert, wie aggressiv parallelisiert wird (Default: 3). **Reproduzierbarkeit:** Bei Level 3/4 laufen Optuna-Trials und Base-Learner-Fits parallel; weil parallele Trials timing-abhängig zurückmelden und multi-threaded LightGBM/CatBoost eine thread-zahl-abhängige Floating-Point-Reihenfolge haben, können Läufe mit gleicher Config und gleichen Daten leicht unterschiedliche Ergebnisse liefern — abhängig von der Anzahl der dem Prozess zugeteilten CPU-Kerne. Für vollständig reproduzierbare Läufe `parallel_level: 1` setzen (langsamer). Details: `docs/architektur.md → CPU-Parallelisierung → Reproduzierbarkeit`.
- `work_dir`: Arbeitsverzeichnis für alle erzeugten Artefakte (MLflow, Report, Cache, Uploads). Hält das Repository-Verzeichnis sauber.

**Arbeitsverzeichnis (work_dir):**

Alle erzeugten Artefakte landen im Arbeitsverzeichnis — nicht im Repository. Die Auflösung folgt dieser Priorität:

1. Umgebungsvariable `RUBIN_WORK_DIR` (höchste Priorität, einmal pro Maschine/Container)
2. Config `constants.work_dir` (pro Projekt/Run)
3. Default: `./runs` relativ zum CWD

Typische Verzeichnisstruktur im work_dir:

```
runs/
├── mlruns/              # MLflow Tracking (Metriken, Artefakte, Modelle)
├── .rubin_cache/        # HTML-Report, eval_summary, UI-generierte Configs
├── .rubin_progress.json # App-Fortschrittsanzeige
└── uploads/             # Über die App hochgeladene Dateien
```

**Empfehlung:** Für lokale Entwicklung reicht der Default `./runs` mit `.gitignore`-Eintrag. Für Server-/Domino-Deployment: `RUBIN_WORK_DIR=/mnt/workspace` einmalig setzen.

| Level | Name | Tuning-Trials | Base Learner | CV-Folds | Evaluation | RAM-Bedarf |
|-------|------|--------------|-------------|----------|------------|------------|
| 1 | Minimal | 1 sequentiell | 1 Kern | sequentiell | alle Modelle DRTester | ~1× |
| 2 | Moderat | 1 sequentiell | alle Kerne | sequentiell | alle Modelle DRTester | ~1× |
| 3 | Hoch | 2–4 parallel | Kerne/Workers | 2–4 parallel | Champion + Challenger DRTester | ~2–3× |
| 4 | Maximum | max. parallel | Kerne/Workers | alle parallel | nur Champion DRTester | ~3–5× |

Bei Level 3–4 werden die CPU-Kerne proportional aufgeteilt — sowohl für parallele Optuna-Trials im Tuning als auch für parallele CV-Folds im Training. Die parallelen Trials sind auf max. 8 (reines LightGBM) bzw. 6 (CatBoost sowie „CatBoost & LGBM") gecappt, damit der TPE-Sampler genug sequentielle Wellen zum Lernen hat; die Tuning-Seite der Web-UI rechnet mit denselben Caps (Wellen-Presets und Anzeige zeigen die gecappte Parallelität, z. B. „250 Kerne / 4 = 62, gecappt auf 8"). Die **Wellen-Presets skalieren zusätzlich moderat mit der Maschinengröße** (Kern-Boost ×1–×4 über √(Kerne/16), gedeckelt auf 32 Wellen; Basis-Wellen Schnell 3 / Standard 5 / Gründlich 12): Mehr Kerne machen jede Welle schneller, also setzen die Presets dort mehr Wellen — z. B. Level 3 mit 250 Kernen: „Standard" = 20 Wellen = 80 Trials, „Gründlich" = 32 Wellen = 128 Trials; auf 16 Kernen bleiben die Basiswerte. Die Parallelität selbst bleibt dabei immer gecappt — mehr Kerne bedeuten mehr Wellen und schnellere Fits, nie mehr gleichzeitige Trials. Übrige Kerne gehen an die einzelnen Fits. Level 3 ist auf max. 4 parallele Trials begrenzt. Die Feature-Selektion läuft immer sequentiell, nutzt aber ab Level 2 alle Kerne pro Methode (`n_jobs=-1`). Bei großen Datensätzen (>100k Zeilen) subsampelt CausalForest automatisch stratifiziert.

**Evaluation:** Schnelle Metriken (Qini, AUUC, Policy Value) und CATE-Verteilungs-Histogramme werden immer für alle Modelle berechnet — unabhängig vom Level. Die DRTester-Diagnostik-Plots (Calibration, Qini/TOC mit Bootstrap-CIs) werden bei Level 3 nur für Champion + besten Challenger erzeugt, bei Level 4 nur für den Champion. Uplift-Plots (Qini-Kurve, Uplift-by-Percentile, Treatment-Balance) laufen ebenfalls immer für alle Modelle. Die DRTester-Nuisance-Modelle nutzen leichtere Varianten (n_estimators≤100, cv=5) für schnelleres Fitting.

**Trade-offs bei Level 3–4:**

*Tuning — Speed vs. Hyperparameter-Qualität:*  
Optuna (TPE) lernt aus vorherigen Trial-Ergebnissen, welche Hyperparameter-Regionen vielversprechend sind. Bei parallelen Trials fehlen diese Ergebnisse teilweise. Beispiel mit 50 Trials auf 64 Kernen: Level 2 läuft komplett sequentiell (jeder Trial voll informiert), Level 3 hat ~12 Wellen (je 4 parallele Trials), Level 4 hat ~6 Wellen (je 8 Trials bei LightGBM, ~8 Wellen je 6 bei CatBoost). Auf noch größeren Maschinen (z. B. 250 Kerne) greifen dieselben Caps — mehr Kerne erhöhen die Kerne pro Fit, nie die parallelen Trials. Optuna kompensiert mit der „Constant Liar"-Strategie, aber die Exploration ist bei Level 4 weniger gezielt. Die n_startup_trials (zufällige Trials vor TPE-Exploration) skalieren mit der Anzahl paralleler Jobs: `max(parallel_jobs, min(10, n_trials//5))`. Dadurch hat TPE nach der ersten Welle genug Datenpunkte zum Lernen.

*Training — Speed vs. RAM:*  
Die CV-Fold-Ergebnisse sind mathematisch identisch, egal ob sequentiell oder parallel. Der Trade-off ist rein RAM: Level 3 hält 2–4 EconML-Modelle gleichzeitig im Speicher (~2–3× Baseline), Level 4 hält alle Folds (~3–5× Baseline). Bei großen Datensätzen (>500k Zeilen) kann Level 4 den Kernel killen.

*CatBoost vs. LightGBM bei Level 3–4:*  
CatBoost's Symmetric-Tree-Algorithmus skaliert schlechter mit wenigen Threads pro Fit als LightGBM. Deshalb werden bei CatBoost automatisch weniger parallele Workers gestartet, dafür mit mehr Threads pro Worker. Beispiel 16 Kerne, Level 4: LightGBM 8 Trials × 2 Kerne, CatBoost 4 Trials × 4 Kerne. Die gesamte CPU-Auslastung bleibt gleich, aber CatBoost nutzt die Threads effizienter.

*CausalForestDML und CausalForest:*  
CausalForestDML und CausalForest durchlaufen externe K-Fold Cross-Validation wie alle anderen Modelle. Die CV-Folds laufen immer sequentiell — der interne GRF (Generalized Random Forest) nutzt joblib-Prozesse für die Baum-Parallelisierung, die in Threads zu Deadlocks führen würden. Jeder Fold bekommt alle CPU-Kerne.

**Empfehlung:** Level 3 bietet den besten Gesamtkompromiss. Level 4 nur bei ausreichend RAM und wenn Speed kritisch ist. Level 2 für maximale Tuning-Qualität und minimalen RAM.

**Warum?**  
Ohne festen Seed werden Ergebnisse (insb. bei Optuna und Subsampling) schwer vergleichbar.
Level 3 ist der empfohlene Default (bester Kompromiss aus Exploration und Geschwindigkeit).

---

## `data_processing` – Datenumfang & Validierungsmodus

```yaml
data_processing:
  reduce_memory: true
  df_frac: null
  validate_on: "cross"   # "cross" | "external"
  cross_validation_splits: 5  # Äußere CV für Out-of-Fold CATE-Predictions
  dml_crossfit_folds: 5       # Internes Nuisance-Cross-Fitting (EconML-Default=2)

> **Hinweis:** Alle Cross-Validations verwenden `StratifiedKFold(shuffle=True)` mit Stratifizierung auf T×Y (Treatment × Outcome). Das garantiert balancierte Grundgruppen in jedem Fold — kritisch für kausale Inferenz, da DML-Residuals sonst systematisch verzerrt werden können.

  mc_iters: null          # Monte-Carlo-Iterationen für DML/DR Nuisance (null = EconML-Default)
  mc_agg: "mean"          # Aggregation über mc_iters: "mean" oder "median"
```

- `reduce_memory`: Datentypen automatisch downcasten (float64 → float32, int64 → int16/int32 etc.). Spart ca. 40–60% Arbeitsspeicher bei minimalem Präzisionsverlust. Wird sowohl in der DataPrep- als auch in der Analyse-Pipeline angewendet.
- `df_frac` (optional): Anteil der Daten für schnelle Tests (z. B. `0.1`)
- `validate_on`:
  - `"cross"`: Cross‑Predictions (robust, Standard). Kombinierbar mit einer Eval-Maske (`data_files.eval_mask_file`) für TMES — in diesem Fall wird die Maske vor dem Training angewendet, Mask-Rows werden als Holdout zurückgehalten, und die Pipeline läuft wie External Eval (kein äußeres CV, Training nur auf ~mask-Rows).
  - `"external"`: Training auf `data_files` (x/t/y_file), Evaluation auf separatem Datensatz (`eval_x/t/y_file`). Erfordert, dass die eval-Dateien in `data_files` angegeben sind. Kein Data-Leakage — der Preprocessor wird nur auf den Trainingsdaten gefittet.
- `cross_validation_splits`: **Äußere Fold-Anzahl** für Out-of-Fold CATE-Predictions. Alle Modelle durchlaufen K-Fold CV für echte OOF-Vorhersagen. Standard: 5.
- `dml_crossfit_folds`: **Internes Nuisance-Cross-Fitting** für DML/DR-Modelle in Produktion. Steuert wie viele Folds für die Residualisierung `Y − E[Y|X]` verwendet werden. Default: 5 (EconML-Default wäre 2). Synchronisiert mit `tuning.cv_splits` und `final_model_tuning.cv_splits` — alle inneren CVs werden über die UI als ein Wert gesteuert.
- `mc_iters` (optional): Monte-Carlo-Iterationen für die Nuisance-Schätzung der DML/DR-Modelle. Bei `mc_iters: 3` wird das gesamte Nuisance-Cross-Fitting 3× wiederholt, was die Varianz der CATE-Schätzungen um ca. Faktor 3 senkt. Kosten: ~linearer Anstieg der Laufzeit. `null` = EconML-Default (1 Iteration).
- `mc_agg`: Aggregation der Monte-Carlo-Iterationen. `"mean"` (Standard) oder `"median"` (robuster bei Ausreißern in den Nuisance-Prädiktionen).

**Warum?**  
Für Entwicklung/Iteration wird häufig mit Teilmengen gearbeitet, während finale Runs auf dem vollen Datensatz
laufen sollen. Der Validierungsmodus ist zudem entscheidend für die Stabilität der Uplift‑Kennzahlen.

---


## `treatment` – Treatment-Typ (Binary vs. Multi)

```yaml
treatment:
  type: binary        # "binary" | "multi"
  reference_group: 0  # Baseline/Control-Gruppe
```

- `type`: Steuert, ob die Pipeline für binäres Treatment (T in {0,1}) oder Multi-Treatment (T in {0,1,...,K-1}) laeuft.
  Bei `"multi"` werden SLearner, TLearner, XLearner, CausalForest und NonParamDML automatisch blockiert, da diese nur Binary Treatment unterstützen (NonParamDML: econml beschränkt das nichtparametrische Final-Model auf Binary Treatment).
- `reference_group`: Welche Treatment-Gruppe als Control/Baseline dient (typisch 0).

**Wichtig:** Bei `type: "multi"` ändert sich die Struktur der Predictions und Evaluationsmetriken:
- Statt einer CATE-Spalte gibt es K-1 Spalten (eine pro Treatment-Arm vs. Control).
- Statt eines skalaren Qini-Koeffizienten gibt es pro-Arm-Metriken plus einen globalen Policy-Value.
- Die Champion-Auswahl sollte bei MT auf `metric: policy_value` umgestellt werden.

---


## `bundle` – Bundle-Export für Production

```yaml
bundle:
  enabled: false
  base_dir: "bundles"
  bundle_id: null
  log_to_mlflow: true
```

- `enabled`: Export am Ende von `run_analysis.py` aktivieren/deaktivieren
- `base_dir`: Zielordner, unter dem das Bundle-Verzeichnis angelegt wird
- `bundle_id`: optionaler fixer Name des Bundle-Verzeichnisses; `null` erzeugt einen Zeitstempel-Namen
- `log_to_mlflow`: zusätzliches Logging des erzeugten Bundle-Verzeichnisses als MLflow-Artefakt

**CLI-Overrides:**
- `--export-bundle` erzwingt Export
- `--no-export-bundle` deaktiviert Export
- `--bundle-dir` überschreibt `base_dir`
- `--bundle-id` überschreibt `bundle_id`

## `feature_selection` – optionale Feature‑Filter

```yaml
feature_selection:
  enabled: true
  methods: [catboost_importance, causal_forest]   # Union der Top-Features
  max_features: 77                                # Exakte Ziel-Anzahl Features nach Selektion
  correlation_threshold: 0.9
```

- `enabled`: Schaltet Feature‑Selektion an/aus.
- `methods`: Liste der Importance-Methoden. Mehrere können kombiniert werden – die Ergebnisse werden per Union zusammengeführt.
  - `"catboost_importance"`: CatBoost-Regressor auf Outcome (Y), Gain-Importance. Nutzt native kategorische Splits und Ordered Boosting — stabilere Importance als LightGBM bei vielen kategorialen Features.
  - `"lgbm_importance"`: LightGBM-Regressor (GBDT) auf Outcome (Y), Gain-Importance. Schnell, gut bei vielen Features.
  - `"causal_forest"`: EconML GRF CausalForest Feature-Importances. Direkte GRF-Implementierung ohne Nuisance-Fitting; erfasst kausale Relevanz (welche Features die Heterogenität des Treatment-Effekts treiben). **Kann keine fehlenden Werte verarbeiten** – wird bei NaN in den Daten automatisch übersprungen.
  - `"none"`: Keine Importance-Filterung.
- `max_features`: **Exakte Ziel-Anzahl** Features nach Selektion (Default: 77). Bei mehreren Methoden liefert zunächst jede Methode ihre Top-`ceil(max_features / n_methods)` Features (garantierte Repräsentation), die per Union zusammengeführt werden. Anschließend wird das Ergebnis auf exakt `max_features` gebracht: ist die Union **größer**, wird per Konsens-Rang (Summe der Importance-Positionen über alle Methoden) gekappt; ist sie **kleiner** (weil sich die Methoden überschneiden), wird mit den global bestbewerteten verbleibenden Features aufgefüllt. Es kommen also genau `max_features` Features heraus — Ausnahme: der Feature-Pool nach dem Korrelationsfilter ist kleiner als `max_features`, dann werden alle verbleibenden behalten.
- `correlation_threshold`: Korrelationsfilter (Pearson + Spearman). Bei |corr| > Schwellwert wird das Feature mit der **niedrigeren aggregierten Importance** entfernt. Die Importance des entfernten Features wird auf den überlebenden Partner addiert (Importance-Umverteilung), um das Splitting-Problem bei korrelierten Features zu korrigieren.

**Vierstufiger Prozess:**
1. Importances auf allen Features berechnen
2. Korrelationsfilter: bei korrelierten Paaren das weniger wichtige entfernen (importance-gesteuert)
3. Importance-Umverteilung: Importance des entfernten Features auf den Partner addieren
4. Auf das exakte Feature-Budget bringen: Top-N pro Methode per Union, dann per Konsens-Rang kappen (bei Überschreitung) bzw. mit den global bestbewerteten Features auffüllen (bei Unterschreitung durch Überschneidungen)

**Warum Union?**
Die prädiktive Relevanz (Outcome-Importance) und die kausale Relevanz (CATE-Heterogenität) überlappen oft nur teilweise. Ein Feature kann stark prädiktiv für das Outcome sein, aber keinen heterogenen Treatment-Effekt haben (und umgekehrt). Durch die Union werden beide Perspektiven berücksichtigt.

**Kategorische Features:** Die LightGBM-Importance-Berechnung nutzt automatisch native kategoriale Splits (via `categorical_feature`). Dadurch werden kategorische Features korrekt bewertet und nicht systematisch unterbewertet.

**Parallelisierung:** Die Importance-Methoden laufen immer sequentiell, aber jede Methode bekommt alle CPU-Kerne (`n_jobs=-1`). GRF nutzt bei großen Datensätzen (>100k Zeilen) automatisch stratifiziertes Subsampling für schnelle Berechnung. Bei Level 1 wird nur ein Kern pro Fit verwendet (`n_jobs=1`).

---

## `models` – welche kausalen Learner trainiert werden

```yaml
models:
  models_to_train:
    - "SLearner"
    - "TLearner"
    - "XLearner"
    - "DRLearner"
    - "NonParamDML"        # DML-Variante (nichtlinear, frei wählbares Final-Modell)
    - "ParamDML"           # DML-Variante (linear, nutzt EconMLs LinearDML)
    - "CausalForestDML"    # DML-Residualisierung (model_y/model_t) + Causal Forest als letzte Stufe
    - "CausalForest"                # Reiner Causal Forest (direkte Effektschätzung, ohne Nuisance-Modelle)
  ensemble: true           # Gleichgewichtetes Ensemble aller trainierten Modelle (optional)
```

Nur diese Modellnamen sind gültig. Allgemeine Kürzel wie `"DML"` sind nicht erlaubt, damit Konfiguration und Registry eindeutig bleiben.

**Hinweis zu `CausalForest`:**  
Reiner Causal Forest (`econml.grf.CausalForest`) ohne DML-Residualisierung. Schätzt den Treatment-Effekt direkt mit Honest Estimation. Keine Nuisance-Modelle nötig, kein Base-Learner-Tuning. Nur Binary Treatment, keine NaN-Toleranz. Optionale Forest-Parameter-Optimierung über CausalForest-Tuning (CFT) per Optuna (`causal_forest.tune_enabled: true`).

**Criterion (`mse` vs `het`):** Der CausalForest Optuna-Tuning variiert auch das Split-Criterion. `"mse"` (Default) bestraft Splits mit niedriger Treatment-Varianz und liefert stabilere Schätzungen. `"het"` maximiert reine Effekt-Heterogenität (aggressiver). Der R-Score auf dem Val-Fold entscheidet datengetrieben.

Der `CausalForestAdapter` erbt von `BaseCateEstimator` — CausalForest nimmt damit vollwertig am Ensemble (`ShapeSafeEnsembleCate`) teil.

**Hinweis zu `ensemble`:**  
Nutzt rubins `ShapeSafeEnsembleCate` mit gleichgewichteten (`1/N`) Vorhersagen aller trainierten Modelle (rubin-eigene Alternative zu EconMLs `EnsembleCateEstimator`; Mitglieder-Outputs werden shape-normalisiert, bevor gemittelt wird). Alle Modelle liefern Out-of-Fold Cross-Predictions aus externer K-Fold CV. Das Ensemble nimmt an der Champion-Selektion teil. Beim Bundle-Export werden alle Modelle auf vollen Daten refittet und das Ensemble self-contained aus den refitteten Mitgliedern neu aufgebaut — unabhängig davon, ob es Champion ist.

**Hinweis zu `ParamDML`:**  
`ParamDML` nutzt intern EconMLs `LinearDML`. Das bedeutet, das Final-Modell nimmt eine **lineare CATE-Struktur** an
(CATE(X) = X · β). Für nichtlineare CATE-Schätzung eignet sich `NonParamDML` besser, da dort das Final-Modell
frei wählbar ist (z. B. LightGBM-Regressor).

**Hinweis zu Binary Treatment / Binary Outcome:**  
Alle DML-Modelle (`NonParamDML`, `ParamDML`, `CausalForestDML`) sowie `DRLearner` werden in rubin mit
`discrete_treatment=True` und `discrete_outcome=True` erstellt. Das stellt sicher, dass EconML intern
die korrekte Cross-Fitting-Logik für binäre Variablen verwendet (Klassifikatoren für die Nuisance-Modelle
`model_y`, `model_t`, `model_propensity` und `model_regression`). Die Meta-Learner (`SLearner`, `TLearner`, `XLearner`)
verwenden hingegen **Regressoren** als Outcome-Modelle, da EconML intern
`model.predict()` aufruft – ein Classifier gibt dort nur 0/1 (Klassen-Labels) zurück, ein Regressor
liefert E[Y|X] ∈ [0,1] (kontinuierliche Wahrscheinlichkeit), was für die CATE-Berechnung benötigt wird.
`DRLearner.model_regression` ist seit `discrete_outcome=True` ebenfalls ein Classifier (EconML nutzt `predict_proba()`).

**Hinweis zu fehlenden Werten:**  
Alle Modelle setzen `allow_missing=True` — EconML lässt NaN durch die Eingabevalidierung, und
CatBoost (`nan_mode="Min"`) sowie LightGBM (`use_missing=True`) verarbeiten NaN nativ als
separate Split-Kategorie. **Ausnahme:** `CausalForestDML` und `CausalForest` (GRF) —
der GRF-Forest nutzt X als Split-Features und kann keine NaN-Werte verarbeiten.
`CausalForestDML` hat bewusst *kein* `allow_missing`, damit EconML NaN in X sofort ablehnt.
Enthält der Datensatz fehlende Werte, werden diese Modelle automatisch übersprungen.


---

## `base_learner` – Basismodell (LightGBM oder CatBoost)

```yaml
base_learner:
  type: "catboost"      # "catboost" (Default), "lgbm" oder "both"
  fixed_params: {}
```

- `type`: Auswahl des Base Learners. Bei `"both"` werden CatBoost und LightGBM im Tuning gegeneinander getestet — Optuna wählt pro Task den besseren Learner. Tuning-Trials werden verdoppelt (faire Allokation).
- `fixed_params`: Parameter, die direkt für alle Nuisance-Modelle (Outcome, Propensity) gesetzt werden. Relevant wenn `tuning.enabled: false` – dann werden diese statt der getunten Parameter verwendet. Wenn Tuning aktiv ist, werden `fixed_params` ignoriert und die Optuna-Ergebnisse genutzt.

**Praxisempfehlungen:**
- LightGBM: schnell, sehr gut für viele numerische Features
- CatBoost: robust, oft stark bei kategorischen Features

**Wichtig:** Beim Wechsel des Base Learners ändern sich die verfügbaren Parameter-Namen (z.B. `n_estimators` bei LightGBM vs. `iterations` bei CatBoost). Die `fixed_params` und `final_model_tuning.fixed_params` sollten dann ebenfalls angepasst werden.

**Kategorische Features:** EconML konvertiert X intern zu numpy-Arrays, wodurch pandas `category`-Dtypes verloren gehen. rubin löst dieses Problem automatisch: Vor dem Training werden die `fit()`, `predict()`, `predict_proba()` und `score()`-Methoden von CatBoost so gepatcht, dass `cat_features` bei jedem internen Aufruf mitgegeben und X von numpy-float zu einem DataFrame mit int32-Kategorien konvertiert wird. Für LightGBM wird nur `fit()` gepatcht (`categorical_feature`), da LightGBM float-Kategorien bei `predict()` nativ akzeptiert. Zusätzlich setzt rubin `max_ctr_complexity=1` (keine automatischen Feature-Kombinationen — bei vielen kat. Features extrem langsam) und `one_hot_max_size=2` (CatBoost-Default). Ordered Boosting und Ordered Target Statistics bleiben vollständig erhalten.

**Externe Cross-Validation und internes Cross-Fitting:**

Alle Modelle — Meta-Learner (SLearner, TLearner, XLearner), DML-Familie (NonParamDML, ParamDML, CausalForestDML), DRLearner und CausalForest — durchlaufen im Cross-Modus (`validate_on: cross`) externe K-Fold Cross-Validation. So erhält jede Beobachtung eine CATE-Prediction aus einem Modell, das sie nicht gesehen hat (echte Out-of-Fold-Garantie). Im External-Modus (`validate_on: external`) entfällt die externe CV: Single-Fit auf den Trainingsdaten, Evaluation auf den separaten Eval-Dateien — die Out-of-Sample-Garantie kommt dort aus der Datentrennung selbst.

DML/DR-Modelle nutzen *zusätzlich* internes Cross-Fitting für die Nuisance-Residualisierung (model_y, model_t, model_propensity). Dieses interne Cross-Fitting erzeugt OOF-Residuals für die Nuisance-Komponenten, aber model_final (das CATE-Effektmodell) trainiert innerhalb jedes äußeren Folds auf allen Trainings-Residuals. Ohne externe CV wären die CATE-Predictions daher nicht out-of-fold.

```yaml
data_processing:
  cross_validation_splits: 5   # Äußere CV für Out-of-Fold CATE-Predictions
  dml_crossfit_folds: 5        # Internes Nuisance-Cross-Fitting (EconML-Default)
  mc_iters: null               # Monte-Carlo-Iterationen: null=1 Durchlauf, 2-3 empfohlen
  mc_agg: "mean"               # Aggregation: "mean" (Standard) oder "median" (robuster)
```

- `cross_validation_splits`: **Äußere Fold-Anzahl** für Out-of-Fold CATE-Predictions aller Modelle. Standard: 5.
- `dml_crossfit_folds`: **Internes Nuisance-Cross-Fitting** für DML/DR-Modelle in Produktion. Getrennt von der äußeren CV und von den Tuning-CVs. EconML-Default: 2.
- `mc_iters`: Wiederholt das interne Cross-Fitting N-mal mit unterschiedlichen Splits und mittelt die Residuals. Reduziert Varianz der Nuisance-Schätzung linear (mc_iters=3 → ~3× niedrigere Varianz). Kostet linear mehr Rechenzeit (nur Nuisance-Fits, model_final wird nur einmal gefittet).
- `mc_agg`: `"mean"` (Standard) oder `"median"` (robuster bei Ausreißern in den Residuals).

---

## `causal_forest` – Parameter für `CausalForestDML`

```yaml
causal_forest:
  forest_fixed_params: {}
  tune_enabled: false
  n_trials: 50
  single_fold: false
  scorer: auto            # auto → qini bei RCT, rscore bei observational; bei Multi-Treatment immer rscore. Weitere Option: qini_argmax (MT-Ranking)
  overfit_penalty: 0.0    # Train-Val-Gap-Penalty (empfohlen ~0.2–0.35)
  overfit_tolerance: 0.10 # Relativer Gap-Toleranz (10%)
  tune_models: []
  tune_max_rows: null
  search_space: {}
```

`CausalForestDML` kombiniert **DML‑Residualisierung** mit einem **Causal Forest** als letzter Stufe.
Damit gibt es zwei Ebenen, die man konfigurieren kann:

1) **Nuisance‑Modelle** (`model_y`, `model_t`) – das sind Base Learner wie bei anderen DML‑Verfahren.
   Diese werden über `base_learner` (und ggf. `tuning`) gesteuert.

2) **Forest‑Parameter** der finalen Forest‑Stufe – diese werden über `causal_forest` gesteuert.

Felder:

- `forest_fixed_params`: Feste Parameter, die immer an die Forest‑Stufe übergeben werden
  (z. B. `honest`, `n_jobs`, `min_samples_leaf`).
- `tune_enabled`: Wenn `true`, wird ein **Optuna-basiertes CausalForest-Tuning (CFT)** über
  4 kausale Parameter (max_depth, min_weight_fraction_leaf, min_var_fraction_leaf, criterion) durchgeführt. Alle anderen Forest-Parameter werden auf EconML-Defaults fixiert.
  CausalForestDML: Nuisance wird einmalig gecacht (`cache_values=True`), Trials ändern nur
  Forest-Parameter via `setattr()` + `refit_final()` (CausalForestDML hat kein `set_params()`).
  CausalForest: Pro Trial frischer Estimator mit Params im Konstruktor.
- `n_trials`: Anzahl Optuna-Trials für CFT (Default: 50).
- `single_fold`: Wenn `true`, wird nur 1 CV-Fold pro Trial evaluiert (5× schneller, weniger robust).
- `overfit_penalty`: Train-Val-Gap-Penalty (0 = deaktiviert, empfohlen ~0.2–0.35). Bestraft Konfigurationen mit hohem In-Sample vs. OOF-Score-Gap.
- `overfit_tolerance`: Relativer Gap-Toleranzwert (Default 0.10 = 10%).
- `overfit_max_penalized_gap`: Deckelt den bestraften relativen Gap (Saturierung, Default 1.0). Verhindert, dass die Penalty bei kleinem Val-Score (Qini/R-Score nahe 0) das Vorzeichen kippt oder die Selektion dominiert. `<=0` = kein Cap (unbeschränkt).
- `scorer`: Scoring-Modus für CFT. `auto` (Default) → `qini` bei RCT, `rscore` bei Beobachtungsdaten; bei Multi-Treatment immer `rscore` (das binäre `qini` wird von der Config-Validierung abgelehnt). Zusätzlich `qini_argmax` (Opt-in): Multi-Treatment-Ranking über alle Arme — jede Person wird nach ihrem besten geschätzten Effekt s(x)=max_k tau_k(x) gerankt, bewertet wird die Politik „gib jedem seinen empfohlenen Arm“ (Controls + passend behandelte Personen als Evidenz, Horvitz-Thompson-gewichtet über die Arm-Priors). Geeignet für Personen-Priorisierungs-Anwendungen; verrauschteres Signal als rscore, da nur ein Teil der behandelten Zeilen als Evidenz zählt. Bei K=2 numerisch exakt identisch zu `qini`. **Wichtig — wann qini_argmax kein Signal hat:** Ist der dominante Arm (nahezu) homogen wirksam (jeder profitiert ähnlich stark), trägt das Argmax-Ranking keine Ordnung — der Scorer meldet dann ehrlich Werte ≈ 0 und das Tuning hat kein Optimierungssignal (Diagnose: per-Arm-Qini des dominanten Arms liegt auf der Random-Linie bei gleichzeitig hohem `policy_value_T<k>`). In diesem Regime `rscore` verwenden — er optimiert die Genauigkeit der Effektfläche und funktioniert unabhängig von Ranking-Heterogenität. `qini` optimiert direkt die Ranking-Qualität (aggregierter OOF-Qini, kein Pruning). `rscore` nutzt den EconML RScorer (unabhängige Nuisance, Pruning möglich). Wird synchron mit FMT gesetzt.
- `tune_models`: Liste der Modelle für CFT. Mögliche Werte: `CausalForestDML`, `CausalForest`.
  Leere Liste = alle Forest-Modelle in der Modellauswahl.
- `tune_max_rows`: Max. Zeilen für CFT (RAM-Kontrolle). `null` = alle Daten.
- `search_space`: Low/High Overrides pro Float-Parameter. Beispiel:
  `{min_weight_fraction_leaf: {low: 0.001, high: 0.03}}`. Nicht überschriebene Parameter nutzen Defaults.
- `depth_choices`: Kategorische Auswahl für `max_depth`. Default: `[3, 5, 7, 10, 15, None]`.
  In der App als Chip-Selektoren konfigurierbar.
- `criterion_choices`: Kategorische Auswahl für `criterion`. Default: `[mse, het]`.
  In der App als Chip-Selektoren konfigurierbar.

**Wichtig:**

- `n_estimators` ist beim Tuning auf 100 fixiert (EconML tune()-Konvention). Production-Modelle verwenden 500 (konfigurierbar via `forest_fixed_params.n_estimators`).
  4 kausale Parameter werden getunt: max_depth, min_weight_fraction_leaf, min_var_fraction_leaf, criterion.
  `forest_fixed_params` werden im model_registry validiert (`_sanitize_forest_params`).
- **BLT** optimiert die Base Learner (model_y/model_t), **CFT** die Forest-Parameter — getrennt.
- Bei RCT wird model_t im CFT-Cache als `DummyClassifier(strategy="prior")` verwendet.

---

## `tuning` – Optuna‑Tuning der Base Learner

```yaml
tuning:
  enabled: true
  n_trials: 50
  timeout_seconds: null
  cv_splits: 5
  single_fold: false
  # metric und metric_regression sind fest: log_loss (Klassifikation) und
  # neg_mse (Regression). Beide messen Kalibrierung — Voraussetzung für
  # unverzerrte CATE-Schätzungen bei DML-Residualisierung.
  models: null
  max_tuning_rows: null
  optuna_seed: 42
  storage_path: null
  study_name_prefix: "baselearner"
  reuse_study_if_exists: true
```

**Kernidee:**  
Nicht die kausalen Learner selbst werden getunt, sondern die Base Learner, die intern verwendet werden
(Outcome‑Modelle, Propensity‑Modelle usw.). Optional werden getrennte Parameter‑Sets optimiert:

- Standardfall: identische Tuning-Aufgaben werden task-basiert zusammengefasst

**Modellauswahl (`models`):**  
Standardmäßig (`null`) werden die Nuisance-Modelle aller in `models.models_to_train` konfigurierten Modelle getuned. Mit einer expliziten Liste kann das Tuning auf bestimmte Modelle eingeschränkt werden. Tasks, die exklusiv für nicht-ausgewählte Modelle wären, werden übersprungen — geteilte Tasks bleiben, solange mindestens ein ausgewähltes Modell sie braucht. Nicht-ausgewählte Modelle verwenden `base_learner.fixed_params`. Das ist nützlich, wenn z.B. nur die DML-Nuisance-Modelle optimiert werden sollen und SLearner/TLearner mit festen Defaults laufen können.

**Metriken (`metric`, `metric_regression`):**  
`metric` und `metric_regression` sind **fest**: `log_loss` (Klassifikation) und `neg_mse` (Regression). Log-Loss misst die Kalibrierung der Nuisance-Vorhersagen P(T|X) und P(Y|X) — Voraussetzung für unverzerrte CATE-Schätzungen bei DML-Residualisierung (Bach et al., 2024). MSE auf binären Targets entspricht dem Brier Score. Andere Metriken (AUC, Accuracy) messen nur Diskrimination, nicht Kalibrierung, und sind daher für DML-Nuisance-Tuning ungeeignet.

**CV-Folds (`cv_splits`):**  
Innere Cross-Validation pro Tuning-Trial. Default: 5. Synchronisiert mit `dml_crossfit_folds` und `final_model_tuning.cv_splits` — alle inneren CVs nutzen denselben Wert. Höhere Werte stabilisieren die Trial-Bewertung, kosten aber linear mehr Rechenzeit pro Trial.

**Single-Fold-Tuning (`single_fold`):**  
Bei `single_fold: true` wird jeder Optuna-Trial nur auf **einem** zufällig gewählten Fold evaluiert statt auf allen K Folds. Das reduziert die Modell-Fits pro Trial von K auf 1 – bei 5 Folds also 5× schneller. Optuna (TPE) ist robust gegenüber verrauschteren Metriken, daher ist der Tradeoff für explorative Analysen oder große Datensätze sinnvoll. **Voraussetzung:** Der einzelne Val-Fold muss genug Minority-Fälle enthalten — empfohlen sind ≥ 100 (Minimum: ≥ 50) Fälle der kleineren Klasse: `min(n_treated, n_positive) / K`. Unterhalb von 50 ist die Metrik-Schätzung von einzelnen Samples dominiert und die HP-Auswahl quasi-zufällig (Collins et al. 2016: min. 100 Events für stabile Validation).

**Persistenz (`storage_path`)**  
Wenn `storage_path` gesetzt ist, wird die Optuna‑Study in SQLite persistiert (Fortsetzen/Analyse möglich).

**Max. Tuning-Rows (`max_tuning_rows`):**  
Begrenzt die Datenmenge für das Nuisance-Tuning (z.B. `200000`). Bei `null` werden alle Daten verwendet. Nützlich bei sehr großen Datensätzen, um die Tuning-Zeit zu begrenzen.



Die Task-Signatur berücksichtigt nicht nur den Learner-Typ, sondern auch die tatsächliche interne Lernaufgabe, u. a.:

- Base-Learner-Familie
- Objective-Familie
- Estimator-Task (Klassifikation/Regression)
- Datengrundlage bzw. Sample-Scope
- Nutzung des Treatment-Features
- Zieltyp

Dadurch werden nur wirklich gleiche Base-Learner-Aufgaben zusammengelegt.

**Hinweis zu `CausalForestDML`:**
`CausalForestDML` nutzt *zwei* Nuisance‑Modelle (`model_y`, `model_t`), die normale Base Learner sind.
Zusätzlich besitzt es eine Forest‑Stufe mit eigenen Forest‑Parametern.

- Das Optuna‑Tuning (`tuning`) betrifft weiterhin `model_y`/`model_t`.
- Die Forest‑Parameter können optional über **CausalForest-Tuning (CFT)** per Optuna optimiert werden
  (siehe Abschnitt `causal_forest`).

---

## `final_model_tuning` – Optuna‑Tuning des Final‑Modells

```yaml
final_model_tuning:
  enabled: false
  n_trials: 100
  models: null
  single_fold: false
  scorer: auto               # auto | qini | rscore | qini_argmax. auto = Qini bei RCT, R-Score bei Beobachtungsdaten; bei Multi-Treatment immer R-Score. qini_argmax = MT-Ranking über alle Arme
  overfit_penalty: 0.0
  overfit_tolerance: 0.10
  max_tuning_rows: null
  fixed_params: {}
```

Wofür ist das?

- Relevant für Modelle, die ein frei wählbares Final‑Modell besitzen (z. B. **NonParamDML**, **DRLearner**).
- Scorer-Auswahl: **Qini** (Default bei RCT) optimiert Ranking-Qualität (aggregierter OOF-Qini), **R-Score** (Default bei Beobachtungsdaten) optimiert pointwise CATE-Genauigkeit via EconML RScorer.
- DRLearner: nutzt immer den eingebauten DR‑basierten `score()+CV`.

Wichtige Regeln in der Pipeline:

- Das Tuning findet **nur einmal pro Run** statt.
- Um Val-Set-Overfitting zu vermeiden, nutzen BLT und FMT einen **separaten Seed** (`tuning_seed`) für die CV-Folds. Die gefundenen Hyperparameter werden für alle Training-Folds (mit `SEED`) wiederverwendet ("Locking").
- Siehe `docs/tuning_optuna.md → Val-Set-Overfitting-Schutz` für Details zum Dual-Seed-System.

Parameter:

- `enabled`: Schaltet das Final‑Model‑Tuning an/aus.
- `n_trials`: Anzahl Optuna‑Trials (sequentiell, cache_values: Nuisance einmalig gecacht, Trials fitten nur model_final via `refit_final()` mit allen CPU-Kernen).
- `models`: Liste der Modelle, die per FMT optimiert werden sollen (z.B. `[NonParamDML]`). Bei `null` werden alle FMT-fähigen Modelle getuned, bei einer expliziten Liste nur die genannten. Nicht getunte Modelle verwenden die `fixed_params`.
- `single_fold`: Bei `true` wird nur 1 äußerer OOF-Fold pro Trial evaluiert statt K. Reduziert die Pre-Fit-Nuisance von K auf 1 Fold und die Trial-Bewertungen von K auf 1 pro Trial. Gleiche Mindestanforderung wie BLT: min(n_treated, n_positive) / K ≥ 100 empfohlen.
- `overfit_penalty`: Train-Val-Gap-Penalty für model_final (0=deaktiviert). Bestraft Konfigurationen, deren Score auf Train deutlich besser ist als auf Val (OOF). Tolerance ist relativ: BLT Default 0.20 (20% Gap; die BLT-Penalty wirkt nur auf Meta-Learner, DML/DR werden nie bestraft), FMT Default 0.10 (10% Gap — CATE-Signal schwächer). Formel: `adjusted = val_score - penalty × scale × min(max(0, relative_gap - tolerance), max_penalized_gap)` mit `scale = |val_score|`, `relative_gap = gap / scale`. Der `overfit_max_penalized_gap`-Cap (Default 1.0) saturiert den Abzug.
- `max_tuning_rows`: Begrenzt die Datenmenge für das FMT (z.B. `200000`). Bei `null` werden alle Daten des Tuning-Splits verwendet.
- `fixed_params`: Feste Hyperparameter für das Final-Modell (`model_final`). Werden verwendet, wenn FMT deaktiviert ist oder wenn ein Modell nicht in `models` steht.

**Wichtig:** Das Final-Modell (`model_final`) erhält niemals die getunten Nuisance-Parameter (z. B. aus dem Base-Learner-Tuning für `model_y`/`model_t`). Ohne FMT verwendet `model_final` ausschließlich LightGBM/CatBoost-Standardwerte (bzw. `base_learner.fixed_params`). Damit wird verhindert, dass Classifier-optimierte Parameter (hoher `min_split_gain`, viele `min_child_samples`) den CATE-Baum zu einem Intercept kollabieren lassen.


## `selection` – Champion‑Auswahl (Model Registry)

```yaml
selection:
  metric: "qini"
  higher_is_better: true
  manual_champion: null
```

Beim Bundle‑Export wird eine Registry geschrieben, die alle Modelle inkl. Kennzahlen enthält und einen
**Champion** festlegt. In der Produktion wird standardmäßig der Champion verwendet.

- `metric`: Kennzahl für die automatische Champion-Auswahl.
  Bei Binary Treatment: `qini`, `auuc`, `uplift_at_10pct`, `uplift_at_20pct` oder `policy_value`.
  Bei Multi-Treatment: `policy_value` (empfohlen), `policy_value_T1`, oder arm-spezifisch `qini_T1`, `qini_T2`, etc.
- `higher_is_better`: Richtung der Kennzahl
- `manual_champion`: optionaler Override; falls gesetzt, wird dieses Modell unabhängig von der Kennzahl Champion

**Warum?**  
Das erleichtert den Übergang von „Analyse mit vielen Kandidaten“ zu „stabilem Produktionsmodell“.

---

## `shap_values` – Explainability‑Voreinstellungen

```yaml
shap_values:
  calculate_shap_values: true
  n_shap_values: 1000
  top_n_features: 20
  num_bins: 10
```

Diese Einstellungen steuern die SHAP-Analyse in der Analyse-Pipeline. Bei `calculate_shap_values: true` wird nach dem Bundle-Export automatisch ein SHAP-Schritt ausgeführt (zweistufiger Fallback: EconML SHAP-Plots → generische SHAP). Alle Artefakte werden als MLflow-Artefakte im selben Run geloggt.

- `calculate_shap_values`: Schaltet den Explainability-Schritt in der Analyse-Pipeline an/aus.
- `n_shap_values`: maximale Stichprobe für SHAP (Performance; Default 1000)
- `top_n_features`: wie viele Features im Report/Plot ausgegeben werden
- `num_bins`: Standard‑Segmentierung (z. B. 10 = Dezile) für Dependency-Plots
- `bin_strategy`: Binning der numerischen CATE-Profil-/Dependence-Plots. `quantile` (Default) bildet gleich besetzte Segmente — robust bei schiefen Verteilungen (Beiträge, Bestandsdauern); `width` stellt das alte Equal-Width-Verhalten bereit, bei dem Ausreißer fast leere Rand-Bins mit Rausch-Mittelwerten erzeugen können. Jeder Balken zeigt seine Besetzung (n=…); fehlende Werte erhalten einen eigenen „fehlend"-Balken statt still zu verschwinden.
- `value_labels`: Manuelle Rückbeschriftung kodierter Features in allen Explainability-Plots (CATE-Profile, SHAP-Dependence, Scatter-Achsen): `{Spaltenname: {Code: Fachlabel}}`, z. B. `{GESCHLECHT: {1: männlich, 2: weiblich}}`. Codes werden tolerant gematcht (`1`, `1.0`, `"1"` identisch). **Seit der Darstellungs-Optimierung meist unnötig:** Die Analyse lädt die Original-Beschriftungen automatisch aus dem DataPrep-Artefakt `encoding.obj` (liegt neben X.parquet; Code→Originallabel, gelernte nan-Kategorie → „fehlend“, Unbekannt-Code −1 → „unbekannt“) — kodierte Kategorien erscheinen damit von selbst mit ihren Fachbegriffen. `value_labels` bleibt für bewusste Umbenennungen (z. B. SAS-Format-Codes 1/2/3 → Fachlabels) und **gewinnt je Spalte/Code** über die automatischen Labels. Zusätzlich schneiden die Profile numerische Features sinnvoller: ganzzahlige Features mit wenigen Ausprägungen (≤ max(num_bins, 12), z. B. Codes, Flags, 1–5-Skalen) bekommen **einen Balken je Ausprägung** statt Pseudo-Quantil-Bereichen, und ganzzahlige Features mit vielen Ausprägungen **disjunkte Ganzzahl-Bereiche** („18–31“, „32–43“) statt überlappender Float-Grenzen. Reine Anzeige-Optionen ohne Einfluss auf Training oder Metriken.

**Hinweis:**  
Explainability ist bewusst als separater Schritt umgesetzt (kein Pflichtbestandteil eines Trainingslaufs).

---

## `optional_output` – lokale Ausgabe (zusätzlich zu MLflow)

```yaml
optional_output:
  output_dir: null
  save_predictions: false
  predictions_format: "parquet"
  max_prediction_rows: null
```

- `output_dir`: wenn gesetzt, werden ausgewählte Artefakte lokal geschrieben
- `save_predictions`: speichert Cross‑Predictions pro Modell (kann groß werden)
- `predictions_format`: `"parquet"` oder `"csv"`
- `max_prediction_rows`: optionales Limit, um I/O zu begrenzen

---

## `surrogate_tree` – Surrogate-Einzelbaum (Teacher-Learner)

```yaml
surrogate_tree:
  enabled: false
  min_samples_leaf: 50
  num_leaves: 31
  max_depth: null
```

Aktiviert einen Einzelbaum des konfigurierten Base-Learners (LightGBM/CatBoost mit `n_estimators=1`), der die CATE-Vorhersagen des Champions nachlernt (Teacher-Learner-Prinzip).

| Surrogate | Teacher | Wann trainiert |
|---|---|---|
| `SurrogateTree` | Champion (beliebiges Modell) | Wenn `enabled: true` |

- `enabled`: Aktiviert den Surrogate-Einzelbaum auf dem Champion.
- `min_samples_leaf`: Mindestanzahl an Beobachtungen pro Blatt — für statistisch belastbare Segmente. Wird auf `min_child_samples` (LightGBM) bzw. `min_data_in_leaf` (CatBoost, via `grow_policy=Lossguide`) gemappt. Hinweis: LightGBM garantiert die Untergrenze hart; CatBoost nutzt sie als Split-Steuerung ohne harte Garantie — einzelne Blätter können darunter liegen.
- `num_leaves`: Maximale Anzahl Blätter (leaf-wise Growth). Wirkt bei **beiden** Base-Learnern: LightGBM (`num_leaves`) und CatBoost (`max_leaves`, Lossguide). Steuert die Baumkomplexität direkt.
- `max_depth`: Maximale Baumtiefe. `null` bedeutet keine Begrenzung bei LightGBM (`-1`); bei CatBoost wird `16` (Maximum) verwendet — Lossguide-Bäume werden primär über `num_leaves`/`min_samples_leaf` begrenzt.

**Ablauf in der Analyse-Pipeline:** Der Surrogate wird nach der Evaluation des Champions trainiert, wenn `enabled: true`. Der Bundle-Export übernimmt exakt diesen Analyse-Baum (Objekt-Identität) — die Report-Kennzahlen (Qini, Tiefe, Blätter, Regeln) beschreiben damit genau das Modell, das in Produktion scored; ein Neubau erfolgt nur als geloggter Fallback.

- **K-Fold CV (Evaluation, Fold-Aligned, komplett leakage-frei):** Während der Cross-Prediction werden pro Fold K Champion-Modelle trainiert. Jeder Champion_k hat Fold k nie gesehen. Für Surrogate-Fold k wird Champion_k's Prediction auf den Train-Folds als Target verwendet — kein Informationspfad von Val-Samples ins Training. Fallback auf OOF-Predictions wenn Fold-Aligned nicht verfügbar.
- **Final-Fit (Produktion):** Surrogate wird auf Full-Data-Refit-Predictions des Champions trainiert (weniger Rauschen, keine Evaluation darauf).
- **Volle Evaluation:** Der Surrogate durchläuft dieselbe Evaluation wie der Champion — Metriken (Qini, AUUC, Uplift@K%), DRTester-Plots (BLP, Calibration, Qini/TOC-CIs, Policy Values), Uplift-Plots, Score-Redistribution, Custom Qini vs. Historisch.
- **Ensemble als Champion:** Fold-Aligned Predictions werden aus den Einzelmodellen gemittelt (leakage-frei).

**Production-Scoring:** Im Bundle ist der Surrogate als `SurrogateTree` verfügbar. In der Production-Pipeline kann er über `score_surrogate(X)` oder `score(X, model_names=["SurrogateTree"])` angesprochen werden.

---

# Wo wird die Konfiguration „global“ wirksam?

- **Analyse‑Pipeline** (`run_analysis.py`): nutzt *alle* oben beschriebenen Bereiche.
- **Bundle‑Export**: legt `config_snapshot.yml` ab (später für Production/Explainability nutzbar).
- **Production‑Pipeline** (`run_production.py`): liest primär Artefakte aus dem Bundle (Preprocessor/Modelle/Registry).
- **Explainability** (`run_explain.py`): nutzt CLI‑Parameter, übernimmt aber Voreinstellungen aus `config_snapshot.yml`, falls vorhanden.

Damit ist die Pipeline global über `config.yml` steuerbar, während Run‑spezifische Aspekte über CLI‑Parameter
gesetzt werden können.


### Overfit-Penalty (BLT: nur Meta-Learner)

Die BLT-Overfit-Penalty bestraft Hyperparameter-Konfigurationen mit großem Train-Val-Gap — **ausschließlich für Meta-Learner-Tasks** (S-/T-/X-Learner). Diese trainieren ihre Base-Models direkt und bilden den CATE ohne internes Cross-Fitting, weshalb deren Overfitting unmittelbar in die CATE durchschlägt. **DML/DR-Nuisances (`sample_scope == "all"`) werden nie bestraft**, unabhängig von der Konfiguration: Cross-Fitting + `mc_iters` + Neyman-Orthogonalität fangen ihr Overfitting bereits ab (Chernozhukov et al., 2018; Bach et al. 2024). Die Gating-Logik steckt in `BaseLearnerTuner._penalty_applies`.

Konfiguration:
- `tuning.overfit_penalty`: Stärke der BLT-Penalty. Default 0 (aktivierbar, z.B. 0.2). Wirkt nur auf Meta-Learner-Base-Models; für DML/DR-Tasks wird der Wert ignoriert.
- `tuning.overfit_tolerance`: Relativer Gap-Schwellwert, unter dem keine Penalty greift. Default: 0.20 (20%).
- `tuning.overfit_max_penalized_gap`: Cap auf den bestraften relativen Gap (Saturierung). Default: 1.0. Verhindert Sign-Flip/Dominanz bei kleinen Scores; `<=0` deaktiviert den Cap.

Formel (skalen-sicher): `scale = |val_score|`, `relative_gap = (train_score - val_score) / scale`, `adjusted = val_score - penalty × scale × max(0, relative_gap - tolerance)`. Penalty wirkt nur auf den finalen Trial-Score (K-Fold-Mittelwerte), nicht auf Einzelfold-Scores.

**Wann aktivieren:** Bei Meta-Learnern (S/T/X) gegen Base-Model-Overfitting (gute In-Sample-, aber schwache OOF-Werte) sowie auf der **Finalstufe** (FMT/CFT) bei Verdacht auf CATE-Overfitting. Für DML/DR-Nuisances hat die Einstellung keinen Effekt — deren Overfitting fängt das Cross-Fitting ab. Schwache Qini bei guten DML/DR-BLT-Scores deutet meist nicht auf Nuisance-Overfitting hin, sondern auf zu starke Nuisance-Regularisierung, instabile Propensities (nahe 0/1) oder ein Magnitude-vs-Ranking-Problem.
