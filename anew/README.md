# rubin – Analyse- und Production-Pipelines für Causal ML

Dieses Repository enthält eine modular aufgebaute Codebasis für kausale Modellierung
mit klarer Trennung zwischen **Analyse** und **Production**.

Unterstützt werden:
- **Binary Treatment / Binary Outcome** (T ∈ {0, 1}, Y ∈ {0, 1})
- **Multi-Treatment / Binary Outcome** (T ∈ {0, 1, …, K-1}, Y ∈ {0, 1})

## Struktur

- `rubin/` – Kernlogik (Pipelines, Registry, Tuning, Feature-Selektion, Reporting)
- `app/` – Web-UI (React-Frontend + Flask-Backend)
- `run_dataprep.py` – Startpunkt Datenaufbereitung (optional)
- `run_analysis.py` – Startpunkt Analyse (erzeugt automatisch `analysis_report.html`)
- `run_production.py` – Startpunkt Production Scoring
- `run_explain.py` – Explainability auf Bundle-Basis
- `docs/` – ausführliche deutsche Dokumentation

## Schnellstart

### Environment aufsetzen (empfohlen: pixi)

[Pixi](https://pixi.sh) verwaltet alle Dependencies (Python, conda-forge, PyPI) automatisch
und erzeugt ein reproduzierbares Lockfile.

> **Standardweg: `pixi install --frozen`.** Das eingecheckte `pixi.lock` wird exakt so
> installiert, wie es im Repo liegt — **kein** Re-Solve, **keine** externen Zugriffe auf
> Repodata oder Conda↔PyPI-Mappings. Dafür sind **keine Vorab-Schritte nötig**; der Befehl
> funktioniert immer direkt.
>
> **Dauerhaft ohne Flag:** `export PIXI_FROZEN=true` (z. B. in `.devboxrc`/`.bashrc`) macht
> das Lockfile für **alle** pixi-Befehle bindend — auch für `pixi run` und `pixi shell`,
> die sonst wie ein `pixi install` ohne `--frozen` das Lockfile gegen `pixi.toml` prüfen
> und bei Abweichung neu auflösen (Netzzugriff). Für einen gewollten Re-Solve einmalig
> `PIXI_FROZEN=false pixi install` aufrufen.
>
> **Nur wenn ein neues `pixi.lock` erzeugt werden soll** — weil Dependencies in `pixi.toml`
> geändert wurden oder das Lockfile veraltet ist —, braucht der Re-Solve die beiden
> TLS-Variablen **bevor** `pixi install` (ohne `--frozen`) aufgerufen wird. Ohne sie
> scheitert die PyPI-Auflösung mit `invalid peer certificate: UnknownIssuer`:
>
> ```bash
> # Nur für den Re-Solve (neues pixi.lock) nötig — gern in .devboxrc/devbox-setup hinterlegen:
> export PIXI_TLS_ROOT_CERTS="all"   # Conda-Channels über Nexus
> export UV_NATIVE_TLS=true          # PyPI-Pakete über Nexus (uv/rustls)
> pixi install                       # löst neu auf und schreibt pixi.lock
> ```
>
> Das aktualisierte `pixi.lock` anschließend committen — danach gilt für alle wieder
> der Frozen-Standardweg.

```bash
cd rubin_repo
pixi install --frozen       # Environment exakt nach eingechecktem pixi.lock (keine Vorab-Schritte)
pixi run demo-data          # Synthetische Demo-Daten nach data/processed/ (für den Smoke-Test)
pixi run analyze-quick      # Smoke-Test (erwartet X/T/Y.parquet unter data/processed/ — Demo-Daten oder eigene)
pixi run app                # Web-UI starten
pixi run test               # Tests ausführen
```

Alle verfügbaren Tasks: `pixi task list`

> **Hinweis:** Das eingecheckte `pixi.lock` fixiert exakte Paketversionen — `pixi install
> --frozen` baut daraus auf jeder Maschine ein identisches Environment. Ein neues Lockfile
> entsteht nur bewusst über den Re-Solve-Weg im Kasten oben (TLS-Variablen exportieren,
> `pixi install` ohne `--frozen`, Lock committen). Die Dateien `requirements.txt` und
> `app/requirements_app.txt` dienen als pip-Fallback und werden über
> `pixi run sync-requirements` aus `pyproject.toml` generiert.

**Alternativ (ohne pixi):** Python 3.10+ mit `pip install -r requirements.txt`.

### DataPrep (optional, wenn X/T/Y noch nicht vorliegen)
Voraussetzung: In der verwendeten YAML-Konfiguration existiert eine Sektion `data_prep`.

```bash
pixi run dataprep -- --config configs/config_full.yml
# oder: python run_dataprep.py --config configs/config_full.yml
```

Hinweis: Eine separate `data_config.yml` ist in diesem Repository nicht erforderlich.
Alle relevanten Parameter für die Datenaufbereitung werden zentral über `config.yml`
gesteuert.

### Analyse
```bash
pixi run analyze -- --config config.yml
# oder: python run_analysis.py --config config.yml
```

### Analyse mit synchronem Bundle-Export
```bash
pixi run analyze -- --config config.yml --export-bundle --bundle-dir bundles
# oder: python run_analysis.py --config config.yml --export-bundle --bundle-dir bundles
```

### Production Scoring
```bash
pixi run score -- --bundle runs/bundles/<bundle_id> --x new_X.parquet --out scores.csv
# Schlankes Scoring-Environment (ohne mlflow/optuna/matplotlib/shap/flaml):
pixi run -e prod score -- --bundle runs/bundles/<bundle_id> --x new_X.parquet --out scores.csv
# Produktivsetzung (Config-getrieben, SAS-XPT + Monitoring-JSON, Domino-Job):
# siehe production/README.md (Referenz) und production/PRODUKTIVSETZUNG.md (Schritt-für-Schritt)
pixi run -e prod python production/run_scoring.py --config production/scoring_hr.yml
# oder: python run_production.py --bundle runs/bundles/<bundle_id> --x new_X.parquet --out scores.csv
# Standard: Champion aus model_registry.json
# Optional: --model-name NonParamDML oder --use-all-models
# Surrogate: --use-surrogate (interpretierbarer Einzelbaum)
# Geo-/Zeit-Features der Datenvorbereitung entstehen im Scoring aus den Rohspalten (Schlüssel, Zeitstempel);
# Overrides: --kgs8-file / --plz-file (Referenzdateien), --run-date (Batch-Zeitfeatures)
```

## CatBoost CPU-Optimierungen

Bei Datensätzen mit vielen kategorischen Features (>20) setzt rubin automatisch eine Performance-Optimierung:

- **`max_ctr_complexity=1`**: Keine automatischen Feature-Kombinationen. Default (4) generiert bei 74 kat. Features über 1 Mio. Kombinationen — extrem langsam. Individuelle Ordered Target Statistics und Ordered Boosting bleiben vollständig erhalten.

Diese Einstellung gilt für BLT, FMT, CF-Tuning, Feature-Selektion und Training.

## Web-UI

Interaktive Web-Oberfläche zur Konfiguration und Steuerung der Analyse-Pipeline:

```bash
# Mit pixi (empfohlen)
pixi run app

# Ohne pixi
pip install flask pandas pyarrow pyyaml
python -m app.server
```

Die UI führt durch alle Schritte: Datenvorbereitung (optional), Treatment-Typ und Vorlage, Modellauswahl, Tuning-Konfiguration, Parallelisierungs-Level, Config-Preview und Analyse-Start. Während der Analyse zeigt ein Live-Log-Fenster die Pipeline-Logs in Echtzeit. Erzeugt die gleiche YAML-Konfiguration, die auch direkt an `run_analysis.py` übergeben werden kann.

Architektur: React-Frontend (`app/frontend/index.html`) mit Flask-Backend (`app/server.py`). Die React-App wird als statische HTML vom Server ausgeliefert und kommuniziert über REST-API-Endpoints für Upload, Analyse-Start, Fortschritts-Tracking und Downloads.

### Build-Schritt (einmalig)

Die React-App nutzt React 18 und Babel. In Firmennetzen ohne CDN-Zugang müssen die Libraries einmalig eingebettet werden:

```bash
python scripts/build_app_html.py   # Braucht Internetzugang
```

Danach ist `app/frontend/index.html` selbständig (~3 MB) und funktioniert offline.

Für UI-Entwicklung: Der Quellcode liegt als nummerierte JSX-Fragmente in `app/src/01…14_*.jsx`; `python app/build_ui.py` baut daraus `app/rubin_ui_src.jsx` und `app/frontend/index.html` (immer als Paar committen). Gates: `python scripts/check_ui_sync.py` (Transpile + Byte-Sync) — Details in `docs/app_build.md`.

### Domino App-Deployment

Für das Deployment auf Domino Data Lab:

```bash
# Domino findet app.sh automatisch beim App-Deployment
# Keine manuelle Konfiguration nötig.
```

`app.sh` im Projektstamm konfiguriert Port und startet den Flask-Server. Details: `docs/domino_deployment.md`.

## Dokumentation

Siehe `docs/README_DE.md` für Einstieg und Details. Wichtige Themen sind:
- Konfiguration (`docs/konfiguration.md`)
- Optuna-Tuning (`docs/tuning_optuna.md`)
- Bundles (`docs/bundles.md`)
- Domino Deployment (`docs/domino_deployment.md`)
- Evaluation (`docs/evaluation.md`)
- Explainability (`docs/explainability.md`)
- Architektur und Entwicklerhinweise (`docs/architektur.md`, `docs/developer_guide.md`)

Abgedeckt sind unter anderem:
- Schema-Validierung in Production (inkl. `schema_report.json`)
- persistente Optuna-Studies (SQLite)
- Base-Learner-Tuning (BLT) mit Optuna (Bayesian TPE), Skill Scores und Overfit-Penalty
- CausalForest-Tuning (CFT) mit Optuna TPE über Forest-Parameter
- Uplift-Metriken (Qini, AUUC, Uplift@k, Policy Value)
- Final-Model-Tuning (NonParamDML, DRLearner): Optuna über die Final-Stage mit OOF-CV; Scorer konfigurierbar (`final_model_tuning.scorer`): `auto` → Qini bei RCT, R-Score bei Beobachtungsdaten, `qini_argmax` für Multi-Treatment
- Explainability (SHAP) integriert in die Analyse-Pipeline
- NaN-Toleranz: Alle Modelle außer CausalForestDML und CausalForest können mit fehlenden Werten umgehen (via LightGBM/CatBoost). CausalForestDML, CausalForest und die Feature-Selektionsmethode `causal_forest` (GRF) werden bei NaN automatisch übersprungen.
- Feature-Selektion: Drei Methoden per Union — `catboost_importance` (Default, CatBoost Gain), `lgbm_importance` (LightGBM Gain), `causal_forest` (kausale Relevanz). Top-N% pro Methode + Korrelationsfilter.
- Validierungsmodi: Cross-Validation (K-Fold), External (separater Eval-Datensatz, leakage-frei) und Train Many Evaluate Some (Eval-Maske auf Teilmenge)
- Parallelisierung: Konfigurierbar über `constants.parallel_level` (1–4). Level 3 (Default) parallelisiert Base Learner und CV-Folds via joblib. Kerne werden proportional aufgeteilt (keine Übersubskription)
- Kategorische Features: Automatisches Patching für EconML-Kompatibilität — LightGBM/CatBoost nutzen native kategoriale Splits (fit, predict, predict_proba, score), auch wenn EconML X intern zu numpy float64 konvertiert. dtypes.json wird automatisch erkannt.
- Internes Cross-Fitting: Alle DML-Modelle und DRLearner verwenden `cv=5` (Default) für Nuisance-Residuals. Konfigurierbar über `data_processing.dml_crossfit_folds`.
- Nachvollziehbarkeit je Quelldatei: Bei mehreren Eingangsdateien schreibt DataPrep `file_source.parquet` (Datei-Zuordnung je Zeile — Grundlage der Report-Sektion „Qini je Quelldatei" inkl. Vergleich gegen den historischen Score) und `row_provenance.parquet` (welche Original-Zeilen Deduplizierung/Treatment-Balance überlebt haben: Datei, Original-Zeilennummer, ID)
- Gruppen-Folds (`data_prep.group_column`): Mehrere echte Samples je Einheit (z. B. 2–3 Leads pro Partner) ohne Deduplizierung — DataPrep schreibt `groups.parquet`, die Analyse erkennt sie automatisch und hält alle Zeilen einer Gruppe im selben Fold: Cross-Prediction, BLT/FMT/CFT und EconML-internes Cross-Fitting (`fit(groups=…)`). Ohne Gruppen-Datei seed-identisches Verhalten wie bisher.
- TMES-Reproduzierbarkeit: `eval_mask.npy` und `file_source.parquet` werden von DataPrep UND vom Analyse-Lauf als MLflow-Artefakte geloggt — das Eval-Subset ist aus den Logs rekonstruierbar (`predictions[mask]`)

## Explainability

Explainability ist in die Analyse-Pipeline integriert: Bei `shap_values.calculate_shap_values: true` werden SHAP-Plots und Importance-Barplots automatisch für den Champion berechnet, als MLflow-Artefakte geloggt und in den HTML-Report eingebettet. Zweistufiger SHAP-Fallback: EconML SHAP-Plots → generische SHAP-Analyse.

Zusätzlich steht ein separater CLI-Runner für nachträgliche Ad-hoc-Analysen auf Bundle-Basis zur Verfügung:

```bash
pixi run explain -- --bundle runs/bundles/<bundle_id> --x new_X.parquet --out-dir explain
# oder: python run_explain.py --bundle runs/bundles/<bundle_id> --x new_X.parquet --out-dir explain
```

Hinweis zu Abhängigkeiten:
* Für die Methode `--method shap` wird das Paket `shap` benötigt.


## Beispiel-Konfigurationen (`configs/`)

Im Ordner `configs/` liegen mehrere vorkonfigurierte Beispiele für verschiedene Szenarien:

- `config_reference_all_options.yml`: vollständige Referenz mit **allen** Feldern (Nachschlagewerk)
- `config_quickstart.yml`: minimaler Einstieg – ein Modell, kein Tuning, kein Bundle
- `config_exploration.yml`: schnelle Iteration mit 10% Downsampling und wenigen Trials
- `config_standard.yml`: Standardkonfiguration mit CatBoost, Tuning und Ensemble
- `config_lgbm_intensiv.yml`: LightGBM mit gründlichem Tuning (80 Trials), Final-Model-Tuning, persistente Studies
- `config_catboost_standard.yml`: CatBoost mit moderatem Tuning (30 Trials) + Bundle-Export
- `config_catboost_intensiv.yml`: CatBoost mit gründlichem Tuning (80 Trials), Final-Model-Tuning, persistente Studies
- `config_dml_focus.yml`: Fokus auf DML-Familie (NonParamDML, DRLearner, CausalForestDML)
- `config_external_eval.yml`: Externe Validierung (separater Eval-Datensatz, kein Data-Leakage)
- `config_explainability.yml`: Feature-Selektion + erweiterte SHAP/Segment-Einstellungen
- `config_benchmark.yml`: Vergleich neuer Scores gegen einen historischen Score (S)
- `config_full.yml`: End-to-End mit DataPrep-Sektion (Pfade anpassen)
- `config_grf_focus.yml`: Fokus auf CausalForest-Familie (CausalForestDML, CausalForest) mit CF-Tuning
- `config_binary_treatment.yml`: Binary Treatment (T ∈ {0, 1}) mit allen BT-Modellen, FMT und Explainability
- `config_multi_treatment.yml`: Multi-Treatment-Szenario (T ∈ {0, 1, …, K-1}) mit DML-Modellen
- `config_speed.yml`: Speed-Tuning mit Single-Fold – für große Datensätze (>500k Zeilen)

Aufrufbeispiel:

```bash
pixi run analyze -- --config configs/config_standard.yml --export-bundle
# oder: python run_analysis.py --config configs/config_standard.yml --export-bundle
```


## Multi-Treatment

Neben dem klassischen Binary-Treatment-Szenario (T ∈ {0, 1}) unterstützt rubin auch
**Multi-Treatment** (T ∈ {0, 1, …, K-1}), z. B. für die Auswahl zwischen mehreren
Kampagnentypen.

Aktivierung in der Konfiguration:

```yaml
treatment:
  type: multi
  reference_group: 0

models:
  models_to_train:
    - NonParamDML
    - DRLearner
    - CausalForestDML

selection:
  metric: policy_value
```

**Wichtig:**
- SLearner, TLearner und XLearner sind bei Multi-Treatment nicht verfügbar.
- Statt eines skalaren CATE gibt es K-1 Effekt-Spalten (je Treatment-Arm vs. Control).
- Die Evaluation enthält pro-Arm-Qini/AUUC/Uplift-Werte, pro-Arm-Policy-Values
  (`policy_value_T{k}`) sowie einen globalen IPW-basierten `policy_value`.
- Für die Champion-Auswahl wird `metric: policy_value` empfohlen (alternativ:
  `policy_value_T1`, `qini_T1`, etc.).

Siehe `configs/config_multi_treatment.yml` für ein vollständiges Beispiel und
`docs/architektur.md` für Details zur Implementierung.


## Champion/Challenger (Model Registry)

Beim Bundle-Export wird automatisch ein `model_registry.json` erzeugt. Darin wird ein
**Champion-Modell** festgelegt (Standard für Produktion) und es werden alle trainierten
Modelle als **Challenger** dokumentiert.

Champion festlegen:

Soll nach fachlichem Review ein anderes Modell Champion werden, wird es in der
Analyse-Config festgelegt und die Analyse neu ausgeführt:

```yaml
selection:
  manual_champion: DRLearner   # muss in models.models_to_train stehen
```

Der Champion wird bewusst nicht nachträglich in `model_registry.json` umgeschrieben:
Der Surrogate-Einzelbaum lernt immer den Champion des Analyselaufs nach und würde
sonst ein anderes Modell erklären als den eingetragenen Champion.

Im Scoring ist unabhängig vom Champion jedes Modell des Bundles wählbar
(`--model-name` bei `run_production.py` bzw. `score_p_model` in der Scoring-Config).
