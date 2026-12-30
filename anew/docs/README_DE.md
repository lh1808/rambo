# Dokumentation (Deutsch)

Diese Dokumente beschreiben Nutzung, Konfiguration und Erweiterung des Frameworks. Die zentrale Konfiguration wird über `config.yml` gesteuert und beim Laden mit **Pydantic** strikt validiert.

- Architekturüberblick: `docs/architektur.md`
- Globale Konfigurationsreferenz: `docs/konfiguration.md`
- Tuning (Optuna BLT/FMT/CFT, Skill Scores, Overfit-Penalty, Dual-Seed): `docs/tuning_optuna.md`
- Evaluation (DRTester, native Uplift-Plots, Metriken): `docs/evaluation.md`
- Bundles/Production: `docs/bundles.md`
- Produktivsetzung Scoring (Datei- und saspy-Flow, Vorlagen, Betrieb): `production/PRODUKTIVSETZUNG.md` + `production/README.md`
- Explainability: `docs/explainability.md`
- Entwicklerleitfaden: `docs/developer_guide.md`
- Domino App-Deployment: `docs/domino_deployment.md`
- Web-UI Build-Prozess: `docs/app_build.md`


## Beispiel-Konfigurationen (`configs/`)

Im Ordner `configs/` liegen mehrere vorkonfigurierte Beispiele für verschiedene Szenarien:

- `config_reference_all_options.yml`: vollständige Referenz mit **allen** Feldern (Nachschlagewerk)
- `config_quickstart.yml`: minimaler Einstieg – ein Modell, kein Tuning, kein Bundle
- `config_standard.yml`: Standardkonfiguration mit CatBoost, Tuning und Ensemble
- `config_exploration.yml`: schnelle Iteration mit 10% Downsampling und wenigen Trials
- `config_speed.yml`: Speed-Tuning mit Single-Fold überall – für große Datensätze
- `config_catboost_standard.yml`: CatBoost mit moderatem Tuning (30 Trials) + Bundle-Export
- `config_catboost_intensiv.yml`: CatBoost mit gründlichem Tuning (80 Trials), Final-Model-Tuning, persistente Studies
- `config_lgbm_intensiv.yml`: LightGBM mit gründlichem Tuning (80 Trials), Final-Model-Tuning, persistente Studies
- `config_dml_focus.yml`: Fokus auf DML-Familie (NonParamDML, DRLearner, CausalForestDML)
- `config_grf_focus.yml`: Fokus auf CausalForest-Familie (CausalForestDML, CausalForest) mit CF-Tuning
- `config_external_eval.yml`: Externe Validierung – Training und Evaluation auf getrennten Datensätzen (kein Leakage)
- `config_explainability.yml`: Feature-Selektion + erweiterte SHAP/Segment-Einstellungen
- `config_benchmark.yml`: Vergleich neuer Scores gegen einen historischen Score (S)
- `config_full.yml`: End-to-End mit DataPrep-Sektion (Pfade anpassen)
- `config_multi_treatment.yml`: Multi-Treatment-Szenario (T ∈ {0, 1, …, K-1}) mit DML-Modellen
- `config_binary_treatment.yml`: Binary-Treatment-Referenz mit allen BT-Modellen, FMT und Explainability

Aufrufbeispiel:

```bash
pixi run analyze -- --config configs/config_standard.yml --export-bundle
# oder: python run_analysis.py --config configs/config_standard.yml --export-bundle
```


Diese Codebasis trennt **Analyse** und **Production** sauber voneinander:

- **Datenaufbereitung**: Mehrdatei-Merge, Treatment-Balance-Prüfung, kategorische Features, NaN-Behandlung, „Train Many, Evaluate Some" (Eval-Maske), Gruppen-Folds via group_column (Mehrfach-Samples je Einheit ohne Deduplizierung — groups.parquet hält alle Zeilen einer Gruppe im selben Fold, durchgängig bis ins EconML-Cross-Fitting)
- **Analyse-Pipeline**: Trainieren, Feature-Selektion (Korrelation + Importance-Union mit Umverteilung, exaktes Feature-Budget), 3-stufiges Tuning (BLT via Optuna + FMT mit OOF-CV + CFT für CausalForest, mit gedeckelter Overfit-Penalty (Meta-Learner-BLT + CATE-Finalstufe; DML/DR nie) und Skill Scores), Evaluieren (DRTester + native Uplift-Plots: Qini, Uplift-by-Percentile, Treatment-Balance + ATE-Barplot), Surrogate-Einzelbaum (Champion), Explainability (SHAP), HTML-Report mit klickbaren Plots (Lightbox).
- **Production-Pipeline**: Stabiles Scoring auf neuen Daten (inkl. Champion- und Surrogate-Option).

Die wichtigsten Einstiege:

- `run_analysis.py` – startet die Analyse-Pipeline (erzeugt `analysis_report.html`)
- `run_production.py` – startet die Production-Pipeline (Scoring)  
- `run_explain.py` – erzeugt Explainability-Artefakte auf Bundle-Basis  
- `config.yml` – zentrale Konfigurationsdatei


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
pixi run demo-data          # Synthetische Demo-Daten nach data/processed/
pixi run analyze-quick      # Smoke-Test (erwartet X/T/Y.parquet unter data/processed/)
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

### Analyse (ohne Bundle-Export)
```bash
pixi run analyze -- --config config.yml
# oder: python run_analysis.py --config config.yml
```

### Analyse mit synchronem Bundle-Export
```bash
pixi run analyze -- --config config.yml --export-bundle --bundle-dir bundles
# oder: python run_analysis.py --config config.yml --export-bundle --bundle-dir bundles
```

### Production Scoring mit Bundle
```bash
pixi run score -- --bundle runs/bundles/<bundle_id> --x new_X.parquet --out scores.csv
# Schlankes Scoring-Environment (ohne mlflow/optuna/matplotlib/shap):
pixi run -e prod score -- --bundle runs/bundles/<bundle_id> --x new_X.parquet --out scores.csv
# oder: python run_production.py --bundle runs/bundles/<bundle_id> --x new_X.parquet --out scores.csv
# Standard: Champion aus model_registry.json
# Optional: --model-name NonParamDML oder --use-all-models
# Surrogate: --use-surrogate (interpretierbarer Einzelbaum)
# Geo-/Zeit-Features der Datenvorbereitung entstehen im Scoring aus den Rohspalten (Schlüssel, Zeitstempel);
# Overrides: --kgs8-file / --plz-file (Referenzdateien), --run-date (Batch-Zeitfeatures)
```

### Optional: DataPrep aus derselben Konfiguration

Wenn du Rohdaten zuerst in `X.parquet`, `T.parquet`, `Y.parquet` (und optional `S.parquet`) überführen möchtest,
kannst du die DataPrepPipeline über die Sektion `data_prep` in der zentralen `config.yml` steuern.

```bash
pixi run dataprep -- --config config.yml
# oder: python run_dataprep.py --config config.yml
```

Hinweis: Eine separate `data_config.yml` ist in diesem Repository nicht erforderlich.
Alle relevanten Parameter der Datenaufbereitung sind in der Sektion `data_prep` der
zentralen Konfiguration abbildbar.


### Optional: Externe Validierung (separater Eval-Datensatz)

Für eine leakage-freie Evaluation auf einem separaten Datensatz:

1. In `data_prep`: `eval_data_path` setzen → Der Preprocessor wird nur auf den Train-Daten gefittet und auf die Eval-Daten nur transformierend angewendet.
2. In `data_processing`: `validate_on: "external"` setzen.
3. In `data_files`: `eval_x_file`, `eval_t_file`, `eval_y_file` auf die erzeugten Eval-Dateien zeigen lassen.

Die Analyse-Pipeline trainiert auf den vollen Trainingsdaten und evaluiert ausschließlich auf dem externen Datensatz. Tuning und Cross-Predictions laufen weiterhin intern auf den Trainingsdaten.


### Optional: Vergleich mit einem historischen Score

Wenn bereits ein historisches Scoring existiert, kann rubin die gleichen Uplift-Auswertungen
zusätzlich auch für diesen Score berechnen. Dazu wird in der Konfiguration eine Datei über
`data_files.s_file` angegeben (CSV oder Parquet mit Score-Spalte, Standard: `S`).

Wichtig ist die Richtung des Scores:

- `historical_score.higher_is_better: true` bedeutet: große Werte sind "gut" (Top-Scores zuerst behandeln).
- `historical_score.higher_is_better: false` bedeutet: kleine Werte sind "gut" (rubin invertiert intern für die Sortierung).

Die Kennzahlen werden in MLflow unter dem konfigurierten Namen `historical_score.name` geloggt


## Globale Konfiguration

Die gesamte Steuerung erfolgt zentral über eine YAML-Datei (typischerweise `config.yml`).
Alle relevanten Stellschrauben sind dort gebündelt, damit Läufe reproduzierbar und vergleichbar bleiben.

Priorität der Einstellungen:
- Kommandozeilenparameter (z. B. `--export-bundle`) überschreiben die YAML.
- Die YAML überschreibt interne Voreinstellungen.

Eine vollständige Referenz aller Felder (inkl. Begründungen und Empfehlungen) steht in `konfiguration.md`.

### Hinweise zu Tuning und "Locking"

Wenn Tuning aktiviert ist, werden bestimmte Evaluationsparameter automatisch "gelockt" (z. B. `selection.metric` kann nicht mehr zwischen Tuning und Evaluation wechseln). Das verhindert, dass Tuning auf eine Metrik optimiert, aber auf einer anderen evaluiert wird. Details in `docs/tuning_optuna.md`.
