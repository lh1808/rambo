const buildDataPrepYaml = (dp, cfg) => {
  const l=[],a=s=>l.push(s);
  const outPath = dp.outputPath||"runs/data";
  a("# rubin DataPrep – generiert von der Web-UI");
  a("");
  // data_files ist Pflicht in AnalysisConfig – Pfade zeigen auf DataPrep-Output
  a("data_files:");
  a(`  x_file: ${outPath}/X.parquet`);
  a(`  t_file: ${outPath}/T.parquet`);
  a(`  y_file: ${outPath}/Y.parquet`);
  if(dp.evalFiles && dp.evalFiles.filter(f=>f).length > 0) {
    a(`  eval_x_file: ${outPath}/X_eval.parquet`);
    a(`  eval_t_file: ${outPath}/T_eval.parquet`);
    a(`  eval_y_file: ${outPath}/Y_eval.parquet`);
  }
  if((dp.evalFileIdxs||[]).length > 0 || dp.evalFileIdx!=null) {
    a(`  eval_mask_file: ${outPath}/eval_mask.npy`);
  }
  a("");
  a("data_prep:");
  a("  data_path:");
  (dp.files||[""]).filter(f=>f).forEach(f => a(`    - "${f}"`));
  const _tgts = (dp.targets||[""]).filter(t=>t.trim());
  a(`  target: ${_tgts.length===1 ? _tgts[0] : "["+_tgts.join(", ")+"]"}`);
  a(`  treatment: ${dp.treatment||""}`);
  if(dp.scoreName) a(`  score_name: ${dp.scoreName}`);
  if(dp.featurePath) a(`  feature_path: "${dp.featurePath}"`);
  // Use-Case-Ausschlüsse aus der geschriebenen Liste (Komma/Zeilen getrennt)
  const uex = (dp.excludeFeaturesText||"").split(/[\n,;]+/).map(t=>t.trim()).filter(Boolean);
  if(uex.length>0) {
    a("  exclude_features:");
    uex.forEach(f => a(`    - "${f}"`));
  }
  a(`  output_path: ${outPath}`);
  a(`  delimiter: "${dp.delimiter||","}"`);
  if(dp.chunksize) a(`  chunksize: ${dp.chunksize}`);
  a(`  sas_encoding: ${dp.sasEncoding||"utf-8"}`);
  if(dp.fillNa && dp.fillNa!=="(keine)") a(`  fill_na_method: ${dp.fillNa}`);
  if(dp.binaryTarget !== undefined) a(`  binary_target: ${dp.binaryTarget ? "true" : "false"}`);
  if(dp.dedup && dp.dedupCol) {
    a("  deduplicate: true");
    a(`  deduplicate_id_column: ${dp.dedupCol}`);
  }
  // Gruppen-Spalte nur emittieren, wenn Dedup AUS ist: Die UI zeigt die beiden
  // als Alternativen (das Feld ist bei aktivem Dedup ausgeblendet) — ein
  // versteckter, früher eingegebener Wert darf die Config nicht verändern.
  if(!dp.dedup && dp.groupCol && dp.groupCol.trim()) a(`  group_column: ${dp.groupCol.trim()}`);
  // KGS8-Anreicherung: nur bei gesetztem Haken emittieren; kgs8_column nur
  // bei Abweichung vom Default "KGS8" (Backend ist case-insensitiv).
  if(dp.kgs8Enrich) {
    a("  kgs8_enrich: true");
    if((dp.kgs8File||"").trim()) a(`  kgs8_file: "${dp.kgs8File.trim()}"`);
    const _kc = (dp.kgs8Col||"").trim();
    if(_kc && _kc.toUpperCase() !== "KGS8") a(`  kgs8_column: ${_kc}`);
    // Referenz-Spalte nur bei echter Abweichung vom Eingangs-Namen emittieren
    // (Backend-Default: wie kgs8_column). Nexiga: beidseitig KGS8 -> leer.
    const _krc = (dp.kgs8RefCol||"").trim();
    if(_krc && _krc.toUpperCase() !== (_kc||"KGS8").toUpperCase()) a(`  kgs8_ref_column: ${_krc}`);
  }
  // PLZ-Anreicherung: Spiegel der KGS8-Emission. Sind BEIDE Haken gesetzt,
  // greift backendseitig automatisch geo_source_mode: finer (Default) -
  // die UI emittiert dafuer nichts Zusaetzliches.
  if(dp.plzEnrich) {
    a("  plz_enrich: true");
    if((dp.plzFile||"").trim()) a(`  plz_file: "${dp.plzFile.trim()}"`);
    const _pc = (dp.plzCol||"").trim();
    if(_pc && _pc.toUpperCase() !== "PLZ") a(`  plz_column: ${_pc}`);
    // Referenz-Spalte nur bei echter Abweichung vom Eingangs-Namen emittieren
    // (Backend-Default: wie plz_column). Nexiga-Standard: PLZ_5.
    const _prc = (dp.plzRefCol||"").trim();
    if(_prc && _prc.toUpperCase() !== (_pc||"PLZ").toUpperCase()) a(`  plz_ref_column: ${_prc}`);
  }
  // Datetime-Features: nur bei gesetztem Haken. Angehakte Spalten (erkannte,
  // um Feature-Auswahl-Abwahlen gefiltert, plus manuell ergaenzte) wandern je
  // immer in BEIDE Listen (both-Rolle) mit dem gewaehlten Modus (api/batch);
  // nicht angehakte erkannte Spalten verwirft default_role=drop - explizite
  // Listung gewinnt im Backend immer ueber die Default-Rolle.
  if(dp.dtFeatures) {
    a("  datetime_features: true");
    const _fsel = dp.featureSelection||{};
    const _sel = dp.dtCols||{};
    const _det = (dp.dtDetected||[]).filter(c=>_fsel[c]!==false).map(c=>String(c).toUpperCase());
    const _ex = (dp.dtExtra||[]).map(c=>String(c).toUpperCase());
    const _seen = new Set(); const _cols = [];
    [..._det, ..._ex].forEach(c=>{ if(!_seen.has(c)){ _seen.add(c); if(_sel[c]!==false) _cols.push(c); } });
    if(_cols.length>0){
      // Immer both-Rolle: Zyklik (je Modus) als Modell-Features UND
      // Jahr/Quartal/Kohorte als Benchmark-Segmente in den Seitenkanal
      // (ohne Doppelanlagen, kostet nichts, beruehrt das Modell nie).
      // Die EINE Entscheidung der Karten: was ist beim Scoring bekannt
      // (api = volle Zyklik; "keine Ausspielung" hat dieselbe
      // Informationslage und nutzt dieselbe Karte) vs. batch.
      const _mode = dp.dtScoringMode==="batch" ? "batch" : "api";
      a("  datetime_production:"); _cols.forEach(f=>a(`    - "${f}"`));
      a("  datetime_analysis:"); _cols.forEach(f=>a(`    - "${f}"`));
      a(`  datetime_scoring_mode: ${_mode}`);
    }
    // drop nur, wenn die Checkbox-Liste erkannte Spalten GEZEIGT hat - sonst
    // waere "nicht angehakt" nie eine Nutzerentscheidung gewesen (z. B. ohne
    // "Spalten erkennen"): dann greift der sichere Backend-Default analysis.
    if(_det.length>0) a("  datetime_default_role: drop");
  }
  if(dp.scoreAsFeature) a("  score_as_feature: true");
  if(dp.multiOpt) a(`  multiple_files_option: ${dp.multiOpt}`);
  if(dp.controlFileIndex>0) a(`  control_file_index: ${dp.controlFileIndex}`);
  if(dp.balanceTreat) a("  balance_treatments: true");
  // eval_file_index NUR im TMES-Modus emittieren — klebende Indizes aus einer
  // früheren TMES-Wahl dürfen eine Cross-Validation-Config nicht verändern
  // (sonst baut DataPrep Maske+Rollen und der Report zeigt Eval-Rollen trotz CV).
  if((dp.evalMode||"cross") === "tmes") {
    const _idxs = [...new Set([...(dp.evalFileIdxs||[]), ...(dp.evalFileIdx!=null?[dp.evalFileIdx]:[])])].sort((a,b)=>a-b);
    if(_idxs.length > 1) {
      a(`  eval_file_index:`);
      _idxs.forEach(i => a(`    - ${i}`));
    } else if(_idxs.length === 1) {
      a(`  eval_file_index: ${_idxs[0]}`);
    }
  }
  // Explizite Feature-Auswahl (manuell oder Dictionary)
  const fs = dp.featureSelection||{};
  const uexUpper = new Set(uex.map(x => x.toUpperCase()));
  // Listen-Einträge zählen als abgewählt — auch falls die Checkbox (Stand vor
  // Eintrag in die Liste) noch true wäre: eine Quelle der Wahrheit.
  // Geo-Schlüsselspalten: Die UI wählt sie beim Aktivieren der Anreicherung
  // automatisch AB (kein stilles Hineinrutschen in X) - hier entscheidet
  // allein der Haken: bewusst wieder angehakte Schlüssel werden emittiert
  // und sind dann zusätzlich Feature (explizite Listung gewinnt im Backend).
  const selectedFeatures = Object.entries(fs).filter(([k,v])=>v===true && !uexUpper.has(k.toUpperCase())).map(([k])=>k);
  const deselectedExists = Object.entries(fs).some(([k,v])=>v===false || uexUpper.has(k.toUpperCase()));
  if(deselectedExists && selectedFeatures.length > 0) {
    a("  features:");
    selectedFeatures.forEach(f => a(`    - "${f}"`));
  }
  // Explizite Datentypen (cat/num)
  const ct = dp.colTypes||{};
  const catCols = Object.entries(ct).filter(([k,v])=>v==="cat").map(([k])=>k);
  if(catCols.length > 0) {
    a("  categorical_columns:");
    catCols.forEach(c => a(`    - "${c}"`));
  }
  // Treatment-Mapping (replacement)
  const tm = dp.treatMap||{};
  if(Object.keys(tm).length>0) {
    a("  treatment_replacement:");
    Object.entries(tm).forEach(([k,v]) => a(`    "${k}": ${v}`));
  }
  // MLflow
  if(dp.dpMlflow) {
    a("  log_to_mlflow: true");
    a(`  mlflow_experiment_name: ${cfg.expName||"rubin"}`);
    if(dp.dpRunName) a(`  mlflow_run_name: ${dp.dpRunName}`);
  }
  // Eval-Dateien (separater Datensatz, Preprocessor wird nur auf Train gefittet)
  if(dp.evalFiles && dp.evalFiles.filter(f=>f).length > 0) {
    a("  eval_data_path:");
    dp.evalFiles.filter(f=>f).forEach(f => a(`    - "${f}"`));
  }
  return l.join("\n");
};

// ── DataPrep Page ──