const PDataPrep = ({dp,setDp,cfg,setCfg,setPg,onDpDone}) => {
  const [simCols,setSimCols] = useState(null);
  const [dictInputs, setDictInputs] = useState(null);
  const [featureFilter, setFeatureFilter] = useState("");
  const [dtAddText, setDtAddText] = useState("");
  const [dpRunning,setDpRunning] = useState(false);
  const [dpDone,setDpDone] = useState(false);
  const [dpProgress,setDpProgress] = useState(0);
  const [dpError,setDpError] = useState(null);
  const [detecting, setDetecting] = useState(false);
  const [detectError, setDetectError] = useState(null);
  const [applying, setApplying] = useState(false);
  const [applyError, setApplyError] = useState(null);
  const [exporting, setExporting] = useState(false);
  const [exportResult, setExportResult] = useState(null);
  const [dpTab, setDpTab] = useState("Dateipfade");
  // Lauf-Abschluss an die App melden (Nav-Ampel: grün erst nach ECHTEM
  // DataPrep-Lauf, nicht schon nach "Spalten erkennen") — Muster wie
  // onDoneChange in PRun. Effect NACH allen useState (docs/app_build.md).
  useEffect(() => { if(onDpDone) onDpDone(dpDone); }, [dpDone]);

  const files = dp.files || [""];
  const setFiles = (fn) => { setDetectError(null); setApplyError(null); setDp(prev => ({...prev, files: typeof fn==="function" ? fn(prev.files||[""]) : fn, targetValues: [], treatValues: [], detectedCols: null, dtDetected: [], nanCols: [], colStats: {}})); };
  const addFile = () => setFiles(prev => [...prev, ""]);
  const removeFile = (i) => setFiles(prev => prev.filter((_,j)=>j!==i));
  const updateFile = (i,v) => setFiles(prev => prev.map((f,j)=>j===i?v:f));

  // Column detection via Backend-API (/api/detect-columns)
  const detectColumns = async () => {
    setDetecting(true);
    setDetectError(null);
    const filePath = (files||[""])[0];
    if (!filePath || !filePath.trim()) {
      setDetectError("Bitte zuerst einen Dateipfad angeben.");
      setDetecting(false);
      return;
    }
    try {
      const res = await fetch("./api/detect-columns", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({path: filePath, target_column: (dp.targets||[""])[0], treatment_column: dp.treatment, delimiter: dp.delimiter || ","})
      });
      const data = await res.json();
      if (data.status === "done") {
        setSimCols(data.columns);
        const sel = {};
        data.columns.forEach(c => { sel[c] = true; });
        const tgtU = ((dp.targets||[""])[0]||"Y").toUpperCase();
        const trtU = (dp.treatment||"").toUpperCase();
        const scU = (dp.scoreName||"").toUpperCase();
        const geoKeyU = new Set([
          ...(dp.kgs8Enrich ? [(dp.kgs8Col||"KGS8").trim().toUpperCase()] : []),
          ...(dp.plzEnrich ? [(dp.plzCol||"PLZ").trim().toUpperCase()] : []),
        ]);
        data.columns.forEach(c => {
          if(c.toUpperCase()===tgtU || c.toUpperCase()===trtU || (scU && c.toUpperCase()===scU) || geoKeyU.has(c.toUpperCase())) sel[c]=false;
        });
        const defMap = {};
        (data.treat_values||[]).forEach((v,i) => { defMap[v] = i===0 ? 0 : i; });
        const nanDetected = (data.nan_cols||[]).length > 0;
        setCfg(prev => ({...prev, hasNaN: nanDetected, nanCols: data.nan_cols||[]}));
        setDp(prev => ({...prev, nRows: data.n_rows||0, detectedCols: data.columns, featureSelection: sel, treatValues: data.treat_values||[], treatMap: defMap, colTypes: data.dtypes||{}, dtDetected: data.datetime_cols||[], targetValues: data.target_values||[], nanCols: data.nan_cols||[], colStats: data.col_stats||{}}));
        setDetecting(false);
        return;
      }
      setDetectError(data.message || "Spaltenerkennung fehlgeschlagen.");
    } catch(e) {
      setDetectError("Backend nicht erreichbar: " + (e.message || "Netzwerkfehler") + ". Prüfe die Verbindung in der Sidebar.");
    }
    setDetecting(false);
  };

  const toggleType = (col) => {
    setDp(prev => {
      const types = {...(prev.colTypes||{})};
      types[col] = types[col] === "cat" ? "num" : "cat";
      return {...prev, colTypes: types};
    });
  };

  const exportDict = async () => {
    setExporting(true); setExportResult(null);
    try {
      const res = await fetch("./api/export-feature-dict", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          columns: simCols || [],
          featureSelection: dp.featureSelection || {},
          colTypes: dp.colTypes || {},
          target: (dp.targets||[""]).filter(t=>t.trim()),
          target_display: (dp.targets||[""]).filter(t=>t.trim()).join(" + "),
          treatment: dp.treatment || "T",
          scoreName: dp.scoreName || "",
          colStats: dp.colStats || {},
        })
      });
      const data = await res.json();
      if (data.status === "done") {
        setExportResult(data);
        if (data.path) setDp(prev => ({...prev, featurePath: data.path}));
      } else {
        setExportResult({error: data.message || "Export fehlgeschlagen."});
      }
    } catch(e) {
      setExportResult({error: "Backend nicht erreichbar: " + (e.message || "")});
    }
    setExporting(false);
  };

  // Use-Case-Ausschlüsse: geschriebene Liste (Komma/Zeilen), Prüfung gegen
  // die INPUT-Namen des Dictionaries (Tippfehler-Erkennung via Backend).
  const parseExcludes = (txt) => (txt||"").split(/[\n,;]+/).map(t=>t.trim()).filter(Boolean);
  const checkExcludes = async () => {
    if(!dp.featurePath) { setDictInputs({error:"Erst Feature-Dictionary-Pfad setzen."}); return; }
    try {
      const res = await fetch("./api/dictionary-inputs", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({path:dp.featurePath})});
      const data = await res.json();
      if(data.status==="ok") setDictInputs({inputs:data.inputs, n:data.n_inputs});
      else setDictInputs({error:data.message||"Prüfung fehlgeschlagen."});
    } catch(e) { setDictInputs({error:"Backend nicht erreichbar."}); }
  };
  const excludeEntries = parseExcludes(dp.excludeFeaturesText);
  // Live-Sperre: Einträge der Use-Case-Ausschlussliste sind in der
  // Spaltenauswahl unten ausgegraut und NICHT anwählbar (auch nicht über
  // "Alle") — Reaktivieren nur durch Entfernen aus der Liste oben. Eine
  // Quelle der Wahrheit, keine widersprüchlichen Zustände/Logs.
  const excludeSetUpper = new Set(excludeEntries.map(e => e.toUpperCase()));
  const isListedExcluded = (c) => excludeSetUpper.has(String(c).toUpperCase());
  // Prüf-Ergebnis gegen die Dictionary-INPUTs (null = noch nicht geprüft)
  const unknownExcludes = (dictInputs && dictInputs.inputs)
    ? excludeEntries.filter(e => !dictInputs.inputs.includes(e.toUpperCase()))
    : null;
  const toggleFeature = (col) => {
    if(isListedExcluded(col)) return;  // gesperrt: nur über die Liste oben lösbar
    setDp(prev => {
      const sel = {...(prev.featureSelection||{})};
      sel[col] = !sel[col];
      return {...prev, featureSelection: sel};
    });
  };
  const selectAll = (val) => {
    if(!simCols) return;
    const excl = new Set([...(dp.targets||[""]),dp.treatment||"",dp.scoreName||""].map(s=>(s||"").toUpperCase()));
    setDp(prev => {
      const sel = {...(prev.featureSelection||{})};
      simCols.forEach(c => { if(!excl.has(c)) sel[c] = (val === true && isListedExcluded(c)) ? false : val; });
      return {...prev, featureSelection: sel};
    });
  };

  const runDataPrep = async () => {
    setDpRunning(true); setDpDone(false); setDpProgress(0); setDpError(null);
    const outPath = dp.outputPath || "runs/data";
    try {
      // Config an Backend senden und DataPrep starten
      const yaml = buildDataPrepYaml(dp, cfg);
      const res = await fetch("./api/run-dataprep", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({yaml})
      });
      const startData = await res.json();
      if (startData.status === "error") {
        setDpError(startData.message || "Datenvorbereitung konnte nicht gestartet werden.");
        setDpRunning(false); setDpProgress(0);
        return;
      }
      // Polling: Fortschritt vom Backend abfragen
      const poll = async () => {
        try {
          const pr = await fetch("./api/progress");
          const state = await pr.json();
          setDpProgress(state.percent || 0);
          if (state.status === "done") {
            setDpRunning(false); setDpDone(true);
            let mlflowUpdate = {};
            try {
              const infoRes = await fetch(`./api/dataprep-info?output_path=${encodeURIComponent(outPath)}`);
              if (infoRes.ok) {
                const info = await infoRes.json();
                if (info.experiment_name) mlflowUpdate.expName = info.experiment_name;
                if (info.run_name) mlflowUpdate.dpRunName = info.run_name;
              }
            } catch(_e) {}
            // NaN-Spalten aus dem tatsächlichen Output (X.parquet) ermitteln,
            // nicht aus der Rohdatei. DataPrep kann Spalten entfernen, NaN füllen, etc.
            let postNanCols = [];
            try {
              const nanRes = await fetch("./api/detect-columns", {
                method: "POST", headers: {"Content-Type": "application/json"},
                body: JSON.stringify({path: outPath+"/X.parquet"})
              });
              const nanData = await nanRes.json();
              if (nanData.status === "done") {
                postNanCols = nanData.nan_cols || [];
              }
            } catch(_e) {}
            const nanAfterPrep = (dp.fillNa||"(keine)") === "(keine)" && postNanCols.length > 0;
            setDp(prev => ({...prev, nanCols: postNanCols}));
            const _evalMode = dp.evalMode || "cross";
            const hasEval = _evalMode === "external" && dp.evalFiles && dp.evalFiles.filter(f=>f).length > 0;
            const hasTmes = _evalMode === "tmes" && ((dp.evalFileIdxs||[]).length > 0 || dp.evalFileIdx != null);
            setCfg(prev => ({...prev,
              x_file:outPath+"/X.parquet", t_file:outPath+"/T.parquet", y_file:outPath+"/Y.parquet",
              ...((dp.scoreName||"").trim() ? {s_file:outPath+"/S.parquet"} : {}),
              hasNaN:nanAfterPrep, nanCols:nanAfterPrep?postNanCols:[],
              ...(hasEval ? {eval_x_file:outPath+"/X_eval.parquet", eval_t_file:outPath+"/T_eval.parquet", eval_y_file:outPath+"/Y_eval.parquet", ...((dp.scoreName||"").trim() ? {eval_s_file:outPath+"/S_eval.parquet"} : {}), validateOn:"external"} : {}),
              eval_mask_file: hasTmes ? outPath+"/eval_mask.npy" : "",
              // Gruppen-Folds: groups.parquet explizit in die Analyse-Config
              // eintragen (die Auto-Erkennung neben x_file findet sie zwar
              // auch, aber config_ui.yml soll selbsterklärend sein). Ohne
              // aktive Gruppen leeren - sonst bliebe ein stale Pfad aus einem
              // früheren Gruppen-Lauf in der Config kleben.
              groups_file: ((dp.groupCol||"").trim() && !dp.dedup) ? outPath+"/groups.parquet" : "",
              dpEvalMode: _evalMode,
              ...mlflowUpdate,
            }));
            return;
          }
          if (state.status === "error") {
            const detail = state.stderr_tail ? "\n\nDetails:\n" + state.stderr_tail : "";
            setDpError((state.message || "Datenvorbereitung fehlgeschlagen.") + detail);
            setDpRunning(false); setDpProgress(0);
            return;
          }
          setTimeout(poll, 10000);
        } catch(e) { setTimeout(poll, 10000); }
      };
      setTimeout(poll, 2000);
      return;
    } catch(e) {
      setDpError("Backend nicht erreichbar: " + (e.message || "Netzwerkfehler") + ". Prüfe die Verbindung in der Sidebar.");
      setDpRunning(false); setDpProgress(0);
    }
  };

  const allTargetU = new Set((dp.targets||[""]).map(t=>(t||"").toUpperCase()));
  const treatU = (dp.treatment||"").toUpperCase();
  const scoreU = (dp.scoreName||"").toUpperCase();
  const reservedCols = new Set([...allTargetU, treatU, ...(scoreU ? [scoreU] : [])]);
  // Geo-Schlüsselspalten sind bei aktiver Anreicherung primär Join-IDs:
  // Beim Aktivieren werden sie in der Feature-Auswahl automatisch ABGEWÄHLT
  // (kein stilles Hineinrutschen in X), bleiben aber bewusst wieder anhakbar
  // — wer den Schlüssel zusätzlich als Feature definieren will, darf das.
  const isGeoKeyCol = (c) => {
    const cu = String(c).toUpperCase();
    return (dp.kgs8Enrich && cu === (dp.kgs8Col||"KGS8").trim().toUpperCase())
        || (dp.plzEnrich && cu === (dp.plzCol||"PLZ").trim().toUpperCase());
  };
  // setzt die Auswahl der Schlüsselspalten beim (De-)Aktivieren einer Ebene
  const _geoSel = (prev, keys, val) => {
    const sel = {...(prev.featureSelection||{})};
    const cols = prev.detectedCols||[];
    keys.forEach(k => {
      const ku = String(k||"").trim().toUpperCase();
      const hit = cols.find(c => String(c).toUpperCase() === ku);
      if (hit !== undefined) sel[hit] = val;
    });
    return sel;
  };
  const selectedCount = simCols ? simCols.filter(c => !reservedCols.has(c) && !isListedExcluded(c) && (dp.featureSelection||{})[c] !== false).length : 0;
  const totalAvail = simCols ? simCols.filter(c => !reservedCols.has(c)).length : 0;
  const types = dp.colTypes || {};
  const numCount = simCols ? simCols.filter(c => !reservedCols.has(c) && !isListedExcluded(c) && (dp.featureSelection||{})[c] !== false && types[c]==="num").length : 0;
  const catCount = simCols ? simCols.filter(c => !reservedCols.has(c) && !isListedExcluded(c) && (dp.featureSelection||{})[c] !== false && types[c]==="cat").length : 0;

  return (
    <>
      {/* Experiment-Name prominent ganz oben */}
      <div style={{background:"linear-gradient(135deg,#8a6d1b,#D4A853)",borderRadius:10,padding:"20px 24px",marginBottom:20,color:"#fff"}}>
        <div style={{display:"flex",alignItems:"center",gap:12,marginBottom:12}}>
          <div style={{fontSize:11,textTransform:"uppercase",letterSpacing:1,opacity:.6}}>Experiment</div>
          {(!cfg.expName || cfg.expName==="rubin") && <span style={{fontSize:10,background:"rgba(255,255,255,.2)",color:"#fff",padding:"2px 10px",borderRadius:10,fontWeight:600,border:"1px solid rgba(255,255,255,.3)"}}>Bitte benennen</span>}
        </div>
        <input type="text" value={cfg.expName||""} onChange={e=>setCfg(prev=>({...prev,expName:e.target.value}))} placeholder="z. B. churn_q2_2026" style={{width:"100%",height:44,padding:"0 16px",border:(!cfg.expName||cfg.expName==="rubin")?"2px solid rgba(255,255,255,.5)":"2px solid rgba(255,255,255,.2)",borderRadius:8,fontSize:18,fontWeight:700,background:"rgba(255,255,255,.12)",color:"#fff",outline:"none",boxSizing:"border-box",letterSpacing:.3}} onFocus={e=>{e.target.style.borderColor="rgba(255,255,255,.5)"}} onBlur={e=>{e.target.style.borderColor=(!cfg.expName||cfg.expName==="rubin")?"rgba(255,255,255,.5)":"rgba(255,255,255,.2)"}}/>
        <div style={{fontSize:12,opacity:.5,marginTop:6}}>Name für das gesamte Projekt. DataPrep und Analyse landen als Runs unter diesem Experiment in MLflow.</div>
        <div style={{display:"flex",gap:16,marginTop:12,alignItems:"center"}}>
          <label style={{display:"inline-flex",alignItems:"center",gap:6,fontSize:12.5,cursor:"pointer"}}><input type="checkbox" checked={dp.dpMlflow} onChange={e=>setDp(prev=>({...prev,dpMlflow:e.target.checked}))} style={{accentColor:"#D4A853"}}/><span style={{opacity:.8}}>DataPrep in MLflow loggen</span></label>
          {dp.dpMlflow && <input type="text" value={dp.dpRunName||""} onChange={e=>setDp(prev=>({...prev,dpRunName:e.target.value}))} placeholder="Run-Name (leer = auto)" style={{height:30,padding:"0 10px",border:"1px solid rgba(255,255,255,.2)",borderRadius:6,fontSize:12,background:"rgba(255,255,255,.08)",color:"#fff",outline:"none",width:220,boxSizing:"border-box"}}/>}
        </div>
      </div>

      <div style={{display:"flex",alignItems:"center",gap:10,marginBottom:16}}>
        <span style={{fontSize:9.5,fontWeight:600,textTransform:"uppercase",letterSpacing:1,background:"#fffbeb",color:"#7a5a00",padding:"3px 10px",borderRadius:10,border:"1px solid #d4a853"}}>Optional</span>
        <span style={{fontSize:13.5,color:"#888"}}>Nur nötig, falls Rohdaten noch nicht zu X/T/Y aufbereitet sind.</span>
      </div>

      {/* ── Evaluationsmodus ── */}
      <Sec title="Evaluationsmodus" accent="#D4A853">
        <Lead>Bestimmt, wie die Modelle nach dem Training evaluiert werden. Diese Auswahl wird an die Analyse-Pipeline übertragen.</Lead>
        <div style={{display:"grid",gridTemplateColumns:"1fr 1fr 1fr",gap:10,marginTop:4}}>
          {[
            {k:"cross",label:"Cross-Validation",desc:"K-Fold auf den Trainingsdaten. Alle Daten werden effizient genutzt. Standard für explorative Analysen."},
            {k:"tmes",label:"Train Many, Evaluate Some",desc:"Training und Cross-Prediction auf allen Daten. Evaluation (Metriken, Plots) nur auf den ausgewählten Dateien."},
            {k:"external",label:"External Eval",desc:"Separater Datensatz für Evaluation. Preprocessor wird nur auf Trainingsdaten gefittet — kein Leakage."},
          ].map(o => {
            const active = (dp.evalMode||"cross") === o.k;
            return (
              <label key={o.k} onClick={()=>{
                setDp(prev=>({...prev, evalMode:o.k, ...(o.k!=="tmes" ? {evalFileIdxs:[], evalFileIdx:null} : {})}));
                // Wechsel weg von TMES macht eine evtl. früher erzeugte Eval-Maske
                // ungültig — sonst analysiert der nächste Lauf still weiter im
                // TMES-Regime ("gleiche Files, anderer Uplift").
                if(o.k!=="tmes") setCfg(prev=>({...prev, eval_mask_file:""}));
              }} style={{display:"flex",flexDirection:"column",padding:"14px 16px",borderRadius:10,border:active?"2px solid "+C.ruby:"1.5px solid "+C.border,background:active?C.rose:"#fff",cursor:"pointer",transition:"all 0.15s"}}>
                <div style={{display:"flex",alignItems:"center",gap:8,marginBottom:6}}>
                  <input type="radio" name="dp_evalMode" checked={active} readOnly style={{accentColor:C.ruby,pointerEvents:"none"}}/>
                  <span style={{fontSize:13,fontWeight:600,color:active?C.dark:C.text}}>{o.label}</span>
                </div>
                <div style={{fontSize:11,color:C.textMuted,lineHeight:1.4}}>{o.desc}</div>
              </label>
            );
          })}
        </div>
      </Sec>

      <Tabs tabs={["Dateipfade","Datei-Upload"]} active={dpTab} onSelect={setDpTab}/>

      <Sec title="Rohdaten laden" accent="#D4A853">
        <Lead>Eine oder mehrere Rohdateien laden (CSV, Parquet, SAS7BDAT).</Lead>
        <div style={{fontSize:12.5,fontWeight:600,color:"#24292f",marginBottom:8}}>Dateien</div>
        {dpTab==="Dateipfade" ? (<>
          {files.map((f,i) => (
            <div key={i} style={{display:"flex",gap:10,alignItems:"flex-start",marginBottom:8}}>
              <span style={{fontSize:11.5,fontWeight:700,color:C.ruby,minWidth:22,paddingTop:8,fontFamily:MONO}}>{i+1}.</span>
              <div style={{flex:1}}>
                <input type="text" value={f} onChange={e=>updateFile(i,e.target.value)} placeholder={"data/raw/datei_"+(i+1)+".csv"} style={{width:"100%",height:38,padding:"0 12px",border:"1.5px solid "+C.border,borderRadius:8,fontSize:13.5,background:"#fff",outline:"none",boxSizing:"border-box"}} onFocus={e=>{e.target.style.borderColor="#D4A853"}} onBlur={e=>{e.target.style.borderColor=C.border}}/>
              </div>
              {files.length > 1 && <button onClick={()=>removeFile(i)} style={{height:38,width:38,border:"1.5px solid "+C.border,borderRadius:8,background:"#fff",cursor:"pointer",fontSize:14,color:"#cf222e",fontWeight:600,display:"flex",alignItems:"center",justifyContent:"center",flexShrink:0,padding:0}}>x</button>}
            </div>
          ))}
          <Btn small secondary onClick={addFile}>+ Weitere Datei</Btn>
        </>) : (<>
          <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:10}}>
            {files.map((f,i) => (
              <div key={i}
                onClick={()=>{const inp=document.createElement("input");inp.type="file";inp.accept=".csv,.parquet,.sas7bdat";inp.onchange=async e=>{
                  const file=e.target.files?.[0];if(!file)return;
                  const fd=new FormData();fd.append("file",file);
                  try{const r=await fetch("./api/upload",{method:"POST",body:fd});const d=await r.json();
                    if(d.status==="done"&&d.path){updateFile(i,d.path)}
                    else alert("Upload fehlgeschlagen: "+(d.message||""))
                  }catch(err){alert("Upload fehlgeschlagen: "+(err.message||""))}
                };inp.click()}}
                style={{border:"1.5px solid "+(f.trim()?"#86efac":"#d4b5b8"),borderRadius:10,padding:"20px 16px",textAlign:"center",background:f.trim()?"#f0fdf4":"#faf8f8",cursor:"pointer",transition:"all 0.15s"}}
                onMouseEnter={e=>{e.currentTarget.style.borderColor="#D4A853";e.currentTarget.style.background="#fffbeb"}}
                onMouseLeave={e=>{e.currentTarget.style.borderColor=f.trim()?"#86efac":"#d4b5b8";e.currentTarget.style.background=f.trim()?"#f0fdf4":"#faf8f8"}}>
                <div style={{fontWeight:600,color:f.trim()?"#059669":"#6B0D15",fontSize:12.5}}>{f.trim() ? "✓ "+f.split("/").pop() : "Datei "+(i+1)+" hochladen"}</div>
                <div style={{fontSize:10.5,color:"#999",marginTop:3}}>{f.trim() ? "Klicken zum Ersetzen" : "Klicken zum Hochladen"}</div>
              </div>
            ))}
          </div>
          <div style={{display:"flex",gap:10,marginTop:10}}>
            <Btn small secondary onClick={()=>setFiles(prev=>[...prev,""])}>+ Weitere Datei</Btn>
          </div>
        </>)}

        {files.filter(f=>f.trim()).length > 1 && (<>
          <Divider/>
          <SubHead>Mehrdatei-Logik</SubHead>
          <div style={{display:"flex",gap:10}}>
            {[
              {k:"merge",l:"Merge",d:"Alle Dateien vertikal zusammenführen (pd.concat). Fehlende Spalten → NaN. Typisch: mehrere Exporte desselben Schemas."},
              {k:"treatment_only",l:"Treatment Only",d:"Pro Datei nur Treatment-Zeilen (übernehmen). Control (T=0) aus genau einer Datei. Typisch: separate Kampagnendateien je Arm."},
            ].map(o => {
              const active = (dp.multiOpt||"merge") === o.k;
              return (
                <button key={o.k} onClick={()=>setDp(prev=>({...prev,multiOpt:o.k}))} style={{flex:1,padding:"14px 18px",borderRadius:10,border:active?"1.5px solid #D4A853":"1.5px solid "+C.border,background:active?"#fffbeb":"#faf6f6",cursor:"pointer",textAlign:"left"}}>
                  <div style={{display:"flex",alignItems:"center",gap:8,marginBottom:8}}>
                    <div style={{width:14,height:14,borderRadius:7,border:active?"4px solid #D4A853":"2px solid #ccc",background:"#fff",flexShrink:0}}/>
                    <span style={{fontSize:13.5,fontWeight:600,color:active?"#7a5a00":"#333"}}>{o.l}</span>
                  </div>
                  <div style={{fontSize:11.5,color:"#888",lineHeight:1.5}}>{o.d}</div>
                </button>
              );
            })}
          </div>
          {(dp.multiOpt||"merge")==="treatment_only" && (
            <div style={{marginTop:12}}>
              <Sel label="Control-Datei" options={files.filter(f=>f.trim()).map((_,i)=>"Datei "+(i+1))} value={"Datei "+((dp.controlFileIndex||0)+1)} onChange={v=>setDp(prev=>({...prev,controlFileIndex:parseInt(v.replace("Datei ",""))-1}))} help="Aus dieser Datei wird die Control-Gruppe (T=0) entnommen."/>
            </div>
          )}
          <Divider/>
          {(dp.evalMode||"cross")==="tmes" && (<>
          <SubHead>Train Many, Evaluate Some</SubHead>
          <Lead>Wähle eine oder mehrere Dateien, auf denen die Evaluation (Uplift-Metriken, DRTester-Plots, Policy Values) durchgeführt wird. Alle Dateien werden für Training und Cross-Prediction genutzt — die Auswahl filtert nur die Evaluation.</Lead>
          {files.filter(f=>f.trim()).length > 1 ? (
            <div style={{display:"flex",flexDirection:"column",gap:6,marginTop:8}}>
              {files.map((f,i) => {
                if (!f.trim()) return null;
                const evalIdxs = dp.evalFileIdxs || (dp.evalFileIdx != null ? [dp.evalFileIdx] : []);
                const checked = evalIdxs.includes(i);
                return (
                  <label key={i} style={{display:"flex",alignItems:"center",gap:8,padding:"8px 12px",borderRadius:8,border:checked?"2px solid "+C.ruby:"1.5px solid "+C.border,background:checked?"rgba(155,17,30,0.03)":"#fff",cursor:"pointer",transition:"all 0.15s"}}>
                    <input type="checkbox" checked={checked} style={{accentColor:C.ruby}} onChange={e=>{
                      const cur = [...(dp.evalFileIdxs || (dp.evalFileIdx != null ? [dp.evalFileIdx] : []))];
                      if(e.target.checked){cur.push(i)}else{const j=cur.indexOf(i);if(j>=0)cur.splice(j,1)}
                      setDp(prev=>({...prev, evalFileIdxs:cur.length?cur:[], evalFileIdx:cur.length===1?cur[0]:null}))
                    }}/>
                    <span style={{fontSize:12.5,fontWeight:checked?600:400,color:checked?C.ruby:C.dark}}>Datei {i+1}</span>
                    <span style={{fontSize:11,color:"#999",flex:1,textOverflow:"ellipsis",overflow:"hidden",whiteSpace:"nowrap"}}>{f.split("/").pop()}</span>
                  </label>
                );
              })}
            </div>
          ) : (
            <div style={{fontSize:11.5,color:"#6b7280",marginTop:6}}>Mehrere Dateien nötig — bei nur einer Datei ist TMES nicht verfügbar.</div>
          )}
          {(dp.evalFileIdxs||[]).length > 0 && <Info type="warn"><strong>Aktiv:</strong> Evaluation auf {(dp.evalFileIdxs||[]).length === 1 ? `Datei ${(dp.evalFileIdxs||[])[0]+1}` : `${(dp.evalFileIdxs||[]).length} Dateien (${(dp.evalFileIdxs||[]).map(i=>i+1).join(", ")})`}. Training und Cross-Prediction auf allen {files.filter(f=>f.trim()).length} Dateien.</Info>}
          </>)}
        </>)}
      </Sec>

      {(dp.evalMode||"cross")==="external" && <Sec title="Externer Evaluationsdatensatz" accent="#6366f1">
        <Lead>Separater Datensatz für externe Validierung. Der Preprocessor wird <strong>nur auf den Trainingsdaten</strong> (oben) gefittet und dann auf die Eval-Daten angewendet – kein Data-Leakage.</Lead>
        {(()=>{
          if(!(dp.evalFiles||[]).length) setDp(prev=>({...prev,evalFiles:[""]}));
          return null;
        })()}
          <Divider/>
          {dpTab==="Dateipfade" ? (<>
            {(dp.evalFiles||[""]).map((f,i) => (
              <div key={i} style={{display:"flex",gap:8,alignItems:"flex-end",marginBottom:6}}>
                <div style={{flex:1}}>
                  <Inp label={`Eval-Datei ${i+1}`} value={f} onChange={v=>{const nf=[...(dp.evalFiles||[""])];nf[i]=v;setDp(prev=>({...prev,evalFiles:nf}))}} placeholder="runs/data/eval_data.csv"/>
                </div>
                {(dp.evalFiles||[]).length > 1 && <button onClick={()=>{const nf=(dp.evalFiles||[]).filter((_,j)=>j!==i);setDp(prev=>({...prev,evalFiles:nf}))}} style={{border:"none",background:"none",cursor:"pointer",color:"#999",fontSize:16,marginBottom:4}}>✕</button>}
              </div>
            ))}
            <Btn small secondary onClick={()=>setDp(prev=>({...prev,evalFiles:[...(dp.evalFiles||[]),""]}))}>+ Weitere Eval-Datei</Btn>
          </>) : (<>
            <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:10}}>
              {(dp.evalFiles||[""]).map((f,i) => (
                <div key={i}
                  onClick={()=>{const inp=document.createElement("input");inp.type="file";inp.accept=".csv,.parquet,.sas7bdat";inp.onchange=async e=>{
                    const file=e.target.files?.[0];if(!file)return;
                    const fd=new FormData();fd.append("file",file);
                    try{const r=await fetch("./api/upload",{method:"POST",body:fd});const d=await r.json();
                      if(d.status==="done"&&d.path){const nf=[...(dp.evalFiles||[""])];nf[i]=d.path;setDp(prev=>({...prev,evalFiles:nf}))}
                      else alert("Upload fehlgeschlagen: "+(d.message||""))
                    }catch(err){alert("Upload fehlgeschlagen: "+(err.message||""))}
                  };inp.click()}}
                  style={{border:"1.5px solid "+(f.trim()?"#86efac":"#d4b5b8"),borderRadius:10,padding:"20px 16px",textAlign:"center",background:f.trim()?"#f0fdf4":"#faf8f8",cursor:"pointer",transition:"all 0.15s"}}
                  onMouseEnter={e=>{e.currentTarget.style.borderColor="#D4A853";e.currentTarget.style.background="#fffbeb"}}
                  onMouseLeave={e=>{e.currentTarget.style.borderColor=f.trim()?"#86efac":"#d4b5b8";e.currentTarget.style.background=f.trim()?"#f0fdf4":"#faf8f8"}}>
                  <div style={{fontWeight:600,color:f.trim()?"#059669":"#6B0D15",fontSize:12.5}}>{f.trim() ? "✓ "+f.split("/").pop() : `Eval-Datei ${i+1} hochladen`}</div>
                  <div style={{fontSize:10.5,color:"#999",marginTop:3}}>{f.trim() ? "Klicken zum Ersetzen" : "Klicken zum Hochladen"}</div>
                </div>
              ))}
            </div>
            <div style={{marginTop:10}}><Btn small secondary onClick={()=>setDp(prev=>({...prev,evalFiles:[...(dp.evalFiles||[]),""]}))}>+ Weitere Eval-Datei</Btn></div>
          </>)}
      </Sec>}

      <Sec title="Pflicht-Spalten zuweisen">
        <Lead>Definiere, welche Spalte Treatment (T), Outcome (Y) und optional den historischen Score (S) enthält. Diese Spalten werden nicht als Features genutzt.</Lead>

        <div style={{display:"grid",gridTemplateColumns:"1fr 1fr 1fr",gap:"0 16px",alignItems:"start"}}>
        <div style={{marginBottom:16}}>
          <div style={{fontSize:12,fontWeight:600,color:C.text,marginBottom:5,letterSpacing:0.1}}>Target-Spalte (Y)</div>
          <div style={{display:"grid",gridTemplateColumns:"1fr",gap:6}}>
            {(dp.targets||[""]).map((t,i) => (
              <div key={i} style={{display:"flex",gap:6,alignItems:"center"}}>
                <input type="text" value={t} onChange={e=>{const nt=[...(dp.targets||[""])];nt[i]=e.target.value;setDp(prev=>({...prev,targets:nt}))}} placeholder="z.B. Y, OUTCOME, ..." style={{flex:1,minWidth:0,height:H,padding:"0 12px",border:"1.5px solid "+C.border,borderRadius:R,fontSize:13.5,background:"#fff",outline:"none",boxSizing:"border-box"}}/>
                {(dp.targets||[""]).length > 1 && <button onClick={()=>{const nt=(dp.targets||[""]).filter((_,j)=>j!==i);setDp(prev=>({...prev,targets:nt}))}} style={{border:"none",background:"none",cursor:"pointer",color:"#999",fontSize:14,padding:2}}>✕</button>}
              </div>
            ))}
          </div>
          <div style={{display:"flex",alignItems:"center",gap:12,marginTop:6}}>
            <button onClick={()=>setDp(prev=>({...prev,targets:[...(prev.targets||[""]),""]}))} style={{fontSize:11,color:"#9B111E",background:"none",border:"none",cursor:"pointer",fontWeight:600,padding:"2px 0"}}>+ Weitere Target-Spalte</button>
            {(dp.targets||[""]).filter(t=>t.trim()).length > 1 && <span style={{fontSize:10.5,color:"#7a5a00",background:"#fffbeb",padding:"3px 10px",borderRadius:6,border:"1px solid #e8d49c"}}>Y = {(dp.targets||[]).filter(t=>t.trim()).join(" + ")}</span>}
          </div>
        </div>

        <div>
          <Inp label="Treatment-Spalte (T)" value={dp.treatment||""} onChange={v=>setDp(prev=>({...prev,treatment:v}))} help="Name der Spalte mit dem Treatment-Indikator" placeholder="z.B. T, TREATMENT, ..."/>
        </div>

        <div>
          <Inp label="Score-Spalte (S, optional)" value={dp.scoreName!=null?dp.scoreName:""} onChange={v=>setDp(prev=>({...prev,scoreName:v}))} placeholder="z.B. S, BEA_SCORE, ..." help="Historischer Score für Benchmark-Vergleich. Achtung bei Rang-Scores (1 = beste Klasse): in der Analyse higher_is_better auf false stellen."/>
        </div>
        </div>

        {/* Validierung: Existieren die zugewiesenen Spalten in den erkannten Daten? */}
        {simCols && simCols.length > 0 && (() => {
          const colSet = new Set(simCols.map(c => c.toUpperCase()));
          const warns = [];
          (dp.targets||[""]).filter(t=>t.trim()).forEach(t => {
            if (!colSet.has(t.toUpperCase())) warns.push({col: t, role: "Target (Y)"});
          });
          const treat = (dp.treatment||"").trim();
          if (treat && !colSet.has(treat.toUpperCase())) warns.push({col: treat, role: "Treatment (T)"});
          const score = (dp.scoreName||"").trim();
          if (score && !colSet.has(score.toUpperCase())) warns.push({col: score, role: "Score (S)"});
          if (warns.length === 0) return null;
          return (<Info type="warn"><strong>{warns.length === 1 ? "Spalte" : warns.length + " Spalten"} nicht in den Daten gefunden:</strong>{" "}
            {warns.map((w, i) => <span key={i}>{i > 0 ? ", " : ""}<span style={{fontFamily:MONO,fontWeight:600}}>{w.col}</span> ({w.role})</span>)}
            . Prüfe die Schreibweise — die Spalten werden bei DataPrep automatisch in Großbuchstaben konvertiert.</Info>);
        })()}

        <Divider/>
        <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:14}}>
          <div>
            <Toggle label="Target binärisieren (Y > 0 → 1)" checked={dp.binaryTarget||false} onChange={v=>setDp(prev=>({...prev,binaryTarget:v}))} help="Wandelt alle Werte > 0 in 1 um."/>
            {(() => {
              const tv = dp.targetValues || [];
              const isBinary = tv.length > 0 && tv.every(v => v === 0 || v === 1);
              const hasData = tv.length > 0;
              return (<>
                {hasData && isBinary && !dp.binaryTarget && <Info type="success">Target enthält nur 0/1 – bereits binär.</Info>}
                {hasData && isBinary && dp.binaryTarget && <Info>Bereits binär – Binärisierung hat keinen Effekt.</Info>}
                {hasData && !isBinary && !dp.binaryTarget && <Info type="warn">Nicht-binäre Werte: <span style={{fontFamily:MONO,fontWeight:600}}>{tv.slice(0,8).join(", ")}{tv.length>8?"...":""}</span></Info>}
                {hasData && !isBinary && dp.binaryTarget && <Info type="success">Aktiv – Werte werden zu 0/1 (Y {">"} 0 → 1).</Info>}
              </>);
            })()}
          </div>
          <Toggle label="Score als Feature nutzen" checked={dp.scoreAsFeature||false} onChange={v=>setDp(prev=>({...prev,scoreAsFeature:v}))} help="Historischen Score zusätzlich in die Feature-Matrix X aufnehmen"/>
        </div>

        <div style={{marginTop:14}}><Btn small onClick={detectColumns} disabled={detecting}>{detecting ? "Spalten werden erkannt ..." : "Spalten aus Datei erkennen"}</Btn></div>
        {detectError && <Info type="error">{detectError}</Info>}

        {(dp.treatValues||[]).length > 0 && (<>
          <Divider/>
          <SubHead>Treatment-Ausprägungen zuordnen</SubHead>
          <Lead>Jede Ausprägung in der Treatment-Spalte muss einem numerischen Wert zugeordnet werden: <strong>0 = Control</strong>, <strong>1, 2, ... = Treatment-Arme</strong>. Bei Binary Treatment nur 0 und 1. Bei Multi-Treatment beliebig viele Arme.</Lead>
          <div style={{border:"1px solid #ede6e7",borderRadius:8,overflow:"hidden",marginTop:8}}>
            <div style={{display:"grid",gridTemplateColumns:"1fr 140px 1fr",columnGap:18,fontSize:11.5,fontWeight:600,padding:"8px 14px",background:"#6B0D15",color:"#fff"}}>
              <span>Rohwert</span><span>Zuordnung</span><span>Bedeutung</span>
            </div>
            {(dp.treatValues||[]).map((val,i) => {
              const mapped = (dp.treatMap||{})[val];
              const numVal = mapped != null ? Number(mapped) : i;
              const isControl = numVal === 0;
              return (
                <div key={val} style={{display:"grid",gridTemplateColumns:"1fr 140px 1fr",columnGap:18,padding:"9px 14px",borderBottom:"1px solid #f5f0f0",background:isControl?"#fffbeb":i%2===0?"#fff":"#fdfafa",alignItems:"center"}}>
                  <span style={{fontSize:13,fontFamily:MONO,fontWeight:500,color:"#333"}}>{val}</span>
                  <div>
                    <select value={numVal} onChange={e=>{
                      const v = Number(e.target.value);
                      setDp(prev => ({...prev, treatMap: {...(prev.treatMap||{}), [val]: v}}));
                    }} style={{width:"100%",padding:"5px 8px",border:"1.5px solid "+C.border,borderRadius:6,fontSize:13,background:"#fff",cursor:"pointer",fontFamily:MONO,fontWeight:600,color:isControl?"#D4A853":"#9B111E"}}>
                      <option value={0}>0</option>
                      {[1,2,3,4,5,6,7,8,9].map(n => <option key={n} value={n}>{n}</option>)}
                    </select>
                  </div>
                  <span style={{fontSize:12.5,fontWeight:500,color:isControl?"#7a5a00":"#6B0D15"}}>
                    {isControl ? "Control (Referenzgruppe)" : "Treatment " + numVal}
                  </span>
                </div>
              );
            })}
          </div>
          {(() => {
            const vals = Object.values(dp.treatMap||{});
            const hasControl = vals.includes(0);
            const unique = new Set(vals);
            const hasDups = unique.size < vals.length;
            // Arme = Anzahl VERSCHIEDENER Werte > 0. Zusammengelegte Ausprägungen
            // (z. B. Rohwerte 1 und 2 beide → 1) zählen als EIN Arm — das frühere
            // vals.filter(v=>v>0).length zählte Duplikate mit und zeigte fälschlich
            // "Multi-Treatment" für binäre Zusammenlegungs-Mappings.
            const arms = new Set(vals.filter(v=>v>0)).size;
            const isBinaryCfg = (cfg.treatmentType||"binary")==="binary";
            return (<>
              {!hasControl && <Info type="error">Keine Ausprägung als Control (0) zugeordnet.</Info>}
              {hasDups && <Info type="warn">Mehrere Ausprägungen haben denselben Wert – sie werden zusammengelegt.</Info>}
              {arms > 1 && isBinaryCfg && <Info type="error">Das Mapping erzeugt {arms} Treatment-Arme, unter „Daten“ ist aber <strong>Binary Treatment</strong> gewählt. Entweder Arme zusammenlegen (mehreren Rohwerten denselben Wert 1 zuordnen) oder den Treatment-Typ auf Multi-Treatment umstellen – sonst bricht die Analyse mit einem Treatment-Arm-Fehler ab.</Info>}
              {arms === 1 && !isBinaryCfg && <Info type="warn">Das Mapping erzeugt nur 1 Treatment-Arm, unter „Daten“ ist aber <strong>Multi-Treatment</strong> gewählt. Binary Treatment ist hier die passende Wahl (mehr Modelle verfügbar).</Info>}
              <div style={{marginTop:8,display:"flex",gap:10}}>
                <div style={{padding:"5px 14px",borderRadius:8,border:"1.5px solid #D4A853",fontSize:12,fontWeight:600,color:"#7a5a00"}}>Control: {hasControl?1:0}</div>
                <div style={{padding:"5px 14px",borderRadius:8,border:"1.5px solid #9B111E",fontSize:12,fontWeight:600,color:"#6B0D15"}}>Treatment-Arme: {arms}</div>
                <div style={{padding:"5px 14px",borderRadius:8,border:"1.5px solid #888",fontSize:12,fontWeight:600,color:"#555"}}>{arms > 1 ? "Multi-Treatment" : arms === 1 ? "Binary Treatment" : "–"}</div>
              </div>
            </>);
          })()}
        </>)}
      </Sec>

      <Sec title="Feature Dictionary laden (optional)" accent="#6366f1">
        <Lead>Lade optional ein bestehendes Feature Dictionary (Excel mit NAME, ROLE, LEVEL). Nur <code style={{background:"#f8f0f0",padding:"1px 5px",borderRadius:3}}>ROLE=INPUT</code> wird als Feature übernommen, <code style={{background:"#f8f0f0",padding:"1px 5px",borderRadius:3}}>LEVEL=NOMINAL</code> als kategorisch. Du kannst diesen Schritt überspringen und direkt unten manuell arbeiten.</Lead>
        {dpTab==="Dateipfade" ? (
          <Inp label="Feature Dictionary Pfad" placeholder="runs/exports/feature_dictionary.xlsx" value={dp.featurePath} onChange={v=>{setDictInputs(null); setDp(prev=>({...prev,featurePath:v}));}}/>
        ) : (
          <div style={{border:"1.5px solid "+(dp.featurePath?"#86efac":"#d4b5b8"),borderRadius:10,padding:"20px 16px",textAlign:"center",background:dp.featurePath?"#f0fdf4":"#faf8f8",cursor:"pointer",transition:"all 0.15s"}}
            onClick={()=>{const inp=document.createElement("input");inp.type="file";inp.accept=".xlsx,.xls,.csv";inp.onchange=async e=>{
              const file=e.target.files?.[0];if(!file)return;
              const fd=new FormData();fd.append("file",file);
              try{const r=await fetch("./api/upload",{method:"POST",body:fd});const d=await r.json();
                if(d.status==="done"&&d.path){setDp(prev=>({...prev,featurePath:d.path}))}
                else alert("Upload fehlgeschlagen: "+(d.message||""))
              }catch(err){alert("Upload fehlgeschlagen: "+(err.message||""))}
            };inp.click()}}
            onMouseEnter={e=>{e.currentTarget.style.borderColor="#D4A853";e.currentTarget.style.background="#fffbeb"}}
            onMouseLeave={e=>{e.currentTarget.style.borderColor=dp.featurePath?"#86efac":"#d4b5b8";e.currentTarget.style.background=dp.featurePath?"#f0fdf4":"#faf8f8"}}>
            <div style={{fontWeight:600,color:dp.featurePath?"#059669":"#6B0D15",fontSize:12.5}}>{dp.featurePath ? "✓ "+dp.featurePath.split("/").pop() : "Dictionary hochladen (.xlsx / .csv)"}</div>
            <div style={{fontSize:10.5,color:"#999",marginTop:3}}>{dp.featurePath ? "Klicken zum Ersetzen" : "Klicken zum Hochladen"}</div>
          </div>
        )}
        <div style={{marginTop:10,display:"flex",gap:10,alignItems:"center",flexWrap:"wrap"}}>
            <Btn small onClick={async()=>{
              setApplying(true); setApplyError(null);
              try {
                const res = await fetch("./api/apply-dictionary", {
                  method:"POST", headers:{"Content-Type":"application/json"},
                  body: JSON.stringify({path:dp.featurePath, data_path:(files||[""])[0]||"", delimiter:dp.delimiter||","})
                });
                const d = await res.json();
                if(d.status==="done") {
                  const allCols = d.all_data_columns && d.all_data_columns.length > 0 ? d.all_data_columns : (simCols || d.matched_features || []);
                  const newSel = {};
                  const matchedSet = new Set(d.matched_features || []);
                  allCols.forEach(c => { newSel[c] = matchedSet.has(c); });
                  const newTypes = {...(d.data_dtypes||{}), ...(dp.colTypes||{}), ...(d.col_types||{})};
                  const rsvd = new Set([...(dp.targets||[""]),(dp.treatment||""),(dp.scoreName||"")].filter(Boolean).map(s=>s.toUpperCase()));
                  allCols.forEach(k => { if(rsvd.has(k.toUpperCase())) newSel[k] = false; });
                  setDp(prev => ({...prev, featureSelection:newSel, colTypes:newTypes, dictResult:d}));
                  setSimCols(allCols);
                } else {
                  setApplyError(d.message || "Dictionary konnte nicht angewendet werden.");
                }
              } catch(e) {
                setApplyError("Backend nicht erreichbar: "+(e.message||"Netzwerkfehler"));
              }
              setApplying(false);
            }} disabled={!dp.featurePath || applying}>{applying ? "Wird angewendet ..." : "Dictionary anwenden"}</Btn>
            {dp.dictResult && (
              <span style={{fontSize:12,color:"#059669",fontWeight:500}}>
                ✓ {dp.dictResult.total_input} INPUT, {(dp.dictResult.matched_features||[]).length} in Daten
                {(dp.dictResult.missing_in_data||[]).length > 0 && <span style={{color:"#cf222e"}}> ({dp.dictResult.missing_in_data.length} fehlen)</span>}
              </span>
            )}
        </div>
        <div style={{fontSize:10.5,color:C.textMuted,marginTop:3,maxWidth:820,lineHeight:1.5}}>Liest ROLE=INPUT aus dem Dictionary und belegt die Feature-Auswahl unten vor — Spalten außerhalb des Dictionaries werden abgewählt.{!dp.featurePath && " Zuerst oben ein Dictionary angeben."}</div>
        <Divider/>
        <div>
          <label style={{fontSize:12,fontWeight:600,color:C.dark,display:"block",marginBottom:3}}>Use-Case-Ausschlüsse (optional)</label>
          <textarea rows={3} style={{width:"100%",fontSize:12.5,fontFamily:"monospace",border:`1px solid ${C.border}`,borderRadius:6,padding:"6px 8px",boxSizing:"border-box"}}
            placeholder={"GINT_KFZ_SCHLUESSEL_NR_HERST, AKQ_WERBEWIDERSPRUCH\n(Komma- oder zeilengetrennt — schließt Features des Dictionaries für DIESEN Use Case aus)"}
            value={dp.excludeFeaturesText||""} onChange={e=>setDp(prev=>({...prev,excludeFeaturesText:e.target.value}))}/>
          <div style={{display:"flex",alignItems:"center",gap:8,marginTop:4}}>
            <Btn small secondary disabled={!dp.featurePath} onClick={checkExcludes}>Ausschlüsse prüfen</Btn>
            {excludeEntries.length>0 && !dictInputs && <span style={{fontSize:11.5,color:C.textMuted}}>{excludeEntries.length} Eintrag/Einträge — noch ungeprüft</span>}
            {dictInputs&&dictInputs.error && <span style={{fontSize:11.5,color:"#b00020"}}>{dictInputs.error}</span>}
            {unknownExcludes&&unknownExcludes.length===0 && excludeEntries.length>0 && <span style={{fontSize:11.5,color:"#1a7f37"}}>✓ alle {excludeEntries.length} im Dictionary ({dictInputs.n} INPUTs)</span>}
            {unknownExcludes&&unknownExcludes.length>0 && <span style={{fontSize:11.5,color:"#856404"}}>⚠ nicht im Dictionary: {unknownExcludes.join(", ")}</span>}
          </div>
          <div style={{fontSize:10.5,color:C.textMuted,marginTop:3,maxWidth:820,lineHeight:1.5}}>Prüft nur die Schreibweise gegen die INPUT-Liste des Dictionaries — ändert keine Auswahl. Die Liste wirkt erst beim DataPrep-Lauf und sperrt unten die betroffenen Checkboxen.</div>
        </div>
        {applyError && <Info type="error">{applyError}</Info>}
      </Sec>

      <Sec title="Features manuell bearbeiten">
        {!simCols && <Info type="warn">Erst oben unter „Pflicht-Spalten" auf „Spalten erkennen" klicken, dann kannst du hier Features auswählen und Datentypen anpassen.</Info>}
        {simCols && (<>
          <div style={{display:"flex",justifyContent:"space-between",alignItems:"center",marginBottom:8}}>
            <span style={{fontSize:13.5,fontWeight:700,color:C.dark}}>{selectedCount} / {totalAvail} Features ({numCount} num, {catCount} cat)</span>
            <div style={{display:"flex",gap:6,alignItems:"center"}}>
              <input value={featureFilter} onChange={e=>setFeatureFilter(e.target.value)}
                placeholder="Suchen …" spellCheck={false}
                style={{fontSize:12,padding:"4px 10px",border:"1px solid #d8cfd0",borderRadius:6,width:170,fontFamily:"inherit"}}/>
              {featureFilter && <span style={{fontSize:11,color:C.textMuted,whiteSpace:"nowrap"}}>{simCols.filter(c=>c.toUpperCase().includes(featureFilter.toUpperCase())).length} Treffer</span>}
              {featureFilter && <Btn small secondary onClick={()=>setFeatureFilter("")}>✕</Btn>}
              <Btn small secondary onClick={()=>selectAll(true)}>Alle</Btn>
              <Btn small secondary onClick={()=>selectAll(false)}>Keine</Btn>
            </div>
          </div>
          <div style={{maxHeight:420,overflowY:"auto",border:"1px solid #ede6e7",borderRadius:8}}>
            <div style={{display:"grid",gridTemplateColumns:"44px 1fr 60px 70px 70px 60px",fontSize:10.5,fontWeight:600,padding:"8px 14px",background:"#6B0D15",color:"#fff",position:"sticky",top:0,letterSpacing:0.3}}>
              <span></span><span>Spalte</span><span>Typ</span><span>Unique</span><span>NaN %</span><span>Rolle</span>
            </div>
            {simCols.filter(col => !featureFilter || col.toUpperCase().includes(featureFilter.toUpperCase())).map((col,i) => {
              const isReserved = reservedCols.has(col);
              const isGeoKey = !isReserved && isGeoKeyCol(col);
              const isListed = !isReserved && isListedExcluded(col);
              const isSelected = !isReserved && !isListed && (dp.featureSelection||{})[col] !== false;
              const roleLabel = col===treatU?"Treatment":allTargetU.has(col)?"Outcome":col===scoreU?"Score":isGeoKey?"Join-ID":null;
              const colType = (types[col]) || "num";
              const isNum = colType === "num";
              const st = (dp.colStats||{})[col] || {};
              return (
                <div key={col} style={{display:"grid",gridTemplateColumns:"44px 1fr 60px 70px 70px 60px",padding:"6px 14px",borderBottom:"1px solid #f5f0f0",background:isReserved?"#fffbeb":isGeoKey?"#fffdf4":isSelected?"#fff":"#fafafa",alignItems:"center",opacity:isReserved?0.5:1}}>
                  <div>
                    {!isReserved && (
                      <div onClick={()=>toggleFeature(col)} title={isListed?"Use-Case-Ausschluss (Liste oben) — dort entfernen zum Reaktivieren":undefined} style={{width:18,height:18,borderRadius:4,border:isSelected?"2px solid #9B111E":"2px solid #ccc",background:isListed?"#eee":(isSelected?"#9B111E":"#fff"),cursor:isListed?"not-allowed":"pointer",opacity:isListed?0.55:1,display:"flex",alignItems:"center",justifyContent:"center"}}>
                        {isSelected && <span style={{color:"#fff",fontSize:11,fontWeight:700}}>✓</span>}
                      </div>
                    )}
                    {isReserved && <span style={{fontSize:10,color:"#D4A853",fontWeight:700}}>–</span>}
                  </div>
                  <span style={{fontSize:12.5,fontWeight:isReserved?600:400,fontFamily:MONO,color:isReserved?"#7a5a00":"#333"}}>{col}</span>
                  <div>
                    {!isReserved && isSelected && (
                      <button onClick={()=>toggleType(col)} style={{padding:"2px 8px",borderRadius:10,fontSize:10,fontWeight:600,border:"1.5px solid "+(isNum?"#9B111E":"#6366f1"),background:isNum?"#FDF2F3":"#f0f0ff",color:isNum?"#9B111E":"#6366f1",cursor:"pointer"}} title={"Klick: umschalten auf "+(isNum?"kategorisch":"numerisch")}>
                        {isNum?"NUM":"CAT"}
                      </button>
                    )}
                  </div>
                  <span style={{fontSize:11,fontFamily:MONO,color:"#666"}}>{st.n_unique!=null?st.n_unique:"–"}</span>
                  <span style={{fontSize:11,fontFamily:MONO,color:st.null_pct>0?"#cf222e":"#888"}}>{st.null_pct!=null?(st.null_pct>0?st.null_pct+"%":"0%"):"–"}</span>
                  <span title={isGeoKey?"Schlüsselspalte der aktiven Regionaldaten-Anreicherung: beim Aktivieren automatisch abgewählt — bewusst anhakbar, wenn sie zusätzlich als Feature dienen soll":undefined} style={{fontSize:10.5,color:(isReserved||isGeoKey)?"#D4A853":"#bbb"}}>{roleLabel||"Feature"}</span>
                </div>
              );
            })}
          </div>
          <Divider/>
          <div style={{display:"flex",gap:10,alignItems:"center",flexWrap:"wrap"}}>
            <Btn small onClick={exportDict} disabled={exporting}>{exporting ? "Exportiere ..." : "Auswahl als Feature Dictionary exportieren"}</Btn>
            {excludeEntries.length>0 && <div style={{fontSize:11.5,color:"#856404",background:"#fffbeb",border:"1px solid #e8d49c",borderRadius:6,padding:"4px 10px",marginTop:6}}>Hinweis: Die {excludeEntries.length} Use-Case-Ausschlüsse aus der Liste oben werden beim Export <strong>nicht</strong> ins Dictionary übernommen (dort blieben sie INPUT) — sie sind bewusst Use-Case-spezifisch und wandern in die Config (exclude_features), nicht in die globale Wahrheit.</div>}
            {exportResult && !exportResult.error && (
              <span style={{fontSize:12,color:"#059669",fontWeight:500}}>
                ✓ {exportResult.path} ({exportResult.n_input} INPUT, {exportResult.n_exclude} EXCLUDE)
                {" "}<a href={"./api/download/"+exportResult.path} style={{color:"#9B111E",textDecoration:"underline",fontWeight:600}}>Herunterladen</a>
              </span>
            )}
            {exportResult && exportResult.error && <span style={{fontSize:12,color:"#cf222e"}}>{exportResult.error}</span>}
          </div>
        </>)}
      </Sec>
      <Sec title="Datums- & Zeitspalten (optional)" accent="#6366f1">
        {(() => {
          const active = dp.dtFeatures||false;
          return (
            <div onClick={()=>setDp(prev=>({...prev,dtFeatures:!prev.dtFeatures}))} style={{display:"flex",gap:14,alignItems:"flex-start",padding:"15px 18px",borderRadius:12,border:active?"2px solid "+C.ruby:"1.5px solid "+C.border,borderLeft:active?"5px solid "+C.ruby:"5px solid #d9d9d9",background:active?"#FDF7F7":"#fff",cursor:"pointer",transition:"all 0.15s",userSelect:"none"}}>
              <Switch on={active}/>
              <div>
                <div style={{fontSize:13.5,fontWeight:700,color:active?C.dark:C.text,marginBottom:4}}>Datetime-Features extrahieren</div>
                <div style={{fontSize:11,color:C.textMuted,lineHeight:1.45,maxWidth:860}}>Erkennt Datums-/Zeitspalten und extrahiert numerische Features. Die eine Entscheidung: Was ist beim Scoring bekannt? <b>Volle Zyklik</b> (API-Ausspielung oder keine) = Monat, Wochentag, Wochenende, Uhrzeit als Modell-Features. <b>Träge Kalenderposition</b> (Batch) = nur Monat/Quartal. Jahr/Quartal/Kohorte entstehen immer zusätzlich als Benchmark-Segmente für die Analyse — nie als Modell-Feature. Standard: <b>aus</b>. Rohe Zeitspalten werden immer verworfen — unbehandelt können sie die Strecke stören.</div>
              </div>
            </div>
          );
        })()}
        {!dp.dtFeatures && (() => {
          const _fsel = dp.featureSelection||{};
          const rest = (dp.dtDetected||[]).filter(c => _fsel[c] !== false);
          if (rest.length === 0) return null;
          return <Info type="warn"><strong>Zeitspalten in der Feature-Auswahl:</strong> <code>{rest.join(", ")}</code> — rohe Zeitstempel sind für die Modelle unbrauchbar und müssen bearbeitet werden: entweder hier die Extraktion aktivieren (zerlegt sie in nutzbare Ableitungen und verwirft die Rohspalte), oder die Spalten oben in der Feature-Auswahl abwählen.</Info>;
        })()}
        {dp.dtFeatures && (() => {
          const _fsel = dp.featureSelection||{};
          const detected = (dp.dtDetected||[]).filter(c => _fsel[c] !== false);
          const extras = dp.dtExtra||[];
          const rows = [...detected.map(c=>({c:String(c).toUpperCase(), manual:false})), ...extras.map(c=>({c:String(c).toUpperCase(), manual:true}))];
          const sel = dp.dtCols||{};
          const isOn = c => sel[c] !== false;
          const toggle = c => setDp(prev => ({...prev, dtCols: {...(prev.dtCols||{}), [c]: (prev.dtCols||{})[c] === false}}));
          const removeExtra = c => setDp(prev => ({...prev, dtExtra: (prev.dtExtra||[]).filter(x=>String(x).toUpperCase()!==c)}));
          const addExtra = () => {
            const v = (dtAddText||"").trim().toUpperCase();
            if (!v) return;
            setDp(prev => {
              const det = new Set((prev.dtDetected||[]).map(x=>String(x).toUpperCase()));
              const ex = (prev.dtExtra||[]).map(x=>String(x).toUpperCase());
              if (det.has(v) || ex.includes(v)) return prev;
              // Frisch hinzugefuegt = angehakt - auch wenn ein alter Abhak-
              // Zustand gleichen Namens aus einer frueheren Datei-Session
              // in dtCols steht (die Absicht beim Hinzufuegen ist eindeutig).
              return {...prev, dtExtra: [...(prev.dtExtra||[]), v], dtCols: {...(prev.dtCols||{}), [v]: true}};
            });
            setDtAddText("");
          };
          const mode = dp.dtScoringMode==="batch" ? "batch" : "api";
          return (<div style={{marginTop:12,marginLeft:6,paddingLeft:16,borderLeft:"3px solid #E8D5D7"}}>
            <div style={{marginTop:14}}>
              <SubHead>Welche Zeitspalten zählen dazu?</SubHead>
              {!dp.detectedCols && rows.length===0 && <Info type="info">Nach <strong>„Spalten erkennen“</strong> (oben unter Pflicht-Spalten) erscheinen erkannte Zeitspalten hier als Liste zum Anhaken. String-Datumsspalten (z. B. aus CSV) sind so nicht erkennbar — unten über <strong>+</strong> von Hand ergänzen.</Info>}
              {dp.detectedCols && rows.length===0 && <Info type="info">Keine datetime-Spalten in den Dateien erkannt. String-Datumsspalten (z. B. aus CSV) sind so nicht erkennbar — unten über <strong>+</strong> von Hand ergänzen, das Backend parst sie beim Lauf.</Info>}
              {rows.length>0 && <div style={{border:"1px solid #ede6e7",borderRadius:8,overflow:"hidden"}}>
                <div style={{display:"grid",gridTemplateColumns:"44px 1fr 90px 40px",fontSize:10.5,fontWeight:600,padding:"8px 14px",background:"#6B0D15",color:"#fff",letterSpacing:0.3}}>
                  <span></span><span>Spalte</span><span>Herkunft</span><span></span>
                </div>
                {rows.map(({c, manual}) => {
                  const on = isOn(c);
                  return (
                    <div key={c} style={{display:"grid",gridTemplateColumns:"44px 1fr 90px 40px",padding:"6px 14px",borderBottom:"1px solid #f5f0f0",background:on?"#fff":"#fafafa",alignItems:"center"}}>
                      <div>
                        <div onClick={()=>toggle(c)} style={{width:18,height:18,borderRadius:4,border:on?"2px solid #9B111E":"2px solid #ccc",background:on?"#9B111E":"#fff",cursor:"pointer",display:"flex",alignItems:"center",justifyContent:"center"}}>
                          {on && <span style={{color:"#fff",fontSize:11,fontWeight:700}}>✓</span>}
                        </div>
                      </div>
                      <span style={{fontSize:12.5,fontFamily:MONO,color:on?"#333":"#999"}}>{c}</span>
                      <span style={{fontSize:10.5,color:manual?"#A8802A":"#bbb"}}>{manual?"manuell":"erkannt"}</span>
                      <span>{manual && <button onClick={()=>removeExtra(c)} title="Entfernen" style={{border:"none",background:"transparent",color:"#999",cursor:"pointer",fontSize:13,lineHeight:1}}>✕</button>}</span>
                    </div>
                  );
                })}
              </div>}
              <div style={{display:"flex",gap:8,alignItems:"center",marginTop:8}}>
                <input value={dtAddText} onChange={e=>setDtAddText(e.target.value)} onKeyDown={e=>{if(e.key==="Enter")addExtra();}} placeholder="Weitere Zeitspalte, z. B. String-Datum aus CSV" style={{flex:1,padding:"6px 10px",border:"1px solid "+C.border,borderRadius:6,fontSize:12,fontFamily:MONO}}/>
                <Btn small secondary onClick={addExtra}>+ Hinzufügen</Btn>
              </div>
              <div style={{fontSize:10.5,color:C.textMuted,marginTop:6,maxWidth:820,lineHeight:1.5}}>Angehakte Spalten gehen in die Extraktion, nicht angehakte werden verworfen — rohe Zeitstempel sind für die Modelle unbrauchbar. In der Feature-Auswahl oben abgewählte Zeitspalten erscheinen hier nicht mehr. Die Erkennung sieht nur echte datetime-Spalten; String-Datumsspalten aus CSV über <strong>+</strong> ergänzen, das Backend parst sie beim Lauf.</div>
            </div>
            <div style={{marginTop:16}}>
              <SubHead hint="Gilt für alle Zeitspalten.">Was ist beim Scoring bekannt?</SubHead>
              <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:10}}>
                {[
                  {k:"api", label:"Volle Zyklik — API-Ausspielung oder keine", desc:"Score entsteht im Moment des Besuchs (API) — oder das Modell wird gar nicht ausgespielt (reine Analyse): In beiden Fällen ist alles über das Ereignis bekannt. Modell-Features: _MONTH, _DAY_OF_WEEK, _IS_WEEKEND, _HOUR_OF_DAY (bei echten Uhrzeiten) — die CATE-Learner können Zeit-Heterogenität selbst entdecken. Im Scoring muss der Input die Zeitspalte liefern."},
                  {k:"batch", label:"Träge Kalenderposition — Batch-Ausspielung", desc:"Score wird z. B. wöchentlich vorberechnet und am Ereignis nur abgerufen. Modell-Features: nur _MONTH und _QUARTER — Uhrzeit und Wochentag des künftigen Besuchs sind beim Batch-Lauf unbekannt und werden bewusst nicht abgeleitet. Im Scoring kommen Monat und Quartal aus dem Laufdatum des Jobs."},
                ].map(o => {
                  const act = mode === o.k;
                  return (
                    <label key={o.k} onClick={()=>setDp(prev=>({...prev, dtScoringMode:o.k}))} style={{display:"flex",flexDirection:"column",padding:"14px 16px",borderRadius:10,border:act?"2px solid "+C.ruby:"1.5px solid "+C.border,background:act?C.rose:"#fff",cursor:"pointer",transition:"all 0.15s"}}>
                      <div style={{display:"flex",alignItems:"center",gap:8,marginBottom:6}}>
                        <input type="radio" name="dp_dtRole" checked={act} readOnly style={{accentColor:C.ruby,pointerEvents:"none"}}/>
                        <span style={{fontSize:13,fontWeight:600,color:act?C.dark:C.text}}>{o.label}</span>
                      </div>
                      <div style={{fontSize:11,color:C.textMuted,lineHeight:1.45}}>{o.desc}</div>
                    </label>
                  );
                })}
              </div>
              <div style={{fontSize:10.5,color:C.textMuted,marginTop:8,maxWidth:820,lineHeight:1.5}}>Zusätzlich entstehen immer <code>_YEAR</code>/<code>_QUARTER</code>/<code>_YEAR_MONTH</code> als Benchmark-Segmente in analysis_columns.parquet (Effekt je Kohorte/Zeitscheibe; ohne Doppelanlage zu den Modell-Features) — nie als Modell-Feature: absolute Zeit ist beim Scoring out-of-range und in gepoolten Wellen ein Treatment-Proxy.</div>
              {mode==="batch" && <Info type="info"><strong>Batch-Ausspielung:</strong> Das Produktions-Set ist auf die träge Kalenderposition beschränkt (_MONTH, _QUARTER). Uhrzeit und Wochentag des künftigen Besuchs sind beim wöchentlichen Batch-Lauf unbekannt und werden bewusst nicht abgeleitet — wer sie nutzen will, braucht die API-Ausspielung (Score im Moment des Besuchs).</Info>}
            </div>
            <Info type="info"><strong>Verhalten:</strong> Zeitzonen-bewusste Spalten werden vor der Extraktion nach Europe/Berlin konvertiert (Web-Tracking liefert oft UTC — ohne Konvertierung wären Uhrzeit und Wochenende verschoben). Die erzeugten Produktions-Features werden automatisch als Features aufgenommen (auch bei Feature-Dictionary/manueller Auswahl) und sind über die Use-Case-Ausschlüsse abwählbar.</Info>
          </div>);
        })()}
      </Sec>

      <Sec title="Regionaldaten anspielen — KGS8 / PLZ (optional)" accent="#6366f1">
        {(() => {
          const open = dp.geoEnrich || dp.kgs8Enrich || dp.plzEnrich || false;
          return (
            <div onClick={()=>setDp(prev=>{
              const on = !(prev.geoEnrich || prev.kgs8Enrich || prev.plzEnrich);
              const keys = [prev.kgs8Col||"KGS8", prev.plzCol||"PLZ"];
              return on ? {...prev, geoEnrich:true, kgs8Enrich:true, plzEnrich:true, featureSelection:_geoSel(prev, keys, false)}
                        : {...prev, geoEnrich:false, kgs8Enrich:false, plzEnrich:false, featureSelection:_geoSel(prev, keys, true)};
            })} style={{display:"flex",gap:14,alignItems:"flex-start",padding:"15px 18px",borderRadius:12,border:open?"2px solid "+C.ruby:"1.5px solid "+C.border,borderLeft:open?"5px solid "+C.ruby:"5px solid #d9d9d9",background:open?"#FDF7F7":"#fff",cursor:"pointer",transition:"all 0.15s",userSelect:"none"}}>
              <Switch on={open}/>
              <div>
                <div style={{fontSize:13.5,fontWeight:700,color:open?C.dark:C.text,marginBottom:4}}>Regionaldaten anspielen</div>
                <div style={{fontSize:11,color:C.textMuted,lineHeight:1.45,maxWidth:860}}>Spielt Regional-Features aus den festen Nexiga-Referenzdatensätzen an jedes Sample an — auf KGS8- und/oder PLZ-Ebene; sind beide aktiv, gewinnt pro Sample die genauere Ebene (Stadt → PLZ, Land → KGS8). Standard: <b>aus</b>. Beim Aktivieren sind beide Ebenen mit den Nexiga-Standardpfaden vorbelegt — die Details klappen unten auf.</div>
              </div>
            </div>
          );
        })()}
        {(dp.geoEnrich || dp.kgs8Enrich || dp.plzEnrich) && (<div style={{marginTop:12,marginLeft:6,paddingLeft:16,borderLeft:"3px solid #E8D5D7"}}>
        <SubHead hint="Sind beide aktiv, gewinnt pro Sample die genauere.">Welche Ebenen?</SubHead>
        <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:10,alignItems:"stretch"}}>
        {(() => {
          const active = dp.kgs8Enrich||false;
          return (
            <div onClick={()=>setDp(prev=>({...prev,kgs8Enrich:!prev.kgs8Enrich,featureSelection:_geoSel(prev,[prev.kgs8Col||"KGS8"],prev.kgs8Enrich)}))} style={{display:"flex",gap:12,alignItems:"flex-start",padding:"14px 16px",borderRadius:10,border:active?"2px solid "+C.ruby:"1.5px solid "+C.border,background:active?C.rose:"#fff",cursor:"pointer",transition:"all 0.15s",userSelect:"none"}}>
              <input type="checkbox" checked={active} readOnly style={{accentColor:C.ruby,marginTop:2,pointerEvents:"none"}}/>
              <div>
                <div style={{fontSize:13,fontWeight:600,color:active?C.dark:C.text,marginBottom:4}}>KGS8-Features anspielen</div>
                <div style={{fontSize:11,color:C.textMuted,lineHeight:1.45}}>Spielt Features aus einem festen Referenzdatensatz über die 8-stellige KGS8-Nummer an jedes Sample an (Left-Join in der Datenaufbereitung). Standard: <b>aus</b> — angespielt wird nur, wenn der Haken explizit gesetzt ist. Zeilenzahl bleibt unverändert; Samples ohne Treffer erhalten NaN und laufen durch die normale NaN-Behandlung.</div>
              </div>
            </div>
          );
        })()}
        {(() => {
          const active = dp.plzEnrich||false;
          return (
            <div onClick={()=>setDp(prev=>({...prev,plzEnrich:!prev.plzEnrich,featureSelection:_geoSel(prev,[prev.plzCol||"PLZ"],prev.plzEnrich)}))} style={{display:"flex",gap:12,alignItems:"flex-start",padding:"14px 16px",borderRadius:10,border:active?"2px solid "+C.ruby:"1.5px solid "+C.border,background:active?C.rose:"#fff",cursor:"pointer",transition:"all 0.15s",userSelect:"none"}}>
              <input type="checkbox" checked={active} readOnly style={{accentColor:C.ruby,marginTop:2,pointerEvents:"none"}}/>
              <div>
                <div style={{fontSize:13,fontWeight:600,color:active?C.dark:C.text,marginBottom:4}}>PLZ-Features anspielen</div>
                <div style={{fontSize:11,color:C.textMuted,lineHeight:1.45}}>Zweiter fester Referenzdatensatz auf Postleitzahl-Ebene (5-stellig, Left-Join wie bei KGS8). In Städten ist die PLZ oft feiner als die Gemeinde (München: 1 KGS8, ~75 PLZ), auf dem Land umgekehrt (eine Eifel-PLZ überspannt bis zu 39 Gemeinden). Standard: <b>aus</b>.</div>
              </div>
            </div>
          );
        })()}
        </div>
        {/* Zeilenraster: je Spalte vier Zellen (3 Felder + Status), spaltenweise befüllt —
            jede Zeile ist so hoch wie ihr längerer Hilfetext, die Felder beider Ebenen
            beginnen dadurch immer auf gleicher Höhe. */}
        <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gridTemplateRows:"repeat(4,auto)",gridAutoFlow:"column",columnGap:10,rowGap:0,alignItems:"start",marginTop:12}}>
        {dp.kgs8Enrich ? <Inp label="Pfad zum KGS8-Datensatz" value={dp.kgs8File||""} onChange={v=>setDp(prev=>({...prev,kgs8File:v}))} placeholder="/domino/edv/pvc-hf1kundehuk/Geodaten/Nexiga/Output/Nexiga_KGS8_2025.parquet" help="Fester Referenzdatensatz: eine Zeile je KGS8 plus die anzuspielenden Feature-Spalten. Format per Dateiendung: .parquet (empfohlen), .csv, .xlsx/.xls, .sas7bdat."/> : <div/>}
        {dp.kgs8Enrich ? <Inp label="KGS8-Spalte in den Eingangsdaten" value={dp.kgs8Col||""} onChange={v=>setDp(prev=>({...prev,kgs8Col:v}))} placeholder="KGS8" help="Schlüsselspalte je Sample (case-insensitiv). Beim Aktivieren wird die Schlüsselspalte in der Feature-Auswahl oben automatisch abgewählt (Join-ID) — bewusst wieder anhakbar, wenn sie zusätzlich als Feature dienen soll."/> : <div/>}
        {dp.kgs8Enrich ? <Inp label="KGS8-Spalte im Referenzdatensatz" value={dp.kgs8RefCol||""} onChange={v=>setDp(prev=>({...prev,kgs8RefCol:v}))} placeholder="KGS8" help="Nur ausfüllen, falls die Schlüsselspalte im Referenzdatensatz anders heißt als in den Eingangsdaten (im Nexiga-KGS8-Datensatz heißt sie ebenfalls KGS8). Leer lassen = gleicher Name."/> : <div/>}
        <div>
          {dp.kgs8Enrich && !(dp.kgs8File||"").trim() && <Info type="warn"><strong>Pfad fehlt:</strong> Ohne Pfad zum Referenzdatensatz bricht die Datenaufbereitung mit klarer Fehlermeldung ab. Der Haken kann schon jetzt gesetzt bleiben — Pfad eintragen, sobald bekannt.</Info>}
          {dp.kgs8Enrich && !!(dp.kgs8File||"").trim() && <Info type="success"><strong>KGS8-Anreicherung aktiv.</strong> Schlüssel werden robust normalisiert (String, führende Nullen auf 8 Stellen — klassische Verlustquelle bei CSV/Excel).</Info>}
        </div>
        {dp.plzEnrich ? <Inp label="Pfad zum PLZ-Datensatz" value={dp.plzFile||""} onChange={v=>setDp(prev=>({...prev,plzFile:v}))} placeholder="/domino/edv/pvc-hf1kundehuk/Geodaten/Nexiga/Output/Nexiga_PLZ5_2025.parquet" help="Fester Referenzdatensatz: eine Zeile je PLZ plus die anzuspielenden Feature-Spalten — im Kombi-Betrieb mit KGS8 dieselben Spaltennamen wie dort. Format per Dateiendung: .parquet (empfohlen), .csv, .xlsx/.xls, .sas7bdat."/> : <div/>}
        {dp.plzEnrich ? <Inp label="PLZ-Spalte in den Eingangsdaten" value={dp.plzCol||""} onChange={v=>setDp(prev=>({...prev,plzCol:v}))} placeholder="PLZ1" help="Schlüsselspalte je Sample (case-insensitiv) — in den HUK-Analysedaten üblicherweise PLZ1. Beim Aktivieren wird die Schlüsselspalte in der Feature-Auswahl oben automatisch abgewählt (Join-ID) — bewusst wieder anhakbar."/> : <div/>}
        {dp.plzEnrich ? <Inp label="PLZ-Spalte im Referenzdatensatz" value={dp.plzRefCol||""} onChange={v=>setDp(prev=>({...prev,plzRefCol:v}))} placeholder="PLZ_5" help="Name der Schlüsselspalte im PLZ-Referenzdatensatz, falls abweichend von oben — im Nexiga-PLZ-Datensatz heißt sie PLZ_5. Leer lassen = gleicher Name wie in den Eingangsdaten."/> : <div/>}
        <div>
          {dp.plzEnrich && !(dp.plzFile||"").trim() && <Info type="warn"><strong>Pfad fehlt:</strong> Ohne Pfad zum PLZ-Referenzdatensatz bricht die Datenaufbereitung mit klarer Fehlermeldung ab. Der Haken kann schon jetzt gesetzt bleiben — Pfad eintragen, sobald bekannt.</Info>}
          {dp.plzEnrich && !!(dp.plzFile||"").trim() && <Info type="success"><strong>PLZ-Anreicherung aktiv.</strong> Schlüssel werden robust normalisiert (String, führende Nullen auf 5 Stellen — klassische Verlustquelle bei CSV/Excel).</Info>}
        </div>
        </div>
        {((dp.kgs8Enrich && !!(dp.kgs8File||"").trim()) || (dp.plzEnrich && !!(dp.plzFile||"").trim())) && <Info type="info"><strong>So wirkt die Anreicherung:</strong> Die angespielten Spalten entstehen erst beim DataPrep-Lauf und erscheinen deshalb <b>nicht</b> in der Feature-Liste oben — sie werden automatisch als Features aufgenommen (einzelne über die Use-Case-Ausschlüsse abwählbar). Bestehende Spalten werden nie überschrieben; Log und Report zeigen die Trefferquote. <b>Im Scoring</b> spielt rubin dieselben Spalten selbst an: Der Scoring-Input braucht nur die Schlüsselspalte(n), und die Referenzdateien müssen dort erreichbar sein (Pfad wie hier, in der Scoring-Config überschreibbar).</Info>}
        {dp.kgs8Enrich && dp.plzEnrich && <Info type="info"><strong>Beide Ebenen aktiv — genauere Ebene je Sample:</strong> Pro Sample gewinnt die lokal feinere Quelle: PLZ, wenn die Gemeinde des Samples mehr PLZ hat, als seine PLZ Gemeinden überspannt (Stadt-Fall); KGS8 im umgekehrten Fall (Land-Fall); bei 1:1 KGS8. Die Kardinalitäten kommen aus der mitgelieferten PLZ↔KGS8-Zuordnungstabelle (OSM-basiert, rubin/data/geo — Refresh per scripts/build_plz_kgs8_mapping.py; eigener Pfad per YAML geo_mapping_file). Beide Referenzen müssen dieselben Feature-Spalten tragen. Zusätzlich entsteht <code>GEO_SOURCE</code> (plz/kgs8/none) als kategoriales Feature — Stadt/Land-Proxy, über die Use-Case-Ausschlüsse abwählbar. Hat die gewählte Quelle keinen Treffer, greift die andere; Log und Report zeigen die Quellen-Verteilung.</Info>}
        </div>)}
      </Sec>

      <Sec title="Weitere Optionen">
        {(() => {
          const fileList = (dp.files||[""]).filter(f=>f);
          const hasCSV = fileList.some(f => /\.(csv|tsv|txt)$/i.test(f));
          const hasSAS = fileList.some(f => /\.sas7bdat$/i.test(f));
          const hasMulti = fileList.length > 1;
          return (<>

          <SubHead>Datenqualität</SubHead>
          {(() => {
            // NaN-Spalten auf ausgewählte Features filtern (ohne Target, Treatment, Score, deselektierte)
            const sel = dp.featureSelection||{};
            const reserved = new Set([...((dp.targets||[""]).map(t=>(t||"").toUpperCase())), (dp.treatment||"").toUpperCase(), ...((dp.scoreName||"").trim() ? [(dp.scoreName||"").toUpperCase()] : [])]);
            const nanFeatures = (dp.nanCols||[]).filter(c => !reserved.has(c.toUpperCase()) && sel[c] !== false);
            return (<>
          <div style={{maxWidth:420}}>
          <Sel label="NaN-Behandlung" options={["(keine)","zero","median","mean","mode","max"]} value={dp.fillNa||"(keine)"} onChange={v=>{setDp(prev=>({...prev,fillNa:v}));if(v!=="(keine)"){setCfg(prev=>({...prev,hasNaN:false,nanCols:[]}))}else if(nanFeatures.length>0){setCfg(prev=>({...prev,hasNaN:true,nanCols:nanFeatures}))}}} help="Fehlende Werte in Features auffüllen. Bei Auswahl einer Methode werden NaN vor der Analyse bereinigt. Hinweis: 'max' erzeugt Punktmassen am Rand, die Missing-Flags über viele Spalten duplizieren — 'median' ist meist die robustere Wahl (Flag ggf. in feature_selection.always_keep schützen)."/>
          </div>
          {nanFeatures.length > 0 && (dp.fillNa||"(keine)")==="(keine)" && (
            <Info type="warn"><strong>{nanFeatures.length} Feature-Spalten mit fehlenden Werten.</strong> Ohne NaN-Behandlung werden CausalForestDML, CausalForest und die Feature-Selektionsmethode CausalForest automatisch übersprungen. Alle anderen Modelle (LightGBM/CatBoost-basiert) sind davon nicht betroffen. Wähle oben eine Auffüll-Methode, um alle Modelle nutzen zu können.</Info>
          )}
          {nanFeatures.length > 0 && (dp.fillNa||"(keine)")!=="(keine)" && (
            <Info type="success"><strong>NaN werden bereinigt</strong> ({dp.fillNa}). Alle Modelle inkl. CausalForestDML und CausalForest sind verfügbar.</Info>
          )}
          {nanFeatures.length === 0 && dp.detectedCols && (
            <Info type="success">Keine fehlenden Werte in Features erkannt. Alle Modelle sind verfügbar.</Info>
          )}
            </>);
          })()}

          <Divider/>
          <SubHead>Mehrfach-Samples je Einheit</SubHead>
          {(() => {
            const gcTrim = (dp.groupCol||"").trim();
            const dcTrim = (dp.dedupCol||"").trim();
            const mode = dp.dedup ? "dedup" : ((dp.multiMode==="group" || gcTrim) ? "group" : "none");
            const setMode = (k) => setDp(prev => ({...prev, dedup: k==="dedup", multiMode: k, ...(k!=="group" ? {groupCol:""} : {})}));
            const opts = [
              {k:"none", label:"Nichts tun", desc:"Jede Zeile ist eine eigenständige Beobachtung. Standard, wenn keine Einheit (Partner, Kunde) mehrfach vorkommt."},
              {k:"dedup", label:"Deduplizieren", desc:"Eine Zeile je Einheit behalten — zufälliger Vertreter, seed-reproduzierbar, ohne Datei-Bias. Für echte Duplikate: nahezu identische Zeilen derselben Einheit."},
              {k:"group", label:"Gruppen-Folds", desc:"Alle Zeilen behalten; dieselbe Einheit bleibt in CV, Tuning und Cross-Fitting im selben Fold. Für echte Mehrfach-Beobachtungen, z. B. 2\u20133 Leads je Partner."},
            ];
            return (<>
              <div style={{display:"grid",gridTemplateColumns:"1fr 1fr 1fr",gap:10,marginTop:4}}>
                {opts.map(o => {
                  const active = mode === o.k;
                  return (
                    <label key={o.k} onClick={()=>setMode(o.k)} style={{display:"flex",flexDirection:"column",padding:"14px 16px",borderRadius:10,border:active?"2px solid "+C.ruby:"1.5px solid "+C.border,background:active?C.rose:"#fff",cursor:"pointer",transition:"all 0.15s"}}>
                      <div style={{display:"flex",alignItems:"center",gap:8,marginBottom:6}}>
                        <input type="radio" name="dp_multiMode" checked={active} readOnly style={{accentColor:C.ruby,pointerEvents:"none"}}/>
                        <span style={{fontSize:13,fontWeight:600,color:active?C.dark:C.text}}>{o.label}</span>
                      </div>
                      <div style={{fontSize:11,color:C.textMuted,lineHeight:1.45}}>{o.desc}</div>
                    </label>
                  );
                })}
              </div>
              {mode==="dedup" && <div style={{maxWidth:420,marginTop:12}}>
                <Inp label="ID-Spalte" value={dp.dedupCol||""} onChange={v=>setDp(prev=>({...prev,dedupCol:v}))} placeholder="PARTNER_ID" help="Einheit, auf die reduziert wird — eine Zeile je eindeutigem Wert."/>
              </div>}
              {mode==="group" && <div style={{maxWidth:420,marginTop:12}}>
                <Inp label="Gruppen-Spalte" value={dp.groupCol||""} onChange={v=>setDp(prev=>({...prev,groupCol:v}))} placeholder="PARTNER_ID" help="Einheit, deren Zeilen zusammenbleiben. Schreibt groups.parquet neben X/T/Y — die Analyse erkennt sie automatisch."/>
              </div>}
              {mode==="dedup" && !dcTrim && <Info type="warn"><strong>ID-Spalte fehlt:</strong> Ohne Spaltennamen wird nicht dedupliziert — der Lauf verhält sich wie „Nichts tun".</Info>}
              {mode==="dedup" && !!dcTrim && <Info type="warn"><strong>Deduplizierung aktiv:</strong> Reduktion auf 1 Sample je <code>{dcTrim}</code> verhindert Zwillings-Leakage, kostet aber alle weiteren Samples der Einheit. Bei Duplikaten über mehrere Dateien wird ein zufälliger Vertreter behalten (seed-reproduzierbar, kein Datei-Bias).</Info>}
              {mode==="group" && !gcTrim && <Info type="warn"><strong>Gruppen-Spalte fehlt:</strong> Ohne Spaltennamen werden keine Gruppen-Folds geschrieben — der Lauf verhält sich wie „Nichts tun".</Info>}
              {mode==="group" && !!gcTrim && <Info type="info"><strong>Gruppen-Folds aktiv:</strong> Alle Zeilen mit derselben <code>{gcTrim}</code> bleiben im selben CV-Fold (Cross-Prediction, BLT/FMT/CFT, EconML-Cross-Fitting). Alle Samples werden behalten — richtig, wenn die Mehrfach-Samples echte unterschiedliche Beobachtungen sind (z. B. verschiedene Lead-Arten je Partner).</Info>}
            </>);
          })()}

          {hasMulti && <>
            <Divider/>
            <SubHead>Datei-Balance</SubHead>
            {(() => {
              const active = dp.balanceTreat||false;
              return (
                <div onClick={()=>setDp(prev=>({...prev,balanceTreat:!prev.balanceTreat}))} style={{display:"flex",gap:12,alignItems:"flex-start",padding:"14px 16px",borderRadius:10,border:active?"2px solid "+C.ruby:"1.5px solid "+C.border,background:active?C.rose:"#fff",cursor:"pointer",transition:"all 0.15s",userSelect:"none"}}>
                  <input type="checkbox" checked={active} readOnly style={{accentColor:C.ruby,marginTop:2,pointerEvents:"none"}}/>
                  <div>
                    <div style={{fontSize:13,fontWeight:600,color:active?C.dark:C.text,marginBottom:4}}>Treatment-Balance über Dateien</div>
                    <div style={{fontSize:11,color:C.textMuted,lineHeight:1.45}}>Gleicht unterschiedliche Treatment-Raten zwischen den Eingangsdateien per Random-Downsampling an (Ziel-Rate nach maximaler effektiver Stichprobe). Wirkt nur <b>zwischen Dateien</b> — Raten-Drift über inhaltliche Segmente (z. B. Score-Klassen) bleibt bestehen; der Segment-Benchmark der Analyse weist ihn aus.</div>
                  </div>
                </div>
              );
            })()}
            {dp.balanceTreat&&<Info type="warn"><strong>Treatment-Balance aktiv:</strong> Bei mehr als 5 Prozentpunkten Abweichung zwischen Dateien werden Zeilen per Random-Downsampling entfernt. Die gemeinsame Ziel-Rate wird nach maximaler effektiver Stichprobe (N·p·(1−p)) gewählt — so bleibt die Balance erhalten, statt nur die Zeilenzahl zu maximieren.</Info>}
          </>}

          <Divider/>
          <SubHead>Ausgabe</SubHead>
          <Inp label="Ausgabepfad" value={dp.outputPath||"runs/data"} onChange={v=>setDp(prev=>({...prev,outputPath:v}))} help="Zielordner für X/T/Y.parquet + Preprocessing-Artefakte"/>

          {(hasCSV || hasSAS) && <><Divider/>
          <SubHead>Dateiformat</SubHead>
          <div style={{display:"flex",gap:14,flexWrap:"wrap"}}>
            {hasCSV && <div style={{width:260}}><Sel label="Trennzeichen (CSV)" options={[",",";","|","\t"]} value={dp.delimiter||","} onChange={v=>setDp(prev=>({...prev,delimiter:v}))}/></div>}
            {hasSAS && <div style={{width:260}}><Sel label="SAS-Encoding" options={["utf-8","latin-1","cp1252","iso-8859-1"]} value={dp.sasEncoding||"utf-8"} onChange={v=>setDp(prev=>({...prev,sasEncoding:v}))} help="Zeichensatz für SAS7BDAT-Dateien"/></div>}
          </div></>}

          <Expander title="Erweiterte DataPrep-Einstellungen">
            <Inp label="Chunksize" type="number" value={dp.chunksize||300000} onChange={v=>setDp(prev=>({...prev,chunksize:Number(v)}))} help="Zeilenzahl pro Chunk beim Einlesen großer Dateien"/>
          </Expander>

          </>);
        })()}
      </Sec>

      <Sec title="Config-Vorschau">
        {(() => {
          const y = buildDataPrepYaml(dp, cfg);
          return (<>
            <div style={{background:"#1e1e2e",borderRadius:10,padding:"16px 20px",fontFamily:MONO,fontSize:11.5,whiteSpace:"pre-wrap",maxHeight:340,overflowY:"auto",lineHeight:1.65,color:"#cdd6f4",boxShadow:"inset 0 2px 8px rgba(0,0,0,0.15)",border:"1px solid #313244"}}>{y}</div>
            <div style={{marginTop:14,display:"flex",gap:8}}>
              <Btn small onClick={()=>navigator.clipboard?.writeText(y)}>Kopieren</Btn>
              <Btn small secondary onClick={()=>{const b=new Blob([y],{type:"text/yaml"});const u=URL.createObjectURL(b);const a=document.createElement("a");a.href=u;a.download="config_dataprep.yml";a.click();}}>YAML herunterladen</Btn>
            </div>
          </>);
        })()}
      </Sec>

      <Sec title="Datenvorbereitung starten" accent="#D4A853">
        {!dpRunning && !dpDone && !dpError && <div style={{display:"flex",gap:10,alignItems:"center",flexWrap:"wrap"}}><Btn onClick={runDataPrep}>Datenvorbereitung starten</Btn><Btn small secondary onClick={()=>setPg("datafiles")}>Überspringen – direkt zu Daten</Btn></div>}
        {dpError && !dpRunning && (
          <>
            <Info type="error"><strong>Datenvorbereitung fehlgeschlagen:</strong> {dpError}</Info>
            <div style={{marginTop:12,display:"flex",gap:10}}>
              <Btn onClick={()=>{setDpError(null);runDataPrep()}}>Erneut versuchen</Btn>
              <Btn small secondary onClick={()=>setPg("datafiles")}>Überspringen</Btn>
            </div>
          </>
        )}
        {dpRunning && (
          <div>
            <div style={{display:"flex",alignItems:"center",gap:12,marginBottom:8}}>
              <span style={{fontSize:13,fontWeight:600,color:"#D4A853"}}>Daten werden aufbereitet ...</span>
              <span style={{fontSize:12,fontFamily:MONO,color:"#888"}}>{dpProgress}%</span>
            </div>
            <div style={{height:5,background:"#ede6e7",borderRadius:3,overflow:"hidden"}}><div style={{height:"100%",background:"linear-gradient(90deg,#D4A853,#e8c36a)",borderRadius:3,transition:"width 0.3s",width:dpProgress+"%"}}/></div>
          </div>
        )}
        {dpDone && (<>
          <Info type="success"><strong>Datenvorbereitung abgeschlossen.</strong> X.parquet, T.parquet und Y.parquet wurden erzeugt. Pfade wurden automatisch auf der Daten-Seite eingetragen.{(dp.evalFiles||[]).some(f=>f) && " Eval-Dateien wurden mit dem Train-Preprocessor transformiert. Validierungsmodus wurde auf 'external' gesetzt."}{dp.dpMlflow && " MLflow-Logging wurde aktiviert."}</Info>
          {dp.dpMlflow && cfg.dpRunName && <div style={{fontSize:11.5,color:"#7a5a00",background:"#fffbeb",border:"1px solid #d4a853",borderRadius:8,padding:"6px 12px",marginTop:6}}>
            <strong>MLflow:</strong> Run „{cfg.dpRunName}“ im Experiment „{cfg.expName||"rubin"}“ angelegt.
          </div>}
          <div style={{marginTop:12,display:"flex",gap:10}}>
            <Btn onClick={()=>setPg("datafiles")}>Weiter zu Daten</Btn>
            <Btn small secondary onClick={()=>{setDpDone(false);setDpProgress(0)}}>Erneut starten</Btn>
          </div>
        </>)}
        {!dpRunning && !dpDone && dpError && <div style={{marginTop:12}}><Btn small secondary onClick={()=>setPg("datafiles")}>Überspringen – direkt zu Daten</Btn></div>}
      </Sec>
    </>
  );
};

// ── Data Page ──

// ── YAML Import: parses config.yml back to cfg state ──