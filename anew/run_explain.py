from __future__ import annotations

"""Runner für Explainability in rubin.
Der Runner arbeitet auf Basis eines Bundles und erzeugt Explainability-Artefakte
für ein ausgewähltes Modell (SHAP-Importances)."""

import argparse
import logging
from pathlib import Path
import json

import numpy as np

from rubin.pipelines.production_pipeline import ProductionPipeline
from rubin.utils.io_utils import read_table
from rubin.settings import load_config
from rubin.model_management import read_registry
from rubin.training import _predict_effect
from rubin.explainability import (
    compute_shap_for_uplift,
    build_shap_plots,
    shap_available,
)
from rubin.explainability.reporting import ensure_dir, save_importance_barplot, save_shap_summary_csv, save_json


def _choose_model_name(bundle_dir: Path, explicit: str | None) -> str:
    if explicit:
        return explicit
    manifest = read_registry(bundle_dir)
    champion = manifest.get("champion")
    if not champion:
        raise RuntimeError(
            "Im Bundle ist kein Champion definiert. Bitte '--model-name' angeben oder ein Champion-Modell promoten."
        )
    return str(champion)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True, help="Pfad zum Bundle-Verzeichnis")
    ap.add_argument("--x", required=True,
                    help="CSV- oder Parquet-Datei mit Roh-Features (Geo-/Zeit-Features der Datenvorbereitung "
                         "entstehen aus den Rohspalten, falls sie nicht schon enthalten sind)")
    ap.add_argument("--out-dir", default="explain", help="Ausgabeordner für Explainability-Artefakte")
    ap.add_argument("--model-name", default=None, help="Optional: explizites Modell (sonst Champion)")
    ap.add_argument("--sample-size", type=int, default=None, help="Maximale Anzahl Zeilen für Explainability")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kgs8-file", default=None, help="Override: KGS8-Referenzdatensatz der Geo-Anreicherung (Default: Pfad aus dem Bundle)")
    ap.add_argument("--plz-file", default=None, help="Override: PLZ-Referenzdatensatz der Geo-Anreicherung (Default: Pfad aus dem Bundle)")
    ap.add_argument("--run-date", default=None, help="Laufdatum für Batch-Zeitfeatures, ISO (z. B. 2027-01-15; Default: heute) — "
                                                     "für die Erklärung eines bestimmten Scoring-Laufs dessen Datum angeben")
    args = ap.parse_args()

    bundle_dir = Path(args.bundle)
    out_dir = ensure_dir(args.out_dir)

    cfg = None
    snapshot = bundle_dir / "config_snapshot.yml"
    if snapshot.exists():
        try:
            cfg = load_config(str(snapshot))
        except Exception:
            cfg = None

    if args.sample_size is None and cfg is not None:
        args.sample_size = int(cfg.shap_values.n_shap_values)
    top_n_features = int(cfg.shap_values.top_n_features) if cfg is not None else 20
    num_bins = int(cfg.shap_values.num_bins) if cfg is not None else 10

    X_raw = read_table(args.x)
    from rubin.utils.data_utils import decode_bytes_categories, fill_missing_categories

    pipe = ProductionPipeline(str(bundle_dir))
    model_name = _choose_model_name(bundle_dir, args.model_name)
    if model_name not in pipe.models:
        raise ValueError(
            f"Modell '{model_name}' ist im Bundle nicht vorhanden. Verfügbar: {sorted(pipe.models.keys())}"
        )
    model = pipe.models[model_name]

    # Geo-/Zeit-Features der Datenvorbereitung aus Rohspalten erzeugen, falls
    # --x Rohdaten enthält (bei bereits aufbereitetem X.parquet ein No-op) —
    # sonst würden sie vom Preprocessor als NaN ergänzt und die Erklärung
    # bezöge sich auf imputierte Werte.
    X_raw, _ = pipe.apply_enrichment(
        X_raw, overrides={"kgs8_file": args.kgs8_file, "plz_file": args.plz_file}, run_date=args.run_date,
    )
    # Reihenfolge wie im Scoring: erst anreichern, dann Kategorien normalisieren.
    decode_bytes_categories(X_raw)   # bytes → str wie im Training
    fill_missing_categories(X_raw)   # NaN-Kategorien wie im Training als "fehlend"
    X = pipe.preprocessor.transform(X_raw)

    rng = np.random.default_rng(args.seed)
    if args.sample_size is not None and len(X) > args.sample_size:
        idx = rng.choice(len(X), size=args.sample_size, replace=False)
        X = X.iloc[idx]

    raw_uplift = np.asarray(_predict_effect(model, X))
    # Bei Multi-Treatment: 2D (n, K-1) → verwende max-Effekt als skalaren Score.
    if raw_uplift.ndim == 2 and raw_uplift.shape[1] > 1:
        uplift = np.max(raw_uplift, axis=1)
    else:
        uplift = raw_uplift.reshape(-1)

    index = {
        "model": model_name,
        "out_dir": str(out_dir),
    }

    if not shap_available():
        raise RuntimeError(
            "SHAP ist nicht installiert. "
            "Bitte 'shap' installieren (pip install shap)."
        )

    # Zunächst den EconML-kompatiblen SHAP-Plot-Satz versuchen. Falls das
    # Modell keine passende SHAP-Schnittstelle bereitstellt, auf den generischen
    # SHAP-Workflow zurückfallen.
    try:
        shap_result = build_shap_plots(
            model=model,
            X=X,
            data=X,
            cate=uplift,
            top_n=top_n_features,
            num_bins=num_bins,
            bin_strategy=(str(cfg.shap_values.bin_strategy) if cfg is not None and hasattr(cfg.shap_values, 'bin_strategy') else 'quantile'),
            value_labels=(dict(cfg.shap_values.value_labels) if cfg is not None and getattr(cfg.shap_values, 'value_labels', None) else None),
        )
        shap_result.summary.savefig(out_dir / f"SHAP_summary_{model_name}.png", dpi=160, bbox_inches="tight")
        shap_result.cate_profiles.savefig(out_dir / f"SHAP_cate_profiles_{model_name}.png", dpi=160, bbox_inches="tight")
        shap_result.shap_dependence.savefig(out_dir / f"SHAP_dependence_{model_name}.png", dpi=160, bbox_inches="tight")
        shap_result.shap_scatter.savefig(out_dir / f"SHAP_scatter_{model_name}.png", dpi=160, bbox_inches="tight")
        shap_result.importance.head(top_n_features).to_csv(out_dir / f"shap_importance_{model_name}.csv")
        save_importance_barplot(
            shap_result.importance,
            str(out_dir / f"shap_importance_{model_name}.png"),
            top_n=top_n_features,
            title=f"SHAP-Importance (Uplift) – {model_name}",
        )
        index.update({
            "summary": f"SHAP_summary_{model_name}.png",
            "cate_profiles": f"SHAP_cate_profiles_{model_name}.png",
            "dependence": f"SHAP_dependence_{model_name}.png",
            "scatter": f"SHAP_scatter_{model_name}.png",
            "importance": f"shap_importance_{model_name}.csv",
        })
    except Exception:
        res = compute_shap_for_uplift(model=model, X=X, seed=args.seed)
        imp = res.mean_abs_importance()
        imp.head(top_n_features).to_csv(out_dir / f"shap_importance_{model_name}.csv")
        save_importance_barplot(
            imp,
            str(out_dir / f"shap_importance_{model_name}.png"),
            top_n=top_n_features,
            title=f"SHAP-Importance (Uplift) – {model_name}",
        )
        save_shap_summary_csv(res.shap_values, res.feature_names, str(out_dir / f"shap_values_{model_name}.csv"))
        save_json(
            {"model": model_name, "method": "shap", "expected_value": res.expected_value},
            str(out_dir / f"explain_metadata_{model_name}.json"),
        )
        index.update({
            "importance": f"shap_importance_{model_name}.csv",
            "shap_values": f"shap_values_{model_name}.csv",
        })

    (out_dir / "INDEX.json").write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    logging.getLogger("rubin.explain").info("Explainability-Artefakte geschrieben nach: %s", out_dir)


if __name__ == "__main__":
    main()
