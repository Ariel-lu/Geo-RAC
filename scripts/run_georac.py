#!/usr/bin/env python3
"""Command-line interface for Geo-RAC (KDD 2027 Reference Implementation)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from georac.pipeline import stage_eval, stage_fit  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Geo-RAC two-stage fit/eval CLI")
    ap.add_argument("--config", type=Path, default=None, help="Optional YAML config file")
    ap.add_argument("--data-root", type=Path, required=True, help="Root directory containing source data & ontology")
    ap.add_argument("--ontology", type=Path, default=None, help="Path to station terrain ontology JSON")
    ap.add_argument("--model-dir", type=Path, default=Path("artifacts/frozen_models"), help="Frozen model directory")
    ap.add_argument("--output-json", type=Path, default=Path("artifacts/results.json"), help="Evaluation output JSON")
    ap.add_argument("--source", default=None, help="Upstream source name (e.g., hres, fengwu)")
    ap.add_argument("--splits", default=None, help="Comma-separated splits: warm,cold")
    ap.add_argument("--variables", default=None, help="Comma-separated variables: t2m,msl,wind")
    ap.add_argument("--stage", default="all", choices=["fit", "eval", "all"])
    ap.add_argument("--n-jobs", type=int, default=4)
    args = ap.parse_args()

    cfg: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config else {}
    source = args.source or cfg.get("source", "hres")
    splits = [s.strip() for s in (args.splits or ",".join(cfg.get("splits", ["warm", "cold"]))).split(",") if s.strip()]
    variables = [v.strip() for v in (args.variables or ",".join(cfg.get("variables", ["t2m", "msl", "wind"]))).split(",") if v.strip()]

    ret_cfg = cfg.get("retrieval", {})
    hard_cfg = ret_cfg.get("hard_filter", {})
    ltr_cfg = cfg.get("reranker", {})
    cor_cfg = cfg.get("correction", {})

    backend_name = str(ret_cfg.get("backend", "numpy")).lower()
    if backend_name != "numpy":
        raise NotImplementedError(
            f"CLI currently executes with the default 'numpy' backend (got '{backend_name}'). "
            "For Milvus HNSW retrieval, instantiate `georac.backends.MilvusBackend` and pass it to `retrieve_candidates(..., backend=...)`."
        )

    ontology_path = args.ontology or (args.data_root / "ontology" / "station_ontology.json")
    results: dict[str, Any] = json.loads(args.output_json.read_text(encoding="utf-8")) if args.output_json.is_file() else {}

    for split in splits:
        for var in variables:
            hist_pq = args.data_root / source / "history" / f"history_{var}_direct.parquet"
            msl_hist_pq = args.data_root / source / "history" / "history_msl_direct.parquet"
            test_name = f"test_{var}_direct.parquet" if split == "warm" else f"test_{var}_coldstart.parquet"
            test_pq = args.data_root / source / "test" / split / test_name
            msl_test_name = "test_msl_direct.parquet" if split == "warm" else "test_msl_coldstart.parquet"
            msl_test_pq = args.data_root / source / "test" / split / msl_test_name
            cell_model_dir = args.model_dir / f"{source}_{split}_{var}"

            if args.stage in ("fit", "all"):
                t0 = time.time()
                print(f"[FIT] {source.upper()} | {split.upper()} | {var.upper()}", flush=True)
                stage_fit(
                    hist_parquet=hist_pq,
                    ontology_path=ontology_path,
                    model_dir=cell_model_dir,
                    split=split,
                    var=var,
                    msl_hist_parquet=msl_hist_pq if msl_hist_pq.is_file() else None,
                    top_k=int(ret_cfg.get("top_k", 80)),
                    tier1_km=float(ret_cfg.get("tier1_km", 150.0)),
                    tier23_km=float(ret_cfg.get("tier23_km", 500.0)),
                    max_elev_diff_m=float(hard_cfg.get("max_elev_diff_m", 500.0)),
                    max_rix_diff=float(hard_cfg.get("max_rix_diff", 0.3)),
                    max_water_diff=float(hard_cfg.get("max_water_diff", 0.4)),
                    rel_margin=float(cor_cfg.get("rel_margin", 1.0)),
                    max_k=int(cor_cfg.get("max_k", 25)),
                    wind_idw_power=float(cor_cfg.get("wind_idw_power", 1.0)),
                    n_splits=int(ltr_cfg.get("n_splits", 5)),
                    n_estimators=int(ltr_cfg.get("n_estimators", 200)),
                    learning_rate=float(ltr_cfg.get("learning_rate", 0.05)),
                    max_depth=int(ltr_cfg.get("max_depth", 6)),
                    num_leaves=int(ltr_cfg.get("num_leaves", 31)),
                    max_train_queries=int(ltr_cfg.get("max_train_queries", 80000)),
                    n_jobs=args.n_jobs,
                )
                print(f"  -> frozen to {cell_model_dir} ({time.time() - t0:.1f}s)", flush=True)

            if args.stage in ("eval", "all"):
                t0 = time.time()
                print(f"[EVAL] {source.upper()} | {split.upper()} | {var.upper()}", flush=True)
                res = stage_eval(
                    hist_parquet=hist_pq,
                    test_parquet=test_pq,
                    ontology_path=ontology_path,
                    model_dir=cell_model_dir,
                    split=split,
                    var=var,
                    msl_hist_parquet=msl_hist_pq if msl_hist_pq.is_file() else None,
                    msl_test_parquet=msl_test_pq if msl_test_pq.is_file() else None,
                )
                res["eval_elapsed_s"] = round(time.time() - t0, 1)
                if var != "wind":
                    print(
                        f"  -> Base={res['baseline_rmse']:.4f} | Geo-RAC={res['georac_rmse']:.4f} "
                        f"({res['improve_pct']:+.2f}%) [{res['eval_elapsed_s']}s]",
                        flush=True,
                    )
                else:
                    print(
                        f"  -> U10: {res['baseline_u10_rmse']:.4f} -> {res['georac_u10_rmse']:.4f} ({res['u10_improve_pct']:+.2f}%) | "
                        f"V10: {res['baseline_v10_rmse']:.4f} -> {res['georac_v10_rmse']:.4f} ({res['v10_improve_pct']:+.2f}%) "
                        f"[{res['eval_elapsed_s']}s]",
                        flush=True,
                    )
                results.setdefault(source, {}).setdefault(split, {})[var] = res
                args.output_json.parent.mkdir(parents=True, exist_ok=True)
                args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    sys.exit(main())
