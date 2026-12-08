#!/usr/bin/env python3
"""Evaluate Geo-RAC on user-supplied aligned Parquet datasets and ontology JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from georac.config import load_config
from georac.metrics import station_blocked_bootstrap
from georac.ontology import StationOntology
from georac.pipeline import GeoRACPipeline, run_ablation_ladder


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Geo-RAC on aligned Parquet inputs.")
    parser.add_argument("--history", type=Path, required=True, help="Historical archive Parquet file")
    parser.add_argument("--test", type=Path, required=True, help="Evaluation query Parquet file")
    parser.add_argument("--ontology", type=Path, required=True, help="Station ontology JSON file")
    parser.add_argument("--variable", choices=["t2m", "msl", "wind"], required=True)
    parser.add_argument("--protocol", choices=["warm_start", "cold_start"], default="cold_start")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--calibrate-on-archive", action="store_true", help="Fit scalar H3-B (alpha, beta) on 2025 archive")
    parser.add_argument("--max-train-queries", type=int, default=None, help="Optional cap on archive training queries")
    parser.add_argument("--ablation", action="store_true", help="Run L0-L7 cold-start ablation ladder")
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eval"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    ontology = StationOntology.from_json(args.ontology)
    history_df = pd.read_parquet(args.history)
    test_df = pd.read_parquet(args.test)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.ablation:
        ladder = run_ablation_ladder(
            args.variable,
            history_df,
            test_df,
            ontology,
            config=cfg,
            calibrate_scalar_on_archive=args.calibrate_on_archive,
        )
        ladder_path = args.output_dir / f"ablation_{args.variable}.csv"
        ladder.to_csv(ladder_path, index=False)
        print(ladder.to_string(index=False))
        print(f"Saved ablation table to {ladder_path}")
        return 0

    pipe = GeoRACPipeline(variable=args.variable, config=cfg)
    report = pipe.fit(
        history_df,
        ontology,
        protocol=args.protocol,
        calibrate_scalar_on_archive=args.calibrate_on_archive,
        max_train_queries=args.max_train_queries,
    )
    res = pipe.predict(test_df, protocol=args.protocol)

    pred_path = args.output_dir / f"predictions_{args.protocol}_{args.variable}.parquet"
    ev_path = args.output_dir / f"evidence_{args.protocol}_{args.variable}.parquet"
    metrics_path = args.output_dir / f"metrics_{args.protocol}_{args.variable}.json"

    res.predictions.to_parquet(pred_path, index=False)
    res.selected_analogs.to_parquet(ev_path, index=False)

    summary = {
        "variable": args.variable,
        "protocol": args.protocol,
        "metrics": res.metrics,
        "ranker_oof_rmse": report.oof_rmse if report is not None else None,
        "n_predictions": int(len(res.predictions)),
    }

    if args.variable in {"t2m", "msl"} and f"obs_{args.variable}" in res.predictions.columns:
        boot = station_blocked_bootstrap(
            res.predictions["station_id"].to_numpy(),
            res.predictions[f"obs_{args.variable}"].to_numpy(),
            res.predictions[f"pred_{args.variable}"].to_numpy(),
            res.predictions[f"corr_{args.variable}"].to_numpy(),
            n_resamples=args.bootstrap_resamples,
        )
        summary["bootstrap_95ci"] = {
            "baseline_ci": list(boot.baseline_ci),
            "corrected_ci": list(boot.corrected_ci),
            "paired_delta_ci": list(boot.paired_delta_ci),
            "n_stations": boot.n_stations,
        }

    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved predictions to {pred_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
