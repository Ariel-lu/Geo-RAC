#!/usr/bin/env python3
"""Self-contained end-to-end Geo-RAC demo on synthetic meteorological fields.

Demonstrates:
1. Warm-start and cold-start evaluation across T2M, MSL, and 10 m Wind (U10/V10)
2. L0-L7 cold-start ablation ladder (Table 4)
3. Station-blocked 95% bootstrap confidence intervals (Appendix F)
4. Case-level analog traceability for an individual cold-start query
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from georac.config import load_config
from georac.metrics import station_blocked_bootstrap
from georac.pipeline import GeoRACPipeline, run_ablation_ladder
from scripts.generate_synthetic_data import generate_synthetic_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description="Run end-to-end Geo-RAC synthetic demo.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    print("Generating synthetic benchmark (no proprietary data or Milvus required)...")
    ontology, history_df, warm_df, cold_df = generate_synthetic_benchmark(seed=args.seed)
    print(
        f"  Stations: {history_df['station_id'].nunique()} archive, "
        f"{cold_df['station_id'].nunique()} unseen cold-start | "
        f"Rows: {len(history_df):,} history, {len(warm_df):,} warm, {len(cold_df):,} cold\n"
    )

    print("=== 1. Warm-Start & Cold-Start Evaluation ===")
    for variable in ("t2m", "msl", "wind"):
        for protocol, test_df in (("warm_start", warm_df), ("cold_start", cold_df)):
            pipe = GeoRACPipeline(variable=variable, config=cfg)
            pipe.fit(
                history_df,
                ontology,
                protocol=protocol,
                calibrate_scalar_on_archive=(variable in {"t2m", "msl"}),
            )
            res = pipe.predict(test_df, protocol=protocol)
            if variable in {"t2m", "msl"}:
                b = res.metrics[f"{variable}_baseline_rmse"]
                g = res.metrics[f"{variable}_georac_rmse"]
                imp = res.metrics[f"{variable}_improve_pct"]
                print(
                    f"  {variable.upper():4s} | {protocol:10s} | "
                    f"Bilinear RMSE={b:7.3f} -> Geo-RAC RMSE={g:7.3f} ({imp:+6.2f}%)"
                )
            else:
                print(
                    f"  U10  | {protocol:10s} | "
                    f"Bilinear RMSE={res.metrics['u10_baseline_rmse']:7.3f} -> "
                    f"Geo-RAC RMSE={res.metrics['u10_georac_rmse']:7.3f} "
                    f"({res.metrics['u10_improve_pct']:+6.2f}%)"
                )
                print(
                    f"  V10  | {protocol:10s} | "
                    f"Bilinear RMSE={res.metrics['v10_baseline_rmse']:7.3f} -> "
                    f"Geo-RAC RMSE={res.metrics['v10_georac_rmse']:7.3f} "
                    f"({res.metrics['v10_improve_pct']:+6.2f}%)"
                )

    print("\n=== 2. Cold-Start Ablation Ladder (T2M, Table 4 Structure) ===")
    ablation_df = run_ablation_ladder(
        "t2m",
        history_df,
        cold_df,
        ontology,
        config=cfg,
        calibrate_scalar_on_archive=True,
    )
    print(ablation_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== 3. Station-Blocked 95% Bootstrap CI (Cold-Start T2M) ===")
    t2m_pipe = GeoRACPipeline(variable="t2m", config=cfg)
    t2m_pipe.fit(history_df, ontology, protocol="cold_start", calibrate_scalar_on_archive=True)
    t2m_res = t2m_pipe.predict(cold_df, protocol="cold_start")
    boot = station_blocked_bootstrap(
        t2m_res.predictions["station_id"].to_numpy(),
        t2m_res.predictions["obs_t2m"].to_numpy(),
        t2m_res.predictions["pred_t2m"].to_numpy(),
        t2m_res.predictions["corr_t2m"].to_numpy(),
        n_resamples=500,
        seed=args.seed,
    )
    print(
        f"  Baseline RMSE={boot.baseline_rmse:.3f} {tuple(round(v, 3) for v in boot.baseline_ci)} | "
        f"Geo-RAC RMSE={boot.corrected_rmse:.3f} {tuple(round(v, 3) for v in boot.corrected_ci)} | "
        f"Paired Delta={boot.delta_rmse:.3f} {tuple(round(v, 3) for v in boot.paired_delta_ci)}"
    )

    print("\n=== 4. Case-Level Analog Traceability (Sample Cold-Start Query #0) ===")
    q0 = t2m_res.predictions.iloc[0]
    ev0 = t2m_res.selected_analogs.loc[t2m_res.selected_analogs["query_idx"] == 0, [
        "tier",
        "nb_station_id",
        "nb_valid_time",
        "geo_dist_km",
        "l2_dist",
        "score",
        "nb_residual",
    ]].head(5)
    print(
        f"  Query station={q0['station_id']} time={q0['valid_time']} | "
        f"Raw={q0['pred_t2m']:.2f} K -> Corrected={q0['corr_t2m']:.2f} K "
        f"(Obs={q0['obs_t2m']:.2f} K, n_neighbors={int(q0['n_neighbors'])})"
    )
    print(ev0.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
