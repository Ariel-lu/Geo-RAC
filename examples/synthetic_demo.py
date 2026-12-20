#!/usr/bin/env python3
"""Zero-data 1-click synthetic end-to-end demo for Geo-RAC.

Generates a small synthetic dataset matching the exact Geo-RAC schema (15-dim terrain ontology,
9x9 forecast patches, 2025 historical archive, and 2026 warm-start & disjoint cold-start test
queries) and executes the full two-stage Fit/Freeze -> Blind Eval pipeline for T2M and Wind.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from georac.pipeline import stage_eval, stage_fit  # noqa: E402


def generate_synthetic_dataset(root: Path, seed: int = 42) -> tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    n_arch_st = 12
    n_cold_st = 6
    arch_sids = [f"ARCH_{i:03d}" for i in range(n_arch_st)]
    cold_sids = [f"COLD_{i:03d}" for i in range(n_cold_st)]

    # 1. Build 15-dim station terrain ontology JSON (Paper Eq. 1) with spatially coherent terrain
    stations: dict[str, dict] = {}
    for idx, sid in enumerate(arch_sids + cold_sids):
        if idx < n_arch_st:
            lat = 28.0 + (idx % 6) * 1.1 + float(rng.uniform(-0.15, 0.15))
            lon = 104.0 + (idx // 6) * 1.4 + float(rng.uniform(-0.15, 0.15))
        else:
            # Place each cold-start station near a spatially coherent archive cluster
            ref_idx = (idx - n_arch_st) * 2
            lat = 28.0 + (ref_idx % 6) * 1.1 + float(rng.uniform(-0.35, 0.35))
            lon = 104.0 + (ref_idx // 6) * 1.4 + float(rng.uniform(-0.35, 0.35))
        elev = float(300.0 + 220.0 * (lat - 28.0) + rng.normal(0.0, 40.0))
        stations[sid] = {
            "station_id": sid,
            "lat": lat,
            "lon": lon,
            "elev_m": elev,
            "rix_500m": float(rng.uniform(0.0, 0.2)),
            "rix_5km": float(rng.uniform(0.0, 0.25)),
            "rix_10km": float(rng.uniform(0.0, 0.3)),
            "tpi_5km": float(rng.uniform(-30.0, 30.0)),
            "z0": float(rng.uniform(0.05, 0.5)),
            "slope_std": float(rng.uniform(0.5, 6.0)),
            "water_frac": float(rng.uniform(0.0, 0.15)),
            "sigma_h": float(rng.uniform(5.0, 80.0)),
            "elev_std": float(rng.uniform(5.0, 80.0)),
            "aspect_deg": float(rng.uniform(0.0, 360.0)),
            "terrain_type": "mountain" if elev >= 1000 else "plain",
            "surface_type": "vegetation",
            "urban_level": "rural",
            "is_highland": elev >= 1500.0,
        }

    ont_path = root / "ontology" / "station_ontology.json"
    ont_path.parent.mkdir(parents=True, exist_ok=True)
    ont_path.write_text(json.dumps({"stations": stations}, indent=2), encoding="utf-8")

    def _make_split(sids: list[str], times: pd.DatetimeIndex, out_dir: Path, prefix: str, suffix: str) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        rows_t2m, rows_msl, rows_wind = [], [], []
        for sid in sids:
            st = stations[sid]
            # Terrain-dependent systematic bias that Geo-RAC can recover via cross-station analogs
            elev_bias_t2m = -0.002 * st["elev_m"] + 1.5
            elev_bias_msl = -0.12 * st["elev_m"] + 50.0
            drag_factor = 0.72 if st["terrain_type"] == "mountain" else 0.85

            for t in times:
                synoptic = float(np.sin(2.0 * np.pi * t.dayofyear / 365.0))
                p_t2m = 290.0 + 6.0 * synoptic + float(rng.normal(0.0, 1.5))
                o_t2m = p_t2m + elev_bias_t2m + 0.8 * synoptic + float(rng.normal(0.0, 0.4))
                patch_t2m = (p_t2m + rng.normal(0.0, 0.6, 81)).astype(np.float32).tolist()

                p_msl = 101000.0 - 400.0 * synoptic + float(rng.normal(0.0, 120.0))
                o_msl = p_msl + elev_bias_msl + float(rng.normal(0.0, 25.0))
                patch_msl = (p_msl + rng.normal(0.0, 40.0, 81)).astype(np.float32).tolist()

                pu = 4.0 * synoptic + float(rng.normal(0.0, 2.0))
                pv = 3.0 * np.cos(2.0 * np.pi * t.hour / 24.0) + float(rng.normal(0.0, 2.0))
                ou = 0.65 * pu + float(rng.normal(0.0, 0.35))
                ov = 0.65 * pv + float(rng.normal(0.0, 0.35))
                patch_u = (pu + rng.normal(0.0, 0.5, 81)).astype(np.float32).tolist()
                patch_v = (pv + rng.normal(0.0, 0.5, 81)).astype(np.float32).tolist()

                base = {
                    "station_id": sid,
                    "station_lat": st["lat"],
                    "station_lon": st["lon"],
                    "valid_time": t,
                    "month": int(t.month),
                }
                rows_t2m.append({**base, "pred_t2m": p_t2m, "obs_t2m": o_t2m, "patch_t2m_9x9": patch_t2m})
                rows_msl.append({**base, "pred_msl": p_msl, "obs_msl": o_msl, "patch_msl_9x9": patch_msl})
                rows_wind.append({
                    **base,
                    "pred_u10": pu, "pred_v10": pv, "obs_u10": ou, "obs_v10": ov,
                    "patch_u10_9x9": patch_u, "patch_v10_9x9": patch_v, "patch_t2m_9x9": patch_t2m,
                })

        pd.DataFrame(rows_t2m).to_parquet(out_dir / f"{prefix}_t2m_{suffix}.parquet", index=False)
        pd.DataFrame(rows_msl).to_parquet(out_dir / f"{prefix}_msl_{suffix}.parquet", index=False)
        pd.DataFrame(rows_wind).to_parquet(out_dir / f"{prefix}_wind_{suffix}.parquet", index=False)

    t_hist = pd.date_range("2025-05-01", periods=60, freq="24h", tz="UTC")
    t_test = pd.date_range("2026-07-01", periods=15, freq="24h", tz="UTC")
    _make_split(arch_sids, t_hist, root / "demo" / "history", "history", "direct")
    _make_split(arch_sids, t_test, root / "demo" / "test" / "warm", "test", "direct")
    _make_split(cold_sids, t_test, root / "demo" / "test" / "cold", "test", "coldstart")
    return root, ont_path


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="georac_demo_") as tmp_str:
        tmp = Path(tmp_str)
        data_root, ont_path = generate_synthetic_dataset(tmp / "data")
        model_root = tmp / "models"

        print("=== Geo-RAC Synthetic End-to-End Demo ===")
        for split in ("warm", "cold"):
            for var in ("t2m", "msl", "wind"):
                hist_pq = data_root / "demo" / "history" / f"history_{var}_direct.parquet"
                msl_h = data_root / "demo" / "history" / "history_msl_direct.parquet"
                test_name = f"test_{var}_direct.parquet" if split == "warm" else f"test_{var}_coldstart.parquet"
                test_pq = data_root / "demo" / "test" / split / test_name
                msl_t_name = "test_msl_direct.parquet" if split == "warm" else "test_msl_coldstart.parquet"
                msl_t = data_root / "demo" / "test" / split / msl_t_name
                mdir = model_root / f"demo_{split}_{var}"

                stage_fit(
                    hist_parquet=hist_pq, ontology_path=ont_path, model_dir=mdir,
                    split=split, var=var, msl_hist_parquet=msl_h,
                    top_k=30, n_estimators=40, n_jobs=2,
                )
                res = stage_eval(
                    hist_parquet=hist_pq, test_parquet=test_pq, ontology_path=ont_path,
                    model_dir=mdir, split=split, var=var,
                    msl_hist_parquet=msl_h, msl_test_parquet=msl_t,
                )
                if var != "wind":
                    print(
                        f"  [{split.upper():4s} | {var.upper():4s}] "
                        f"Baseline={res['baseline_rmse']:.4f} -> Geo-RAC={res['georac_rmse']:.4f} "
                        f"({res['improve_pct']:+.2f}%)"
                    )
                else:
                    print(
                        f"  [{split.upper():4s} | WIND] "
                        f"U10: {res['baseline_u10_rmse']:.4f} -> {res['georac_u10_rmse']:.4f} ({res['u10_improve_pct']:+.2f}%) | "
                        f"V10: {res['baseline_v10_rmse']:.4f} -> {res['georac_v10_rmse']:.4f} ({res['v10_improve_pct']:+.2f}%)"
                    )
    print("=== Demo completed successfully ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
