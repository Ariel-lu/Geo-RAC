#!/usr/bin/env python3
"""Generate a synthetic meteorological dataset for self-contained Geo-RAC demos.

Produces synthetic 9x9 forecast patches, 15-dimensional station terrain
descriptors (Eq. 1), and terrain-dependent forecast biases across T2M (K),
MSL (Pa), and 10 m wind components U10/V10 (m/s). No proprietary observations
or external services are required.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from georac.ontology import StationOntology


def generate_synthetic_benchmark(
    *,
    n_archive_stations: int = 36,
    n_cold_stations: int = 24,
    n_history_steps: int = 40,
    n_test_steps: int = 16,
    seed: int = 42,
) -> tuple[StationOntology, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate synthetic ontology, 2025 archive, 2026 warm-start, and 2026 cold-start sets."""
    rng = np.random.default_rng(seed)
    n_total = n_archive_stations + n_cold_stations

    # Place stations over a realistic mid-latitude domain with varied terrain classes
    lats = rng.uniform(22.0, 44.0, size=n_total)
    lons = rng.uniform(100.0, 124.0, size=n_total)
    terrain_classes = rng.integers(0, 4, size=n_total)  # 0: plain, 1: hills, 2: mountain, 3: coastal
    surface_classes = rng.integers(0, 5, size=n_total)

    elev_base = np.where(
        terrain_classes == 0,
        rng.uniform(10.0, 220.0, size=n_total),
        np.where(
            terrain_classes == 1,
            rng.uniform(250.0, 750.0, size=n_total),
            np.where(
                terrain_classes == 2,
                rng.uniform(900.0, 2400.0, size=n_total),
                rng.uniform(5.0, 120.0, size=n_total),
            ),
        ),
    )
    rix5km = np.clip(0.05 + 0.12 * terrain_classes + rng.normal(0.0, 0.04, size=n_total), 0.0, 0.9)
    rix500m = np.clip(rix5km * rng.uniform(0.7, 1.3, size=n_total), 0.0, 0.95)
    rix10km = np.clip(rix5km * rng.uniform(0.8, 1.15, size=n_total), 0.0, 0.9)
    tpi5km = rng.normal(0.0, 40.0, size=n_total) * (terrain_classes == 2) + rng.normal(0.0, 10.0, size=n_total)
    z0 = np.clip(0.05 + 0.15 * terrain_classes + rng.uniform(0.0, 0.15, size=n_total), 0.01, 1.2)
    sigma_slope = np.clip(1.0 + 4.0 * terrain_classes + rng.uniform(0.0, 2.0, size=n_total), 0.1, 25.0)
    f_water = np.where(terrain_classes == 3, rng.uniform(0.35, 0.8, size=n_total), rng.uniform(0.0, 0.18, size=n_total))
    sigma_h = np.clip(5.0 + 35.0 * terrain_classes + rng.uniform(0.0, 15.0, size=n_total), 1.0, 300.0)
    sigma_elev = np.clip(sigma_h * 1.1, 1.0, 350.0)
    f_high = (elev_base >= 1500.0).astype(np.int64)

    station_ids = [f"SYN{i:04d}" for i in range(n_total)]
    ont_df = pd.DataFrame(
        {
            "station_id": station_ids,
            "lat": lats,
            "lon": lons,
            "elev": elev_base,
            "rix500m": rix500m,
            "rix5km": rix5km,
            "rix10km": rix10km,
            "tpi5km": tpi5km,
            "z0": z0,
            "sigma_slope": sigma_slope,
            "f_water": f_water,
            "sigma_h": sigma_h,
            "sigma_elev": sigma_elev,
            "tau_sfc": surface_classes,
            "tau_ter": terrain_classes,
            "f_high": f_high,
        }
    )
    ontology = StationOntology.from_dataframe(ont_df)

    # Spatial grid offsets for 9x9 local forecast patches
    gx, gy = np.meshgrid(np.linspace(-1.0, 1.0, 9), np.linspace(-1.0, 1.0, 9))

    def _build_split(sids: list[str], times: pd.DatetimeIndex) -> pd.DataFrame:
        rows: list[dict] = []
        for t_idx, ts in enumerate(times):
            # Shared synoptic wave state per timestamp
            phase = 2.0 * np.pi * (t_idx / max(len(times), 1))
            syn_t = 6.0 * np.sin(phase)
            syn_p = 700.0 * np.cos(phase)
            syn_u = 4.5 * np.cos(phase + 0.4)
            syn_v = 3.5 * np.sin(phase - 0.3)

            for sid in sids:
                meta = ontology.get_station(sid)
                lat = float(meta["lat"])
                elev = float(meta["elev"])
                z0_val = float(meta["z0"])
                fw = float(meta["f_water"])
                ter = int(meta["tau_ter"])

                # Coarse NWP forecast (smoothly misses fine-scale terrain bias)
                pred_t2m = 295.0 - 0.35 * (lat - 30.0) + syn_t + rng.normal(0.0, 0.4)
                pred_msl = 101100.0 + syn_p + rng.normal(0.0, 25.0)
                pred_u10 = 1.6 * syn_u + 1.8 * (lat - 33.0) / 10.0 + rng.normal(0.0, 0.4)
                pred_v10 = 1.6 * syn_v - 1.2 * (fw - 0.2) + rng.normal(0.0, 0.4)

                # Local 9x9 patches capturing synoptic gradient around the station
                patch_t2m = (pred_t2m + 1.1 * gx - 0.8 * gy + rng.normal(0.0, 0.15, size=(9, 9))).astype(np.float32)
                patch_msl = (pred_msl + 120.0 * gx + 80.0 * gy + rng.normal(0.0, 8.0, size=(9, 9))).astype(np.float32)
                patch_u10 = (pred_u10 + 0.9 * gx + 0.4 * gy + rng.normal(0.0, 0.12, size=(9, 9))).astype(np.float32)
                patch_v10 = (pred_v10 - 0.5 * gx + 0.8 * gy + rng.normal(0.0, 0.12, size=(9, 9))).astype(np.float32)

                # Physical terrain-driven residual (unresolved by coarse NWP grid)
                bias_t2m = -0.0022 * elev + 1.4 * fw - 0.7 * (ter == 2) + 0.15 * syn_t * (ter >= 1)
                bias_msl = -0.25 * elev + 150.0 * (ter == 3) - 100.0 * (ter == 2) + 0.15 * syn_p
                # Realistic surface wind drag + slight topographic rotation relative to coarse NWP
                drag = np.clip(0.88 - 0.38 * z0_val + 0.12 * fw, 0.42, 0.95)
                rot = 0.22 if ter == 2 else (-0.12 if ter == 1 else 0.05)
                c_r, s_r = np.cos(rot), np.sin(rot)
                obs_u10 = drag * (c_r * pred_u10 - s_r * pred_v10) + rng.normal(0.0, 0.25)
                obs_v10 = drag * (s_r * pred_u10 + c_r * pred_v10) + rng.normal(0.0, 0.25)

                obs_t2m = pred_t2m + bias_t2m + rng.normal(0.0, 0.35)
                obs_msl = pred_msl + bias_msl + rng.normal(0.0, 22.0)

                rows.append(
                    {
                        "station_id": sid,
                        "valid_time": ts,
                        "month": int(ts.month),
                        "pred_t2m": float(pred_t2m),
                        "obs_t2m": float(obs_t2m),
                        "patch_t2m": patch_t2m.ravel(),
                        "pred_msl": float(pred_msl),
                        "obs_msl": float(obs_msl),
                        "patch_msl": patch_msl.ravel(),
                        "pred_u10": float(pred_u10),
                        "pred_v10": float(pred_v10),
                        "obs_u10": float(obs_u10),
                        "obs_v10": float(obs_v10),
                        "patch_u10": patch_u10.ravel(),
                        "patch_v10": patch_v10.ravel(),
                    }
                )
        return pd.DataFrame(rows)

    archive_sids = station_ids[:n_archive_stations]
    cold_sids = station_ids[n_archive_stations:]

    hist_times = pd.date_range("2025-06-01 00:00:00", periods=n_history_steps, freq="2D", tz="UTC")
    test_times = pd.date_range("2026-06-24 00:00:00", periods=n_test_steps, freq="2D", tz="UTC")

    history_df = _build_split(archive_sids, hist_times)
    warm_test_df = _build_split(archive_sids[: min(16, n_archive_stations)], test_times)
    cold_test_df = _build_split(cold_sids, test_times)
    return ontology, history_df, warm_test_df, cold_test_df


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic Geo-RAC Parquet and JSON inputs.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/synthetic_data"))
    parser.add_argument("--archive-stations", type=int, default=36)
    parser.add_argument("--cold-stations", type=int, default=24)
    parser.add_argument("--history-steps", type=int, default=40)
    parser.add_argument("--test-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ontology, history_df, warm_df, cold_df = generate_synthetic_benchmark(
        n_archive_stations=args.archive_stations,
        n_cold_stations=args.cold_stations,
        n_history_steps=args.history_steps,
        n_test_steps=args.test_steps,
        seed=args.seed,
    )

    history_df.to_parquet(args.output_dir / "history_2025.parquet", index=False)
    warm_df.to_parquet(args.output_dir / "test_2026_warm.parquet", index=False)
    cold_df.to_parquet(args.output_dir / "test_2026_cold.parquet", index=False)

    ont_records = ontology.df.reset_index().to_dict(orient="records")
    (args.output_dir / "ontology.json").write_text(json.dumps(ont_records, indent=2), encoding="utf-8")
    print(f"Wrote synthetic dataset to {args.output_dir.resolve()}")
    print(f"  history rows : {len(history_df):,}")
    print(f"  warm rows    : {len(warm_df):,}")
    print(f"  cold rows    : {len(cold_df):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
