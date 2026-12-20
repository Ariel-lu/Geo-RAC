"""Paper §3.3 (Eqs. 2-3, Table 1, Table 12): Geography-aware four-tier candidate retrieval."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from georac.backends.base import VectorBackend
from georac.backends.numpy_backend import ExactNumpyBackend
from georac.ontology import SOFT_TERRAIN_KEYS, compute_archive_minmax_stats, haversine_km

SEVEN_DAYS_S = 7 * 86400
TWO_WEEKS_S = 14 * 86400


def to_utc_seconds(series: pd.Series) -> np.ndarray:
    """Convert any pandas datetime/string series to integer UTC epoch seconds (ns/us-safe)."""
    dt = pd.to_datetime(series, utc=True)
    return (dt.dt.as_unit("ns").astype("int64") // 10**9).to_numpy(dtype=np.int64)


def build_four_tier_pools(
    query_sids: list[str],
    archive_sids: list[str],
    sid_to_idx: dict[str, int],
    st_arr: dict[str, np.ndarray],
    *,
    exclude_self: bool,
    tier1_km: float = 150.0,
    tier23_km: float = 500.0,
    max_elev_diff_m: float = 500.0,
    max_rix_diff: float = 0.3,
    max_water_diff: float = 0.4,
    soft_top_m: int = 25,
) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Exact Paper Table 1, Table 12 & §3.6 four-tier cold-start station cascade.

    Returns `(station_pools, tier_counts)`:
      - Tier 1: d_geo <= 150 km
      - Tier 2: d_geo <= 500 km AND Table 12 hard filter (Delta_elev<=500m, Delta_RIX<=0.3, Delta_water<=0.4)
      - Tier 3: d_geo <= 500 km sorted by soft geographic distance phi (top `soft_top_m`)
      - Tier 4: National ontology twins (`terrain == qter` & `Delta_elev <= 500m`, top `soft_top_m`);
                empty pool falls back to raw forecast per §3.6.
    """
    h_idx = np.array([sid_to_idx[s] for s in archive_sids], dtype=np.int32)
    h_lat, h_lon = st_arr["lat"][h_idx], st_arr["lon"][h_idx]
    h_elev = st_arr["elev"][h_idx]
    h_rix5k = st_arr["rix5k"][h_idx]
    h_water = st_arr["water"][h_idx]
    h_ter = st_arr["terrain"][h_idx]

    s_min, s_rng = compute_archive_minmax_stats(archive_sids, sid_to_idx, st_arr)
    h_soft = np.column_stack([st_arr[k][h_idx] for k in SOFT_TERRAIN_KEYS]).astype(np.float64)
    h_soft_n = (h_soft - s_min) / s_rng

    counts = {
        "tier1_station_count": 0,
        "tier2_station_count": 0,
        "tier3_station_count": 0,
        "tier4_station_count": 0,
        "fallback_station_count": 0,
        "total_query_stations": len(query_sids),
    }

    pools: dict[str, list[str]] = {}
    for qsid in query_sids:
        qi = sid_to_idx[qsid]
        allowed = (h_idx != qi) if exclude_self else np.ones(len(h_idx), dtype=bool)

        qlat, qlon = float(st_arr["lat"][qi]), float(st_arr["lon"][qi])
        qelev = float(st_arr["elev"][qi])
        qrix5k = float(st_arr["rix5k"][qi])
        qwater = float(st_arr["water"][qi])
        qter = int(st_arr["terrain"][qi])

        d_geo = haversine_km(np.full(len(h_idx), qlat), np.full(len(h_idx), qlon), h_lat, h_lon)
        d_elev = np.abs(h_elev - qelev)
        d_rix = np.abs(h_rix5k - qrix5k)
        d_water = np.abs(h_water - qwater)

        q_soft = np.array([st_arr[k][qi] for k in SOFT_TERRAIN_KEYS], dtype=np.float64)
        phi = np.linalg.norm(h_soft_n - (q_soft - s_min) / s_rng, axis=1)

        t1 = np.nonzero(allowed & (d_geo <= tier1_km))[0]
        if len(t1) > 0:
            chosen = t1
            counts["tier1_station_count"] += 1
        else:
            hard = (d_elev <= max_elev_diff_m) & (d_rix <= max_rix_diff) & (d_water <= max_water_diff)
            t2 = np.nonzero(allowed & (d_geo <= tier23_km) & hard)[0]
            if len(t2) > 0:
                chosen = t2[np.argsort(phi[t2])[:soft_top_m]]
                counts["tier2_station_count"] += 1
            else:
                t3 = np.nonzero(allowed & (d_geo <= tier23_km))[0]
                if len(t3) > 0:
                    chosen = t3[np.argsort(phi[t3])[:soft_top_m]]
                    counts["tier3_station_count"] += 1
                else:
                    t4 = np.nonzero(allowed & (h_ter == qter) & (d_elev <= max_elev_diff_m))[0]
                    if len(t4) > 0:
                        chosen = t4[np.argsort(phi[t4])[:soft_top_m]]
                        counts["tier4_station_count"] += 1
                    else:
                        chosen = np.array([], dtype=np.int64)
                        counts["fallback_station_count"] += 1

        pool = [archive_sids[int(j)] for j in chosen]
        if exclude_self:
            assert qsid not in pool, f"Self-station leakage detected for {qsid}!"
        pools[qsid] = pool
    return pools, counts


def extract_retrieval_vectors(
    parquet_path: Path,
    var: str,
    wind_norm_stats: dict[str, tuple[float, float]] | None = None,
    *,
    allow_fit_stats: bool = True,
    expected_wind_mode: str | None = None,
) -> tuple[np.ndarray, dict[str, tuple[float, float]] | None, str]:
    """Extract 81-dim scalar or 243-dim normalized joint wind+T2M retrieval vectors (§3.2).

    Returns `(vectors, wind_norm_stats, mode)` where `mode` is `"scalar"`, `"precomputed"`,
    or `"raw_patches"`. When `allow_fit_stats=False` (evaluation stage), refuses to estimate
    wind normalization statistics from test inputs or mix incompatible vector modes.
    """
    pf = pq.ParquetFile(parquet_path)
    schema = set(pf.schema_arrow.names)

    if var != "wind":
        col = f"patch_{var}_9x9"
        parts = []
        for batch in pf.iter_batches(batch_size=65536, columns=[col]):
            arr = np.vstack([
                np.asarray(x, dtype=np.float32).ravel()[:81] if x is not None and len(x) >= 81 else np.zeros(81, dtype=np.float32)
                for x in batch.to_pandas()[col]
            ])
            parts.append(np.where(np.isfinite(arr), arr, 0.0))
        return np.vstack(parts).astype(np.float32), None, "scalar"

    has_precomputed = False
    if "joint_vec_wind_t2m_9x9" in schema:
        b0 = next(pf.iter_batches(batch_size=1, columns=["joint_vec_wind_t2m_9x9"])).to_pandas()["joint_vec_wind_t2m_9x9"].iloc[0]
        has_precomputed = (b0 is not None and len(b0) == 243)

    if has_precomputed and expected_wind_mode != "raw_patches":
        if (not allow_fit_stats) and expected_wind_mode == "raw_patches":
            raise ValueError("Incompatible wind vector mode: archive used raw_patches but test supplied precomputed vectors.")
        parts = []
        for batch in pf.iter_batches(batch_size=65536, columns=["joint_vec_wind_t2m_9x9"]):
            arr = np.vstack([
                np.asarray(x, dtype=np.float32).ravel()[:243] if x is not None and len(x) >= 243 else np.zeros(243, dtype=np.float32)
                for x in batch.to_pandas()["joint_vec_wind_t2m_9x9"]
            ])
            parts.append(np.where(np.isfinite(arr), arr, 0.0))
        return np.vstack(parts).astype(np.float32), wind_norm_stats, "precomputed"

    if (not allow_fit_stats) and expected_wind_mode == "precomputed":
        raise ValueError(
            "Incompatible wind vector mode: historical archive used precomputed `joint_vec_wind_t2m_9x9` "
            "without raw normalization statistics, so test data cannot fall back to raw patches."
        )
    if (not allow_fit_stats) and wind_norm_stats is None:
        raise ValueError(
            "Frozen archive `wind_norm_stats` are required during evaluation; "
            "refusing to estimate normalization statistics from test inputs."
        )

    cols = ["patch_u10_9x9", "patch_v10_9x9", "patch_t2m_9x9"]
    raw_channels: dict[str, list[np.ndarray]] = {c: [] for c in cols}
    for batch in pf.iter_batches(batch_size=65536, columns=cols):
        bdf = batch.to_pandas()
        for c in cols:
            arr = np.vstack([
                np.asarray(x, dtype=np.float32).ravel()[:81] if x is not None and len(x) >= 81 else np.zeros(81, dtype=np.float32)
                for x in bdf[c]
            ])
            raw_channels[c].append(np.where(np.isfinite(arr), arr, 0.0))

    stacked = {c: np.vstack(raw_channels[c]).astype(np.float32) for c in cols}
    if wind_norm_stats is None:
        wind_norm_stats = {}
        for pfx, c in zip(("patch_u10", "patch_v10", "patch_t2m"), cols):
            # §3.2 channel-wise statistics estimated strictly from the historical archive
            center_3x3 = stacked[c].reshape(-1, 9, 9)[:, 3:6, 3:6]
            mean = float(center_3x3.mean(dtype=np.float64))
            std = float(center_3x3.std(dtype=np.float64))
            wind_norm_stats[pfx] = (mean, std if abs(std) > 1e-6 else 1.0)

    segs = []
    for pfx, c in zip(("patch_u10", "patch_v10", "patch_t2m"), cols):
        mean, std = wind_norm_stats[pfx]
        segs.append(((stacked[c] - mean) / std).astype(np.float32))
    return np.hstack(segs).astype(np.float32), wind_norm_stats, "raw_patches"


def retrieve_candidates(
    *,
    df_q: pd.DataFrame,
    vecs_q: np.ndarray,
    df_h: pd.DataFrame,
    vecs_h: np.ndarray,
    h_msl_grad: np.ndarray,
    var: str,
    station_pools: dict[str, list[str]],
    sid_to_idx: dict[str, int],
    top_k: int = 80,
    exclude_7d: bool = False,
    backend: VectorBackend | None = None,
) -> dict[str, np.ndarray]:
    """Canonical Paper Eqs. 2-3 Top-K L2 retrieval over station-filtered archive pools.

    Uses pure L2 meteorological distance (no undocumented heuristic time/season pre-filters).
    """
    n = len(df_q)
    dist = np.full((n, top_k), np.nan, dtype=np.float32)
    nb_sid_idx = np.full((n, top_k), -1, dtype=np.int32)
    nb_month = np.full((n, top_k), -1, dtype=np.int16)
    nb_hour = np.full((n, top_k), -1, dtype=np.int16)
    nb_doy = np.full((n, top_k), -1, dtype=np.int16)
    nb_block = np.full((n, top_k), -1, dtype=np.int32)
    nb_msl_gx = np.full((n, top_k), 0.0, dtype=np.float32)
    nb_msl_gy = np.full((n, top_k), 0.0, dtype=np.float32)
    nb_msl_gmag = np.full((n, top_k), 0.0, dtype=np.float32)

    if var == "wind":
        nb_obs_u = np.full((n, top_k), np.nan, dtype=np.float32)
        nb_obs_v = np.full((n, top_k), np.nan, dtype=np.float32)
        nb_pred_u = np.full((n, top_k), np.nan, dtype=np.float32)
        nb_pred_v = np.full((n, top_k), np.nan, dtype=np.float32)
        h_ou = df_h["obs_u10"].to_numpy(dtype=np.float32)
        h_ov = df_h["obs_v10"].to_numpy(dtype=np.float32)
        h_pu = df_h["pred_u10"].to_numpy(dtype=np.float32)
        h_pv = df_h["pred_v10"].to_numpy(dtype=np.float32)
        h_valid_all = np.isfinite(h_ou) & np.isfinite(h_ov) & np.isfinite(h_pu) & np.isfinite(h_pv)
    else:
        nb_obs = np.full((n, top_k), np.nan, dtype=np.float32)
        nb_pred = np.full((n, top_k), np.nan, dtype=np.float32)
        nb_bias = np.full((n, top_k), np.nan, dtype=np.float32)
        h_o = df_h[f"obs_{var}"].to_numpy(dtype=np.float32)
        h_p = df_h[f"pred_{var}"].to_numpy(dtype=np.float32)
        h_b = h_o - h_p
        h_valid_all = np.isfinite(h_o) & (h_o != 0) & np.isfinite(h_p)

    h_month = df_h["month"].to_numpy(dtype=np.int16)
    h_sidx_all = np.array([sid_to_idx[s] for s in df_h["station_id"]], dtype=np.int32)
    h_gx, h_gy, h_gmag = h_msl_grad[:, 0], h_msl_grad[:, 1], h_msl_grad[:, 2]

    q_dt = pd.to_datetime(df_q["valid_time"], utc=True)
    h_dt = pd.to_datetime(df_h["valid_time"], utc=True)
    q_vt = to_utc_seconds(df_q["valid_time"])
    h_vt = to_utc_seconds(df_h["valid_time"])
    h_min_vt = int(h_vt.min())
    h_block_all = ((h_vt - h_min_vt) // TWO_WEEKS_S).astype(np.int32)
    h_doy = h_dt.dt.dayofyear.to_numpy(dtype=np.int16)
    h_hour = h_dt.dt.hour.to_numpy(dtype=np.int16)

    if backend is None:
        h_by_st: dict[str, np.ndarray] = {}
        for sid, grp in df_h.groupby("station_id").groups.items():
            idx = np.asarray(grp, dtype=np.int64)
            h_by_st[str(sid)] = idx[h_valid_all[idx]]
        backend = ExactNumpyBackend(vecs_h, h_vt, h_by_st)

    exclude_window_s = SEVEN_DAYS_S if exclude_7d else 0
    for qsid, grp in df_q.groupby("station_id").groups.items():
        qi = np.asarray(grp, dtype=np.int64)
        pool_sids = station_pools.get(str(qsid), [])
        if not pool_sids:
            continue
        top_d, top_h = backend.search_station_pool(
            vecs_q[qi], q_vt[qi], pool_sids, top_k=top_k, exclude_window_s=exclude_window_s
        )
        valid_d = np.isfinite(top_d) & (top_h >= 0)
        safe_h = np.where(valid_d, top_h, 0)

        dist[qi] = np.where(valid_d, top_d, np.nan).astype(np.float32)
        nb_sid_idx[qi] = np.where(valid_d, h_sidx_all[safe_h], -1)
        nb_month[qi] = np.where(valid_d, h_month[safe_h], -1)
        nb_hour[qi] = np.where(valid_d, h_hour[safe_h], -1)
        nb_doy[qi] = np.where(valid_d, h_doy[safe_h], -1)
        nb_block[qi] = np.where(valid_d, h_block_all[safe_h], -1)
        nb_msl_gx[qi] = np.where(valid_d, h_gx[safe_h], 0.0)
        nb_msl_gy[qi] = np.where(valid_d, h_gy[safe_h], 0.0)
        nb_msl_gmag[qi] = np.where(valid_d, h_gmag[safe_h], 0.0)
        if var == "wind":
            nb_obs_u[qi] = np.where(valid_d, h_ou[safe_h], np.nan)
            nb_obs_v[qi] = np.where(valid_d, h_ov[safe_h], np.nan)
            nb_pred_u[qi] = np.where(valid_d, h_pu[safe_h], np.nan)
            nb_pred_v[qi] = np.where(valid_d, h_pv[safe_h], np.nan)
        else:
            nb_obs[qi] = np.where(valid_d, h_o[safe_h], np.nan)
            nb_pred[qi] = np.where(valid_d, h_p[safe_h], np.nan)
            nb_bias[qi] = np.where(valid_d, h_b[safe_h], np.nan)

    payload: dict[str, np.ndarray] = {
        "dist": dist, "nb_sid_idx": nb_sid_idx, "nb_month": nb_month,
        "nb_hour": nb_hour, "nb_doy": nb_doy, "nb_block": nb_block,
        "nb_msl_gx": nb_msl_gx, "nb_msl_gy": nb_msl_gy, "nb_msl_gmag": nb_msl_gmag,
    }
    if var == "wind":
        payload.update(nb_obs_u=nb_obs_u, nb_obs_v=nb_obs_v, nb_pred_u=nb_pred_u, nb_pred_v=nb_pred_v)
    else:
        payload.update(nb_obs=nb_obs, nb_pred=nb_pred, nb_bias=nb_bias)
    return payload
