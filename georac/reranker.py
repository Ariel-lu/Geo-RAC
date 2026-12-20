"""Paper §3.4 (Eq. 4): 5-fold GroupKFold pointwise LightGBM LTR reranker."""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import GroupKFold

from georac.ontology import haversine_km
from georac.retrieval import to_utc_seconds


def extract_patch_features(parquet_path: Path, var: str) -> np.ndarray:
    """Extract 9x9 spatial patch gradient/summary descriptors (8 dims scalar, 24 dims wind)."""
    pf = pq.ParquetFile(parquet_path)
    schema = set(pf.schema_arrow.names)
    cols = (
        [c for c in ("patch_u10_9x9", "patch_v10_9x9", "patch_t2m_9x9") if c in schema]
        if var == "wind"
        else ([f"patch_{var}_9x9"] if f"patch_{var}_9x9" in schema else [])
    )
    if not cols:
        return np.zeros((pf.metadata.num_rows, 1), dtype=np.float32)

    parts = []
    for batch in pf.iter_batches(batch_size=65536, columns=cols):
        bdf = batch.to_pandas()
        ch_feats = []
        for c in cols:
            arr = np.vstack([
                np.asarray(x, dtype=np.float32).ravel()[:81] if x is not None and len(x) >= 81 else np.zeros(81, dtype=np.float32)
                for x in bdf[c]
            ])
            arr = np.where(np.isfinite(arr), arr, 0.0)
            g = arr.reshape(-1, 9, 9)
            ctr = g[:, 4, 4]
            m9, s9 = g.mean(axis=(1, 2)), g.std(axis=(1, 2))
            m3, s3 = g[:, 3:6, 3:6].mean(axis=(1, 2)), g[:, 3:6, 3:6].std(axis=(1, 2))
            gx, gy = g[:, 4, 5] - g[:, 4, 3], g[:, 5, 4] - g[:, 3, 4]
            ch_feats.append(
                np.column_stack([ctr - m9, s9, m3 - m9, s3, gx, gy, np.hypot(gx, gy), ctr - m3]).astype(np.float32)
            )
        parts.append(np.hstack(ch_feats))
    stacked = np.vstack(parts)
    return np.where(np.isfinite(stacked), stacked, 0.0).astype(np.float32)


def load_msl_gradient(df: pd.DataFrame, msl_parquet: Path | None) -> np.ndarray:
    """Return `(N, 3)` `[msl_gx, msl_gy, msl_gmag]` aligned by `(station_id, valid_time)` (§3.4)."""
    if msl_parquet is None or not Path(msl_parquet).is_file():
        return np.zeros((len(df), 3), dtype=np.float32)
    msl_pp = extract_patch_features(msl_parquet, "msl")
    if msl_pp.shape[1] < 7:
        return np.zeros((len(df), 3), dtype=np.float32)
    msl_keys = pd.read_parquet(msl_parquet, columns=["station_id", "valid_time"])
    msl_keys["station_id"] = msl_keys["station_id"].astype(str)
    msl_keys["vt_s"] = to_utc_seconds(msl_keys["valid_time"])
    msl_keys["gx"] = msl_pp[:, 4]
    msl_keys["gy"] = msl_pp[:, 5]
    msl_keys["gmag"] = msl_pp[:, 6]
    msl_keys = msl_keys.drop_duplicates(["station_id", "vt_s"])

    q_df = pd.DataFrame({
        "station_id": df["station_id"].astype(str).to_numpy(),
        "vt_s": to_utc_seconds(df["valid_time"]),
    })
    merged = q_df.merge(msl_keys[["station_id", "vt_s", "gx", "gy", "gmag"]], on=["station_id", "vt_s"], how="left")
    arr = merged[["gx", "gy", "gmag"]].to_numpy(dtype=np.float32)
    return np.where(np.isfinite(arr), arr, 0.0)


def slice_hits(hits: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[idx] for k, v in hits.items()}


def build_ltr_features(
    df: pd.DataFrame,
    hits: dict[str, np.ndarray],
    valid: np.ndarray,
    patch_phys: np.ndarray | None,
    q_msl_grad: np.ndarray,
    var: str,
    sid_to_idx: dict[str, int],
    st_arr: dict[str, np.ndarray],
    *,
    include_target: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Build Paper §3.4 candidate compatibility features strictly over the supplied `valid` mask."""
    dist, nb_sidx, nb_month = hits["dist"], hits["nb_sid_idx"], hits["nb_month"]
    q_sidx = np.array([sid_to_idx.get(s, 0) for s in df["station_id"]], dtype=np.int32)
    q_dt = pd.to_datetime(df["valid_time"], utc=True)
    q_month = df["month"].to_numpy(dtype=np.int16)
    q_hour = q_dt.dt.hour.to_numpy(dtype=np.float32)
    q_doy = q_dt.dt.dayofyear.to_numpy(dtype=np.float32)

    qi_2d, rk_2d = np.nonzero(valid)
    qs, ns = q_sidx[qi_2d], nb_sidx[qi_2d, rk_2d]

    d_flat = dist[qi_2d, rk_2d].astype(np.float32)
    d_clean = np.where(valid, dist, np.nan)
    has_row = valid.any(axis=1)
    d_min = np.zeros(len(df), dtype=np.float32)
    d_std = np.ones(len(df), dtype=np.float32)
    if has_row.any():
        d_min[has_row] = np.nanmin(d_clean[has_row], axis=1)
        d_std[has_row] = np.nanstd(d_clean[has_row], axis=1)
    d_rel = ((d_flat - d_min[qi_2d]) / (d_std[qi_2d] + 1e-6)).astype(np.float32)
    d_ratio = (d_flat / (d_min[qi_2d] + 1e-6)).astype(np.float32)

    qm, nm = q_month[qi_2d].astype(np.float32), nb_month[qi_2d, rk_2d].astype(np.float32)
    mdiff = np.minimum(np.abs(qm - nm), 12.0 - np.abs(qm - nm))
    qh, qd = q_hour[qi_2d], q_doy[qi_2d]
    nh = hits["nb_hour"][qi_2d, rk_2d].astype(np.float32)
    nd = hits["nb_doy"][qi_2d, rk_2d].astype(np.float32)
    hdiff = np.minimum(np.abs(qh - nh), 24.0 - np.abs(qh - nh))
    same_h = (hdiff < 0.5).astype(np.float32)
    ddiff = np.minimum(np.abs(qd - nd), 365.0 - np.abs(qd - nd))

    geo_d = haversine_km(st_arr["lat"][qs], st_arr["lon"][qs], st_arr["lat"][ns], st_arr["lon"][ns]).astype(np.float32)
    geo_d = np.where(np.isfinite(geo_d), geo_d, 0.0)
    d_elev = (st_arr["elev"][ns] - st_arr["elev"][qs]).astype(np.float32)
    d_tpi = (st_arr["tpi5k"][ns] - st_arr["tpi5k"][qs]).astype(np.float32)

    q_gx, q_gy, q_gm = q_msl_grad[qi_2d, 0], q_msl_grad[qi_2d, 1], q_msl_grad[qi_2d, 2]
    n_gx, n_gy, n_gm = hits["nb_msl_gx"][qi_2d, rk_2d], hits["nb_msl_gy"][qi_2d, rk_2d], hits["nb_msl_gmag"][qi_2d, rk_2d]
    msl_g_diff = np.abs(q_gm - n_gm)
    msl_g_cos = (q_gx * n_gx + q_gy * n_gy) / (q_gm * n_gm + 1e-6)

    feats = [
        d_flat, d_rel, d_ratio, rk_2d.astype(np.float32),
        mdiff, ddiff, hdiff, same_h,
        np.sin(2.0 * np.pi * qh / 24.0), np.cos(2.0 * np.pi * qh / 24.0),
        np.sin(2.0 * np.pi * qd / 365.0), np.cos(2.0 * np.pi * qd / 365.0),
        q_gm, n_gm, msl_g_diff, msl_g_cos,
        geo_d, d_elev, np.abs(d_elev), d_tpi, np.abs(d_tpi),
        np.abs(st_arr["rix500"][ns] - st_arr["rix500"][qs]),
        np.abs(st_arr["rix5k"][ns] - st_arr["rix5k"][qs]),
        np.abs(st_arr["rix10k"][ns] - st_arr["rix10k"][qs]),
        np.abs(st_arr["z0"][ns] - st_arr["z0"][qs]),
        np.abs(st_arr["slope_std"][ns] - st_arr["slope_std"][qs]),
        np.abs(st_arr["water"][ns] - st_arr["water"][qs]),
        np.abs(st_arr["sigma_h"][ns] - st_arr["sigma_h"][qs]),
        np.abs(st_arr["elev_std"][ns] - st_arr["elev_std"][qs]),
        (st_arr["terrain"][qs] == st_arr["terrain"][ns]).astype(np.float32),
        (st_arr["surface"][qs] == st_arr["surface"][ns]).astype(np.float32),
        (st_arr["urban"][qs] == st_arr["urban"][ns]).astype(np.float32),
        (st_arr["highland"][qs] == st_arr["highland"][ns]).astype(np.float32),
        st_arr["elev"][qs], st_arr["tpi5k"][qs], st_arr["rix5k"][qs], st_arr["slope_std"][qs],
        st_arr["water"][qs], st_arr["sigma_h"][qs],
    ]

    y = None
    if var != "wind":
        q_pred = df[f"pred_{var}"].to_numpy(dtype=np.float32)
        nb_p, nb_b, nb_o = hits["nb_pred"][qi_2d, rk_2d], hits["nb_bias"][qi_2d, rk_2d], hits["nb_obs"][qi_2d, rk_2d]
        qp = q_pred[qi_2d]
        med_b = np.zeros(len(df), dtype=np.float32)
        med_o = np.zeros(len(df), dtype=np.float32)
        if has_row.any():
            med_b[has_row] = np.nanmedian(np.where(valid[has_row], hits["nb_bias"][has_row], np.nan), axis=1).astype(np.float32)
            med_o[has_row] = np.nanmedian(np.where(valid[has_row], hits["nb_obs"][has_row], np.nan), axis=1).astype(np.float32)
        feats.extend([
            qp, nb_p, nb_p - qp, np.abs(nb_p - qp), nb_b, np.abs(nb_b),
            nb_o - qp, np.abs(nb_o - qp), np.abs(nb_b - med_b[qi_2d]), np.abs(nb_o - med_o[qi_2d]),
        ])
        if include_target:
            q_obs = df[f"obs_{var}"].to_numpy(dtype=np.float32)
            y = np.abs(q_obs[qi_2d] - nb_o).astype(np.float32)
    else:
        qu_p, qv_p = df["pred_u10"].to_numpy(dtype=np.float32), df["pred_v10"].to_numpy(dtype=np.float32)
        q_spd = np.hypot(qu_p, qv_p)
        nb_up, nb_vp = hits["nb_pred_u"][qi_2d, rk_2d], hits["nb_pred_v"][qi_2d, rk_2d]
        nb_uo, nb_vo = hits["nb_obs_u"][qi_2d, rk_2d], hits["nb_obs_v"][qi_2d, rk_2d]
        nb_ub, nb_vb = nb_uo - nb_up, nb_vo - nb_vp
        qp_u, qp_v, qp_s = qu_p[qi_2d], qv_p[qi_2d], q_spd[qi_2d]
        ang_cos = np.cos(np.arctan2(qp_u, qp_v) - np.arctan2(nb_up, nb_vp))
        asp_q, asp_n = st_arr["aspect"][qs], st_arr["aspect"][ns]
        asp_cos = np.where(np.isfinite(asp_q) & np.isfinite(asp_n), np.cos(np.radians(asp_q - asp_n)), 0.0).astype(np.float32)
        d_z0 = np.abs(st_arr["z0"][ns] - st_arr["z0"][qs])
        feats.extend([
            qp_u, qp_v, qp_s, nb_up, nb_vp, np.hypot(nb_up, nb_vp), np.hypot(nb_uo, nb_vo),
            nb_ub, nb_vb, np.hypot(nb_ub, nb_vb),
            np.hypot(nb_up - qp_u, nb_vp - qp_v), np.hypot(nb_uo - qp_u, nb_vo - qp_v),
            ang_cos, asp_cos, qp_s * d_z0, qp_s * st_arr["rix5k"][qs],
        ])
        if include_target:
            qu_o, qv_o = df["obs_u10"].to_numpy(dtype=np.float32), df["obs_v10"].to_numpy(dtype=np.float32)
            y = np.hypot(nb_uo - qu_o[qi_2d], nb_vo - qv_o[qi_2d]).astype(np.float32)

    if patch_phys is not None and patch_phys.shape[0] == len(df):
        X = np.hstack([np.column_stack(feats).astype(np.float32), patch_phys[qi_2d]])
    else:
        X = np.column_stack(feats).astype(np.float32)
    X = np.where(np.isfinite(X), X, 0.0)
    if y is not None:
        med_y = float(np.nanmedian(y)) if np.isfinite(y).any() else 0.0
        y = np.where(np.isfinite(y), y, med_y)
    return X, y


def fit_ltr_5fold(
    df_tr: pd.DataFrame,
    hits_tr: dict[str, np.ndarray],
    valid_tr: np.ndarray,
    pp_tr: np.ndarray | None,
    q_msl_tr: np.ndarray,
    q_groups_int: np.ndarray,
    nb_groups_2d: np.ndarray,
    var: str,
    sid_to_idx: dict[str, int],
    st_arr: dict[str, np.ndarray],
    *,
    n_splits: int = 5,
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    max_depth: int = 6,
    num_leaves: int = 31,
    min_child_samples: int = 50,
    max_train_queries: int = 80000,
    random_state: int = 42,
    n_jobs: int = 4,
    warm_season_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, list[lgb.LGBMRegressor]]:
    """Train 5-fold GroupKFold pointwise LightGBM ranker with per-fold feature/label isolation."""
    n_tr, k = valid_tr.shape
    rng = np.random.default_rng(random_state)
    cand_q = np.nonzero((warm_season_mask if warm_season_mask is not None else True) & valid_tr.any(axis=1))[0]
    chosen = np.sort(rng.choice(cand_q, size=max_train_queries, replace=False)) if len(cand_q) > max_train_queries else cand_q

    df_sub = df_tr.iloc[chosen].reset_index(drop=True)
    hits_sub = slice_hits(hits_tr, chosen)
    val_sub = valid_tr[chosen]
    pp_sub = pp_tr[chosen] if (pp_tr is not None and len(pp_tr) == n_tr) else None
    msl_sub = q_msl_tr[chosen]
    q_grp_sub = q_groups_int[chosen]
    nb_grp_sub = nb_groups_2d[chosen]

    n_unique_groups = len(np.unique(q_grp_sub))
    eff_splits = min(n_splits, max(2, n_unique_groups))

    params: dict[str, Any] = dict(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=-1,
    )
    gkf = GroupKFold(n_splits=eff_splits)
    oof_2d = np.full((n_tr, k), np.inf, dtype=np.float32)
    models: list[lgb.LGBMRegressor] = []

    for tr_q_i, va_q_i in gkf.split(np.zeros(len(chosen)), groups=q_grp_sub):
        val_groups = np.unique(q_grp_sub[va_q_i])
        val_mask_tr = val_sub[tr_q_i] & (~np.isin(nb_grp_sub[tr_q_i], val_groups))
        val_mask_va = val_sub[va_q_i] & (~np.isin(nb_grp_sub[va_q_i], val_groups))
        if not val_mask_tr.any():
            continue

        X_f_tr, y_f_tr = build_ltr_features(
            df_sub.iloc[tr_q_i].reset_index(drop=True),
            slice_hits(hits_sub, tr_q_i),
            val_mask_tr,
            pp_sub[tr_q_i] if pp_sub is not None else None,
            msl_sub[tr_q_i],
            var, sid_to_idx, st_arr, include_target=True,
        )
        assert y_f_tr is not None
        model = lgb.LGBMRegressor(**params)
        model.fit(X_f_tr, y_f_tr)
        models.append(model)
        del X_f_tr, y_f_tr

        if val_mask_va.any():
            X_f_va, _ = build_ltr_features(
                df_sub.iloc[va_q_i].reset_index(drop=True),
                slice_hits(hits_sub, va_q_i),
                val_mask_va,
                pp_sub[va_q_i] if pp_sub is not None else None,
                msl_sub[va_q_i],
                var, sid_to_idx, st_arr, include_target=False,
            )
            preds_va = model.booster_.predict(X_f_va).astype(np.float32)
            qi_loc, rk_loc = np.nonzero(val_mask_va)
            oof_2d[chosen[va_q_i[qi_loc]], rk_loc] = preds_va
            del X_f_va, preds_va
        gc.collect()

    return oof_2d, models


def score_ltr_blind(
    models: list[lgb.LGBMRegressor],
    df_te_blind: pd.DataFrame,
    hits_te: dict[str, np.ndarray],
    valid_te: np.ndarray,
    pp_te: np.ndarray | None,
    q_msl_te: np.ndarray,
    var: str,
    sid_to_idx: dict[str, int],
    st_arr: dict[str, np.ndarray],
    *,
    chunk_size: int = 100000,
) -> np.ndarray:
    """Chunked blind inference using the frozen 5-fold LightGBM ranker ensemble."""
    n_te = len(df_te_blind)
    test_2d = np.full(valid_te.shape, np.inf, dtype=np.float32)
    for start in range(0, n_te, chunk_size):
        end = min(start + chunk_size, n_te)
        cidx = np.arange(start, end)
        val_c = valid_te[start:end]
        if not val_c.any():
            continue
        X_c, _ = build_ltr_features(
            df_te_blind.iloc[start:end].reset_index(drop=True),
            slice_hits(hits_te, cidx),
            val_c,
            pp_te[start:end] if (pp_te is not None and len(pp_te) == n_te) else None,
            q_msl_te[start:end],
            var, sid_to_idx, st_arr, include_target=False,
        )
        preds_c = np.zeros(len(X_c), dtype=np.float32)
        for model in models:
            preds_c += model.booster_.predict(X_c).astype(np.float32) / len(models)
        t_chunk = np.full(val_c.shape, np.inf, dtype=np.float32)
        t_chunk[val_c] = preds_c
        test_2d[start:end] = t_chunk
        del X_c, preds_c, t_chunk
        gc.collect()
    return test_2d
