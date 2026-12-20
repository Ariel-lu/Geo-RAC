"""Paper §3.6: Physical two-stage fit/freeze -> blind evaluation pipeline."""
from __future__ import annotations

import gc
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from georac.correction import fit_scalar_eq5, fit_wind_eq69, predict_scalar_eq5, predict_wind_eq69
from georac.ontology import build_station_arrays, load_terrain_ontology
from georac.reranker import extract_patch_features, fit_ltr_5fold, load_msl_gradient, score_ltr_blind
from georac.retrieval import TWO_WEEKS_S, build_four_tier_pools, extract_retrieval_vectors, retrieve_candidates, to_utc_seconds


def _valid_candidate_mask(hits: dict[str, np.ndarray], var: str) -> np.ndarray:
    if var == "wind":
        return np.isfinite(hits["dist"]) & (hits["nb_sid_idx"] >= 0) & np.isfinite(hits["nb_obs_u"]) & np.isfinite(hits["nb_obs_v"])
    return np.isfinite(hits["dist"]) & (hits["nb_sid_idx"] >= 0) & np.isfinite(hits["nb_bias"])


def _extract_fallback_coords(*dfs: pd.DataFrame) -> dict[str, tuple[float, float]]:
    coords: dict[str, tuple[float, float]] = {}
    for df in dfs:
        if "station_lat" in df.columns and "station_lon" in df.columns:
            for r in df.drop_duplicates("station_id")[["station_id", "station_lat", "station_lon"]].itertuples(index=False):
                coords[str(r.station_id)] = (float(r.station_lat), float(r.station_lon))
    return coords


def stage_fit(
    *,
    hist_parquet: Path,
    ontology_path: Path,
    model_dir: Path,
    split: str,
    var: str,
    msl_hist_parquet: Path | None = None,
    top_k: int = 80,
    tier1_km: float = 150.0,
    tier23_km: float = 500.0,
    max_elev_diff_m: float = 500.0,
    max_rix_diff: float = 0.3,
    max_water_diff: float = 0.4,
    rel_margin: float = 1.0,
    max_k: int = 25,
    wind_idw_power: float = 1.0,
    n_splits: int = 5,
    n_estimators: int = 200,
    learning_rate: float = 0.05,
    max_depth: int = 6,
    num_leaves: int = 31,
    max_train_queries: int = 80000,
    n_jobs: int = 4,
) -> Path:
    """FIT STAGE: Uses ONLY historical archive data; freezes all models & parameters to `model_dir`."""
    is_warm = (split == "warm")
    ont_table = load_terrain_ontology(ontology_path)

    tr_cols = (
        ["station_id", "station_lat", "station_lon", "valid_time", "month", "obs_u10", "obs_v10", "pred_u10", "pred_v10"]
        if var == "wind"
        else ["station_id", "station_lat", "station_lon", "valid_time", "month", f"obs_{var}", f"pred_{var}"]
    )
    avail = set(pq.read_schema(hist_parquet).names)
    df_tr = pd.read_parquet(hist_parquet, columns=[c for c in tr_cols if c in avail])
    df_tr["station_id"] = df_tr["station_id"].astype(str)

    h_sids = sorted(df_tr["station_id"].unique())
    sid_to_idx = {s: i for i, s in enumerate(h_sids)}
    st_arr = build_station_arrays(h_sids, ont_table, _extract_fallback_coords(df_tr))

    vecs_tr, wind_norm_stats, wind_vec_mode = extract_retrieval_vectors(hist_parquet, var, allow_fit_stats=True)
    pp_tr = extract_patch_features(hist_parquet, var)
    msl_g_tr = load_msl_gradient(df_tr, msl_hist_parquet)

    tier_counts = None
    if is_warm:
        pools_tr = {s: [s] for s in h_sids}
    else:
        pools_tr, tier_counts = build_four_tier_pools(
            h_sids, h_sids, sid_to_idx, st_arr, exclude_self=True,
            tier1_km=tier1_km, tier23_km=tier23_km,
            max_elev_diff_m=max_elev_diff_m, max_rix_diff=max_rix_diff, max_water_diff=max_water_diff,
        )

    hits_tr = retrieve_candidates(
        df_q=df_tr, vecs_q=vecs_tr, df_h=df_tr, vecs_h=vecs_tr, h_msl_grad=msl_g_tr,
        var=var, station_pools=pools_tr, sid_to_idx=sid_to_idx, top_k=top_k, exclude_7d=is_warm,
    )
    if not is_warm:
        q_sidx_tr = np.array([sid_to_idx[s] for s in df_tr["station_id"]], dtype=np.int32)
        assert not (hits_tr["nb_sid_idx"] == q_sidx_tr[:, None]).any(), "Cold-start self-station hit detected!"

    valid_tr = _valid_candidate_mask(hits_tr, var)
    if is_warm:
        vt_tr = to_utc_seconds(df_tr["valid_time"])
        q_groups_int = ((vt_tr - int(vt_tr.min())) // TWO_WEEKS_S).astype(np.int32)
        nb_groups_2d = hits_tr["nb_block"].astype(np.int32)
    else:
        q_groups_int = np.array([sid_to_idx[s] for s in df_tr["station_id"]], dtype=np.int32)
        nb_groups_2d = hits_tr["nb_sid_idx"].astype(np.int32)

    oof_2d, models = fit_ltr_5fold(
        df_tr, hits_tr, valid_tr, pp_tr, msl_g_tr, q_groups_int, nb_groups_2d,
        var, sid_to_idx, st_arr,
        n_splits=n_splits, n_estimators=n_estimators, learning_rate=learning_rate,
        max_depth=max_depth, num_leaves=num_leaves,
        max_train_queries=max_train_queries, n_jobs=n_jobs,
    )

    if var != "wind":
        stage3 = fit_scalar_eq5(df_tr=df_tr, hits_tr=hits_tr, oof_2d=oof_2d, var=var, rel_margin=rel_margin, max_k=max_k)
    else:
        stage3 = fit_wind_eq69(
            df_tr=df_tr, hits_tr=hits_tr, oof_2d=oof_2d,
            rel_margin=rel_margin, max_k=max_k, idw_power=wind_idw_power,
        )

    stage3["top_k"] = int(top_k)
    stage3["retrieval_cfg"] = {
        "tier1_km": float(tier1_km),
        "tier23_km": float(tier23_km),
        "max_elev_diff_m": float(max_elev_diff_m),
        "max_rix_diff": float(max_rix_diff),
        "max_water_diff": float(max_water_diff),
    }
    stage3["wind_vec_mode"] = wind_vec_mode
    if wind_norm_stats is not None:
        stage3["wind_norm_stats"] = {k: [float(v[0]), float(v[1])] for k, v in wind_norm_stats.items()}
    if tier_counts is not None:
        stage3["train_tier_station_counts"] = tier_counts

    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / "ltr_models.pkl", "wb") as f:
        pickle.dump(models, f)
    (model_dir / "frozen_params.json").write_text(json.dumps(stage3, indent=2), encoding="utf-8")
    del df_tr, vecs_tr, hits_tr, oof_2d, models
    gc.collect()
    return model_dir


def stage_eval(
    *,
    hist_parquet: Path,
    test_parquet: Path,
    ontology_path: Path,
    model_dir: Path,
    split: str,
    var: str,
    msl_hist_parquet: Path | None = None,
    msl_test_parquet: Path | None = None,
) -> dict[str, Any]:
    """EVAL STAGE: Loads frozen artifacts -> blind prediction -> reads test obs only for final RMSE."""
    is_warm = (split == "warm")
    with open(model_dir / "ltr_models.pkl", "rb") as f:
        models = pickle.load(f)
    stage3: dict[str, Any] = json.loads((model_dir / "frozen_params.json").read_text(encoding="utf-8"))
    top_k = int(stage3.get("top_k", 80))
    wind_norm_stats = (
        {k: (float(v[0]), float(v[1])) for k, v in stage3["wind_norm_stats"].items()}
        if "wind_norm_stats" in stage3
        else None
    )

    ont_table = load_terrain_ontology(ontology_path)
    tr_cols = (
        ["station_id", "station_lat", "station_lon", "valid_time", "month", "obs_u10", "obs_v10", "pred_u10", "pred_v10"]
        if var == "wind"
        else ["station_id", "station_lat", "station_lon", "valid_time", "month", f"obs_{var}", f"pred_{var}"]
    )
    te_blind_cols = (
        ["station_id", "station_lat", "station_lon", "valid_time", "month", "pred_u10", "pred_v10"]
        if var == "wind"
        else ["station_id", "station_lat", "station_lon", "valid_time", "month", f"pred_{var}"]
    )
    df_tr = pd.read_parquet(hist_parquet, columns=[c for c in tr_cols if c in set(pq.read_schema(hist_parquet).names)])
    df_te_blind = pd.read_parquet(test_parquet, columns=[c for c in te_blind_cols if c in set(pq.read_schema(test_parquet).names)])
    df_tr["station_id"] = df_tr["station_id"].astype(str)
    df_te_blind["station_id"] = df_te_blind["station_id"].astype(str)

    if not is_warm:
        assert set(df_tr["station_id"].unique()).isdisjoint(set(df_te_blind["station_id"].unique())), (
            "Cold-start evaluation requires train and test station sets to be strictly disjoint!"
        )

    all_sids = sorted(set(df_tr["station_id"].unique()) | set(df_te_blind["station_id"].unique()))
    sid_to_idx = {s: i for i, s in enumerate(all_sids)}
    st_arr = build_station_arrays(all_sids, ont_table, _extract_fallback_coords(df_tr, df_te_blind))

    vecs_tr, _, _ = extract_retrieval_vectors(
        hist_parquet, var, wind_norm_stats=wind_norm_stats,
        allow_fit_stats=False, expected_wind_mode=stage3.get("wind_vec_mode"),
    )
    vecs_te, _, _ = extract_retrieval_vectors(
        test_parquet, var, wind_norm_stats=wind_norm_stats,
        allow_fit_stats=False, expected_wind_mode=stage3.get("wind_vec_mode"),
    )
    pp_te = extract_patch_features(test_parquet, var)
    msl_g_tr = load_msl_gradient(df_tr, msl_hist_parquet)
    msl_g_te = load_msl_gradient(df_te_blind, msl_test_parquet)

    test_tier_counts = None
    if is_warm:
        pools_te = {s: [s] for s in df_te_blind["station_id"].unique()}
    else:
        h_sids = sorted(df_tr["station_id"].unique())
        rcfg = stage3.get("retrieval_cfg", {})
        pools_te, test_tier_counts = build_four_tier_pools(
            sorted(df_te_blind["station_id"].unique()), h_sids, sid_to_idx, st_arr, exclude_self=False,
            tier1_km=float(rcfg.get("tier1_km", 150.0)),
            tier23_km=float(rcfg.get("tier23_km", 500.0)),
            max_elev_diff_m=float(rcfg.get("max_elev_diff_m", 500.0)),
            max_rix_diff=float(rcfg.get("max_rix_diff", 0.3)),
            max_water_diff=float(rcfg.get("max_water_diff", 0.4)),
        )

    hits_te = retrieve_candidates(
        df_q=df_te_blind, vecs_q=vecs_te, df_h=df_tr, vecs_h=vecs_tr, h_msl_grad=msl_g_tr,
        var=var, station_pools=pools_te, sid_to_idx=sid_to_idx, top_k=top_k, exclude_7d=False,
    )
    valid_te = _valid_candidate_mask(hits_te, var)
    test_2d = score_ltr_blind(models, df_te_blind, hits_te, valid_te, pp_te, msl_g_te, var, sid_to_idx, st_arr)

    if var != "wind":
        preds = predict_scalar_eq5(stage3_params=stage3, df_te_blind=df_te_blind, hits_te=hits_te, test_2d=test_2d, var=var)
        y_te = pd.read_parquet(test_parquet, columns=[f"obs_{var}"])[f"obs_{var}"].to_numpy(dtype=np.float64)
        base_rmse = float(np.sqrt(np.mean((y_te - preds["base"]) ** 2)))
        cor_rmse = float(np.sqrt(np.mean((y_te - preds["pred"]) ** 2)))
        result: dict[str, Any] = {
            "baseline_rmse": base_rmse,
            "georac_rmse": cor_rmse,
            "improve_pct": (cor_rmse - base_rmse) / base_rmse * 100.0,
            "active_frac": float(preds["active"].mean()),
            "n_samples": int(len(y_te)),
            "frozen_params": {k: v for k, v in stage3.items() if k != "wind_norm_stats"},
        }
    else:
        preds = predict_wind_eq69(stage3_params=stage3, df_te_blind=df_te_blind, hits_te=hits_te, test_2d=test_2d)
        obs_df = pd.read_parquet(test_parquet, columns=["obs_u10", "obs_v10"])
        ou_te, ov_te = obs_df["obs_u10"].to_numpy(dtype=np.float64), obs_df["obs_v10"].to_numpy(dtype=np.float64)
        bu, bv = float(np.sqrt(np.mean((ou_te - preds["base_u"]) ** 2))), float(np.sqrt(np.mean((ov_te - preds["base_v"]) ** 2)))
        ru, rv = float(np.sqrt(np.mean((ou_te - preds["pred_u"]) ** 2))), float(np.sqrt(np.mean((ov_te - preds["pred_v"]) ** 2)))
        result = {
            "baseline_u10_rmse": bu,
            "baseline_v10_rmse": bv,
            "georac_u10_rmse": ru,
            "georac_v10_rmse": rv,
            "u10_improve_pct": (ru - bu) / bu * 100.0,
            "v10_improve_pct": (rv - bv) / bv * 100.0,
            "active_frac": float(preds["active"].mean()),
            "n_samples": int(len(ou_te)),
            "frozen_params": {k: v for k, v in stage3.items() if k != "wind_norm_stats"},
        }

    if test_tier_counts is not None:
        result["test_tier_station_counts"] = test_tier_counts
    del df_tr, df_te_blind, vecs_tr, vecs_te, hits_te, test_2d
    gc.collect()
    return result
