"""Adaptive neighbor selection and variable-specific correction (Section 3.5 & Appendix D)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from georac.config import ScalarCorrectionParams, SelectionConfig, WindCorrectionParams

_EPS = 1e-8


def select_neighbors(
    scored_pool: pd.DataFrame,
    selection_cfg: SelectionConfig,
) -> pd.DataFrame:
    """Select final analog set K(q) per query using fixed top-K or score-margin band."""
    if scored_pool.empty:
        return scored_pool.copy()

    ordered = scored_pool.sort_values(["query_idx", "score", "l2_dist"], kind="mergesort").copy()
    ordered["rerank_pos"] = ordered.groupby("query_idx").cumcount()

    if selection_cfg.adaptive:
        min_score = ordered.groupby("query_idx")["score"].transform("min")
        within_margin = ordered["score"] <= (min_score + selection_cfg.score_margin)
        keep = (
            (ordered["rerank_pos"] < selection_cfg.min_neighbors)
            | (within_margin & (ordered["rerank_pos"] < selection_cfg.max_neighbors))
        )
    else:
        keep = ordered["rerank_pos"] < selection_cfg.max_neighbors

    return ordered.loc[keep].reset_index(drop=True)


def _neighbor_weights(dists: np.ndarray, weighting: str) -> np.ndarray:
    if len(dists) == 0:
        return np.empty(0, dtype=np.float64)
    if weighting == "uniform":
        return np.full(len(dists), 1.0 / len(dists), dtype=np.float64)
    # Inverse-distance weighting (IDW)
    inv = 1.0 / np.maximum(dists.astype(np.float64), 1e-4)
    total = float(np.sum(inv))
    return inv / total if total > _EPS else np.full(len(dists), 1.0 / len(dists), dtype=np.float64)


def apply_scalar_correction(
    query_df: pd.DataFrame,
    selected_df: pd.DataFrame,
    variable: str,
    params: ScalarCorrectionParams,
    selection_cfg: SelectionConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply H3-B scalar residual correction (Eq. 5): y_corr = y_hat + alpha * r_K + beta."""
    pred_col = f"pred_{variable}"
    raw_pred = query_df[pred_col].to_numpy(dtype=np.float64)
    corrected = raw_pred.copy()
    n_selected = np.zeros(len(query_df), dtype=np.int32)

    if selected_df.empty:
        return corrected, n_selected

    for qi, grp in selected_df.groupby("query_idx", sort=False):
        q_idx = int(qi)
        w = _neighbor_weights(grp["l2_dist"].to_numpy(dtype=np.float64), selection_cfg.weighting)
        mean_residual = float(np.sum(w * grp["nb_residual"].to_numpy(dtype=np.float64)))
        corrected[q_idx] = raw_pred[q_idx] + params.alpha * mean_residual + params.beta
        n_selected[q_idx] = int(len(grp))

    return corrected, n_selected


def _blend_unit_direction(
    u_pred: float,
    v_pred: float,
    u_nb: float,
    v_nb: float,
    gamma: float,
) -> tuple[float, float]:
    """Stage 1 direction blending (Appendix D, Eq. 10)."""
    spd_p = math.hypot(u_pred, v_pred)
    du_p, dv_p = (u_pred / spd_p, v_pred / spd_p) if spd_p > _EPS else (1.0, 0.0)

    spd_n = math.hypot(u_nb, v_nb)
    du_n, dv_n = (u_nb / spd_n, v_nb / spd_n) if spd_n > _EPS else (du_p, dv_p)

    bu = (1.0 - gamma) * du_p + gamma * du_n
    bv = (1.0 - gamma) * dv_p + gamma * dv_n
    norm = math.hypot(bu, bv)
    if norm <= _EPS:
        return du_p, dv_p
    return bu / norm, bv / norm


def apply_wind_correction(
    query_df: pd.DataFrame,
    selected_df: pd.DataFrame,
    params: WindCorrectionParams,
    selection_cfg: SelectionConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply two-stage direction-aware wind correction (Appendix D, Eqs. 10-13)."""
    u_pred = query_df["pred_u10"].to_numpy(dtype=np.float64)
    v_pred = query_df["pred_v10"].to_numpy(dtype=np.float64)
    u_cor = u_pred.copy()
    v_cor = v_pred.copy()
    n_selected = np.zeros(len(query_df), dtype=np.int32)

    if selected_df.empty:
        return u_cor, v_cor, n_selected

    for qi, grp in selected_df.groupby("query_idx", sort=False):
        q_idx = int(qi)
        w = _neighbor_weights(grp["l2_dist"].to_numpy(dtype=np.float64), selection_cfg.weighting)
        nb_u = grp["nb_obs_u10"].to_numpy(dtype=np.float64)
        nb_v = grp["nb_obs_v10"].to_numpy(dtype=np.float64)
        nb_spd = np.hypot(nb_u, nb_v)

        u_nb_mean = float(np.sum(w * nb_u))
        v_nb_mean = float(np.sum(w * nb_v))
        s_nb_mean = float(np.sum(w * nb_spd))

        up = float(u_pred[q_idx])
        vp = float(v_pred[q_idx])
        spd_p = math.hypot(up, vp)
        du_p, dv_p = (up / spd_p, vp / spd_p) if spd_p > _EPS else (1.0, 0.0)

        # Stage 1: direction blending (Eq. 10)
        d_star_u, d_star_v = _blend_unit_direction(up, vp, u_nb_mean, v_nb_mean, params.dir_blend_gamma)

        # Stage 2: along-stream & orthogonal cross-stream projection in forecast frame (Eqs. 11-12)
        perp_u, perp_v = -dv_p, du_p
        a_nb = u_nb_mean * du_p + v_nb_mean * dv_p
        c_nb = u_nb_mean * perp_u + v_nb_mean * perp_v

        a_cor = params.along_alpha * a_nb + params.along_beta
        c_sign = 1.0 if c_nb >= 0.0 else -1.0
        c_cor = c_sign * (params.cross_alpha * abs(c_nb) + params.cross_beta)

        u_acs = a_cor * du_p + c_cor * perp_u
        v_acs = a_cor * dv_p + c_cor * perp_v

        # Speed prior + convex fusion (Eq. 13)
        w_prior = max(params.speed_prior_alpha * s_nb_mean + params.speed_prior_beta, 0.0)
        lam = params.fusion_lambda
        u_cor[q_idx] = lam * w_prior * d_star_u + (1.0 - lam) * u_acs
        v_cor[q_idx] = lam * w_prior * d_star_v + (1.0 - lam) * v_acs
        n_selected[q_idx] = int(len(grp))

    return u_cor, v_cor, n_selected


def calibrate_scalar_params_on_archive(
    obs_archive: np.ndarray,
    pred_archive: np.ndarray,
    mean_residual_archive: np.ndarray,
) -> ScalarCorrectionParams:
    """Fit H3-B (alpha, beta) strictly on historical archive records via closed-form OLS."""
    valid = np.isfinite(obs_archive) & np.isfinite(pred_archive) & np.isfinite(mean_residual_archive)
    if np.sum(valid) < 5:
        return ScalarCorrectionParams(alpha=1.0, beta=0.0)

    target_res = obs_archive[valid] - pred_archive[valid]
    r_k = mean_residual_archive[valid]
    design = np.column_stack([r_k, np.ones_like(r_k)])
    coef, *_ = np.linalg.lstsq(design, target_res, rcond=None)
    return ScalarCorrectionParams(alpha=float(coef[0]), beta=float(coef[1]))
