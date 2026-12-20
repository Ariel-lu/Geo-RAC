"""Paper §3.4 & §3.5: Adaptive neighbor selection (min_k=1) and verbatim analytical Eqs. 5-9."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

EPS = 1e-8
CANONICAL_WIND_INIT = np.array([0.97, 0.74, 1.5, 0.44, 0.5, 1.4, -1.0, 0.5], dtype=np.float64)


def presort_candidates(scores_2d: np.ndarray, dist_2d: np.ndarray) -> tuple[np.ndarray, ...]:
    order = np.argsort(scores_2d, axis=1)
    s_sorted = np.take_along_axis(scores_2d, order, axis=1)
    d_sorted = np.take_along_axis(dist_2d, order, axis=1)
    finite = np.isfinite(s_sorted)
    has_cand = finite[:, 0]
    s_min = np.where(has_cand, s_sorted[:, 0], 0.0)
    s_p50 = np.nanmedian(np.where(finite, s_sorted, np.nan), axis=1)
    spread = np.where(np.isfinite(s_p50 - s_min), np.maximum(s_p50 - s_min, 1e-6), 1.0)
    return order, s_sorted, d_sorted, finite, s_min, spread


def adaptive_neighbor_weights(
    s_sorted: np.ndarray,
    d_sorted: np.ndarray,
    finite: np.ndarray,
    s_min: np.ndarray,
    spread: np.ndarray,
    *,
    rel_margin: float = 1.0,
    max_k: int = 25,
    idw_power: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Paper §3.4 adaptive neighbor selection (`min_k = 1`):
        K(q) = {best candidate} U {i : s_{q,i} <= s_min + rel_margin * spread, rank < max_k}

    - `idw_power == 0.0`: verbatim unweighted arithmetic mean (Paper Eq. 5 default).
    - `idw_power > 0.0`: inverse-distance-weighted mean over `d_sorted`. Note that
      `ExactNumpyBackend` stores squared Euclidean distance (`||x_i - x_q||_2^2`), so
      `d_sorted ** (-idw_power)` corresponds to Euclidean distance raised to `-2 * idw_power`.
    """
    k = s_sorted.shape[1]
    ranks = np.arange(k)[None, :]
    keep = finite & ((ranks == 0) | ((s_sorted <= (s_min + rel_margin * spread)[:, None]) & (ranks < max_k)))
    w_s = np.where(keep, 1.0, 0.0)
    if idw_power > 0.0:
        d_pos = np.where(keep, np.maximum(d_sorted, 1e-6), 1.0)
        d_min = np.maximum(np.nanmin(np.where(keep, d_pos, np.nan), axis=1, keepdims=True), 1e-6)
        w_s = w_s * np.power(np.maximum(d_pos / d_min, 1e-6), -idw_power)
    w_sum = w_s.sum(axis=1, keepdims=True)
    w_s = np.divide(w_s, w_sum, out=np.zeros_like(w_s), where=w_sum > 0)
    return w_s, (w_sum[:, 0] > 0)


def fit_scalar_eq5(
    *,
    df_tr: pd.DataFrame,
    hits_tr: dict[str, np.ndarray],
    oof_2d: np.ndarray,
    var: str,
    rel_margin: float = 1.0,
    max_k: int = 25,
) -> dict[str, Any]:
    """Fit verbatim Paper Eq. 5 (`y_cor = y_hat + alpha * r_bar + beta`, unweighted mean) on archive OOF."""
    y_tr = df_tr[f"obs_{var}"].to_numpy(dtype=np.float64)
    p_tr = df_tr[f"pred_{var}"].to_numpy(dtype=np.float64)
    has_oof = np.isfinite(oof_2d).any(axis=1) & np.isfinite(y_tr) & np.isfinite(p_tr)

    y_sub, p_sub = y_tr[has_oof], p_tr[has_oof]
    r_raw = np.where(np.isfinite(hits_tr["nb_bias"]), hits_tr["nb_bias"], 0.0).astype(np.float64)[has_oof]
    ord_tr, s_s_tr, d_s_tr, fin_tr, smin_tr, spr_tr = presort_candidates(oof_2d[has_oof], hits_tr["dist"][has_oof])
    r_s_tr = np.take_along_axis(r_raw, ord_tr, axis=1)

    w_a, act_a = adaptive_neighbor_weights(
        s_s_tr, d_s_tr, fin_tr, smin_tr, spr_tr,
        rel_margin=rel_margin, max_k=max_k, idw_power=0.0,
    )
    r_m = np.sum(w_a * r_s_tr, axis=1)
    if act_a.sum() >= 5:
        A = np.column_stack([r_m[act_a], np.ones(int(act_a.sum()))])
        coef, *_ = np.linalg.lstsq(A, y_sub[act_a] - p_sub[act_a], rcond=None)
        alpha, beta = float(np.clip(coef[0], 0.0, 1.3)), float(coef[1])
    else:
        alpha, beta = 1.0, 0.0
    oof_rmse = float(np.sqrt(np.mean((y_sub - np.where(act_a, p_sub + alpha * r_m + beta, p_sub)) ** 2)))
    return {
        "rel_margin": float(rel_margin),
        "max_k": int(max_k),
        "alpha": round(alpha, 5),
        "beta": round(beta, 5),
        "oof_rmse": round(oof_rmse, 5),
    }


def predict_scalar_eq5(
    *,
    stage3_params: dict[str, Any],
    df_te_blind: pd.DataFrame,
    hits_te: dict[str, np.ndarray],
    test_2d: np.ndarray,
    var: str,
) -> dict[str, np.ndarray]:
    p_te = df_te_blind[f"pred_{var}"].to_numpy(dtype=np.float64)
    ord_te, s_s_te, d_s_te, fin_te, smin_te, spr_te = presort_candidates(test_2d, hits_te["dist"])
    r_s_te = np.take_along_axis(
        np.where(np.isfinite(hits_te["nb_bias"]), hits_te["nb_bias"], 0.0).astype(np.float64),
        ord_te,
        axis=1,
    )
    w_ar, act_ar = adaptive_neighbor_weights(
        s_s_te, d_s_te, fin_te, smin_te, spr_te,
        rel_margin=stage3_params["rel_margin"], max_k=stage3_params["max_k"], idw_power=0.0,
    )
    pred = np.where(act_ar, p_te + stage3_params["alpha"] * np.sum(w_ar * r_s_te, axis=1) + stage3_params["beta"], p_te)
    return {"pred": pred, "base": p_te, "active": act_ar}


def apply_wind_eq69(
    pu: np.ndarray,
    pv: np.ndarray,
    wu_o: np.ndarray,
    wv_o: np.ndarray,
    wspd_o: np.ndarray,
    act: np.ndarray,
    theta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact verbatim Paper §3.5 Eqs. 6-9 (non-mutating copy preserves orthogonal forecast axis d_hat)."""
    gamma, a_par, b_par, a_perp, b_perp, a_w, b_w, lam = theta
    spd_p = np.hypot(pu, pv)
    spd_n = np.hypot(wu_o, wv_o)

    dh_u = np.divide(pu, spd_p, out=np.zeros_like(pu), where=spd_p > EPS)
    dh_v = np.divide(pv, spd_p, out=np.zeros_like(pv), where=spd_p > EPS)
    dh_pu, dh_pv = -dh_v, dh_u

    dn_u = np.divide(wu_o, spd_n, out=np.zeros_like(wu_o), where=spd_n > EPS)
    dn_v = np.divide(wv_o, spd_n, out=np.zeros_like(wv_o), where=spd_n > EPS)

    # Eq. 6: Direction blending -> d*
    bu = (1.0 - gamma) * dh_u + gamma * dn_u
    bv = (1.0 - gamma) * dh_v + gamma * dn_v
    bn = np.hypot(bu, bv)
    ds_u = np.divide(bu, bn, out=dh_u.copy(), where=bn > EPS)
    ds_v = np.divide(bv, bn, out=dh_v.copy(), where=bn > EPS)

    # Eqs. 7-8: Along-stream & cross-stream projection onto original forecast axis d_hat / d_hat_perp
    a_nb = wu_o * dh_u + wv_o * dh_v
    c_nb = wu_o * dh_pu + wv_o * dh_pv
    a_cor = a_par * a_nb + b_par
    c_cor = a_perp * c_nb + b_perp
    u_acs = a_cor * dh_u + c_cor * dh_pu
    v_acs = a_cor * dh_v + c_cor * dh_pv

    # Eq. 9: Linear speed prior + vector fusion
    w_prior = np.maximum(a_w * wspd_o + b_w, 0.0)
    u_cor = lam * w_prior * ds_u + (1.0 - lam) * u_acs
    v_cor = lam * w_prior * ds_v + (1.0 - lam) * v_acs
    return np.where(act, u_cor, pu), np.where(act, v_cor, pv)


def fit_wind_eq69(
    *,
    df_tr: pd.DataFrame,
    hits_tr: dict[str, np.ndarray],
    oof_2d: np.ndarray,
    rel_margin: float = 1.0,
    max_k: int = 25,
    idw_power: float = 1.0,
) -> dict[str, Any]:
    """Fit verbatim Paper Eqs. 6-9 on archive OOF using single-start L-BFGS-B from canonical defaults."""
    ou_tr = df_tr["obs_u10"].to_numpy(dtype=np.float64)
    ov_tr = df_tr["obs_v10"].to_numpy(dtype=np.float64)
    pu_tr = df_tr["pred_u10"].to_numpy(dtype=np.float64)
    pv_tr = df_tr["pred_v10"].to_numpy(dtype=np.float64)
    has_oof = np.isfinite(oof_2d).any(axis=1) & np.isfinite(ou_tr) & np.isfinite(ov_tr)

    ou_s, ov_s, pu_s, pv_s = ou_tr[has_oof], ov_tr[has_oof], pu_tr[has_oof], pv_tr[has_oof]
    ord_tr, s_s_tr, d_s_tr, fin_tr, smin_tr, spr_tr = presort_candidates(oof_2d[has_oof], hits_tr["dist"][has_oof])
    nb_uo_s = np.take_along_axis(np.where(np.isfinite(hits_tr["nb_obs_u"]), hits_tr["nb_obs_u"], 0.0).astype(np.float64)[has_oof], ord_tr, axis=1)
    nb_vo_s = np.take_along_axis(np.where(np.isfinite(hits_tr["nb_obs_v"]), hits_tr["nb_obs_v"], 0.0).astype(np.float64)[has_oof], ord_tr, axis=1)
    nb_spdo_s = np.hypot(nb_uo_s, nb_vo_s)

    w_s, act = adaptive_neighbor_weights(
        s_s_tr, d_s_tr, fin_tr, smin_tr, spr_tr,
        rel_margin=rel_margin, max_k=max_k, idw_power=idw_power,
    )
    wu_o = np.sum(w_s * nb_uo_s, axis=1)
    wv_o = np.sum(w_s * nb_vo_s, axis=1)
    wspd_o = np.sum(w_s * nb_spdo_s, axis=1)

    bounds = [(0.0, 1.0), (0.0, 1.5), (-2.0, 2.5), (0.0, 1.5), (-2.0, 2.0), (0.0, 2.0), (-2.0, 2.0), (0.0, 1.0)]

    def _loss(th: np.ndarray) -> float:
        cu, cv = apply_wind_eq69(pu_s, pv_s, wu_o, wv_o, wspd_o, act, th)
        return float(np.sqrt(np.mean((ou_s - cu) ** 2)) + np.sqrt(np.mean((ov_s - cv) ** 2)))

    res = minimize(_loss, CANONICAL_WIND_INIT, method="L-BFGS-B", bounds=bounds, options={"maxiter": 150})
    return {
        "rel_margin": float(rel_margin),
        "max_k": int(max_k),
        "idw_power": float(idw_power),
        "theta_eq69": [round(float(x), 4) for x in res.x],
        "oof_uv_rmse": round(float(res.fun), 5),
    }


def predict_wind_eq69(
    *,
    stage3_params: dict[str, Any],
    df_te_blind: pd.DataFrame,
    hits_te: dict[str, np.ndarray],
    test_2d: np.ndarray,
) -> dict[str, np.ndarray]:
    pu_te = df_te_blind["pred_u10"].to_numpy(dtype=np.float64)
    pv_te = df_te_blind["pred_v10"].to_numpy(dtype=np.float64)
    ord_te, s_s_te, d_s_te, fin_te, smin_te, spr_te = presort_candidates(test_2d, hits_te["dist"])
    w_s_te, act_te = adaptive_neighbor_weights(
        s_s_te, d_s_te, fin_te, smin_te, spr_te,
        rel_margin=stage3_params["rel_margin"], max_k=stage3_params["max_k"], idw_power=stage3_params["idw_power"],
    )
    nb_uo_te = np.take_along_axis(np.where(np.isfinite(hits_te["nb_obs_u"]), hits_te["nb_obs_u"], 0.0).astype(np.float64), ord_te, axis=1)
    nb_vo_te = np.take_along_axis(np.where(np.isfinite(hits_te["nb_obs_v"]), hits_te["nb_obs_v"], 0.0).astype(np.float64), ord_te, axis=1)
    cu, cv = apply_wind_eq69(
        pu_te, pv_te,
        np.sum(w_s_te * nb_uo_te, axis=1),
        np.sum(w_s_te * nb_vo_te, axis=1),
        np.sum(w_s_te * np.hypot(nb_uo_te, nb_vo_te), axis=1),
        act_te,
        np.asarray(stage3_params["theta_eq69"], dtype=np.float64),
    )
    return {"pred_u": cu, "pred_v": cv, "base_u": pu_te, "base_v": pv_te, "active": act_te}
