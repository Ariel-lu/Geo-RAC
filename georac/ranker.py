"""Learned cross-station compatibility reranker (Section 3.4).

Implements the standard single-model pointwise LightGBM regressor trained via
5-fold grouped cross-validation on the historical archive using the
observation-difference proxy l_{q,i} = |y_q - y_i| (Eq. 4), as well as analytic
scoring modes for ablation layers L1-L5.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from georac.config import RankerConfig
from georac.ontology import StationOntology

SCALAR_RANKER_FEATURES = [
    "l2_dist",
    "norm_l2_dist",
    "nb_residual",
    "query_pred",
    "month_sin",
    "month_cos",
    "month_diff",
    "geo_dist_km",
    "soft_geo_dist",
    "delta_elev",
    "abs_delta_elev",
    "delta_rix5km",
    "delta_z0",
    "delta_f_water",
    "terrain_match",
    "surface_match",
]

WIND_RANKER_FEATURES = [
    "l2_dist",
    "norm_l2_dist",
    "nb_residual_u10",
    "nb_residual_v10",
    "query_pred_speed",
    "nb_pred_speed",
    "nb_obs_speed",
    "speed_diff_pred",
    "dir_cos_alignment",
    "month_sin",
    "month_cos",
    "month_diff",
    "geo_dist_km",
    "soft_geo_dist",
    "delta_elev",
    "abs_delta_elev",
    "delta_rix5km",
    "delta_z0",
    "delta_f_water",
    "terrain_match",
    "surface_match",
]


def build_candidate_features(
    pool_df: pd.DataFrame,
    ontology: StationOntology,
    variable: str,
) -> pd.DataFrame:
    """Attach meteorological and geographic ontology features to candidate pairs."""
    if pool_df.empty:
        return pool_df.copy()

    df = pool_df.copy()
    ont = ontology.df

    q_sids = df["query_station_id"].astype(str).to_numpy()
    nb_sids = df["nb_station_id"].astype(str).to_numpy()

    q_elev = ont.loc[q_sids, "elev"].to_numpy(dtype=np.float64)
    nb_elev = ont.loc[nb_sids, "elev"].to_numpy(dtype=np.float64)
    df["delta_elev"] = nb_elev - q_elev
    df["abs_delta_elev"] = np.abs(df["delta_elev"])

    df["delta_rix5km"] = np.abs(
        ont.loc[nb_sids, "rix5km"].to_numpy(dtype=np.float64)
        - ont.loc[q_sids, "rix5km"].to_numpy(dtype=np.float64)
    )
    df["delta_z0"] = np.abs(
        ont.loc[nb_sids, "z0"].to_numpy(dtype=np.float64)
        - ont.loc[q_sids, "z0"].to_numpy(dtype=np.float64)
    )
    df["delta_f_water"] = np.abs(
        ont.loc[nb_sids, "f_water"].to_numpy(dtype=np.float64)
        - ont.loc[q_sids, "f_water"].to_numpy(dtype=np.float64)
    )
    df["terrain_match"] = (
        ont.loc[nb_sids, "tau_ter"].to_numpy() == ont.loc[q_sids, "tau_ter"].to_numpy()
    ).astype(np.float64)
    df["surface_match"] = (
        ont.loc[nb_sids, "tau_sfc"].to_numpy() == ont.loc[q_sids, "tau_sfc"].to_numpy()
    ).astype(np.float64)

    q_m = df["query_month"].to_numpy(dtype=np.float64)
    nb_m = df["nb_month"].to_numpy(dtype=np.float64)
    df["month_sin"] = np.sin(2.0 * math.pi * q_m / 12.0)
    df["month_cos"] = np.cos(2.0 * math.pi * q_m / 12.0)
    raw_diff = np.abs(q_m - nb_m)
    df["month_diff"] = np.minimum(raw_diff, 12.0 - raw_diff)

    if variable == "wind":
        q_u = df["query_pred_u10"].to_numpy(dtype=np.float64)
        q_v = df["query_pred_v10"].to_numpy(dtype=np.float64)
        nb_pu = df["nb_pred_u10"].to_numpy(dtype=np.float64)
        nb_pv = df["nb_pred_v10"].to_numpy(dtype=np.float64)
        nb_ou = df["nb_obs_u10"].to_numpy(dtype=np.float64)
        nb_ov = df["nb_obs_v10"].to_numpy(dtype=np.float64)

        q_spd = np.hypot(q_u, q_v)
        nb_pspd = np.hypot(nb_pu, nb_pv)
        nb_ospd = np.hypot(nb_ou, nb_ov)
        denom = np.maximum(q_spd * nb_pspd, 1e-6)
        cos_align = np.clip((q_u * nb_pu + q_v * nb_pv) / denom, -1.0, 1.0)

        df["query_pred_speed"] = q_spd
        df["nb_pred_speed"] = nb_pspd
        df["nb_obs_speed"] = nb_ospd
        df["speed_diff_pred"] = np.abs(nb_pspd - q_spd)
        df["dir_cos_alignment"] = cos_align

    return df


def compute_ranking_target(df: pd.DataFrame, variable: str, target_mode: str) -> np.ndarray:
    """Compute pointwise ranking supervision label (Section 3.4 Eq. 4 & Appendix G.1)."""
    if variable in {"t2m", "msl"}:
        if target_mode == "observation_similarity":
            return np.abs(df["query_obs"].to_numpy(dtype=np.float64) - df["nb_obs"].to_numpy(dtype=np.float64))
        if target_mode == "residual_similarity":
            q_res = df["query_obs"].to_numpy(dtype=np.float64) - df["query_pred"].to_numpy(dtype=np.float64)
            return np.abs(q_res - df["nb_residual"].to_numpy(dtype=np.float64))
        raise ValueError(f"Unsupported target_mode: {target_mode}")

    if variable == "wind":
        if target_mode == "observation_similarity":
            du = df["query_obs_u10"].to_numpy(dtype=np.float64) - df["nb_obs_u10"].to_numpy(dtype=np.float64)
            dv = df["query_obs_v10"].to_numpy(dtype=np.float64) - df["nb_obs_v10"].to_numpy(dtype=np.float64)
            return np.hypot(du, dv)
        if target_mode == "residual_similarity":
            q_ru = df["query_obs_u10"].to_numpy(dtype=np.float64) - df["query_pred_u10"].to_numpy(dtype=np.float64)
            q_rv = df["query_obs_v10"].to_numpy(dtype=np.float64) - df["query_pred_v10"].to_numpy(dtype=np.float64)
            return np.hypot(
                q_ru - df["nb_residual_u10"].to_numpy(dtype=np.float64),
                q_rv - df["nb_residual_v10"].to_numpy(dtype=np.float64),
            )
        raise ValueError(f"Unsupported target_mode: {target_mode}")

    raise ValueError(f"Unsupported variable: {variable}")


@dataclass
class RankerFitReport:
    """Out-of-fold diagnostic summary from 5-fold grouped cross-validation."""

    n_rows: int
    n_queries: int
    oof_rmse: float
    feature_names: list[str]


class CandidateRanker:
    """Standard single-model pointwise LightGBM compatibility ranker."""

    def __init__(self, variable: str, cfg: RankerConfig) -> None:
        self.variable = variable
        self.cfg = cfg
        self.feature_names = list(WIND_RANKER_FEATURES if variable == "wind" else SCALAR_RANKER_FEATURES)
        self.model: lgb.LGBMRegressor | None = None
        self.fit_report: RankerFitReport | None = None

    def _make_estimator(self) -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(
            n_estimators=self.cfg.n_estimators,
            learning_rate=self.cfg.learning_rate,
            max_depth=self.cfg.max_depth,
            num_leaves=self.cfg.num_leaves,
            min_child_samples=self.cfg.min_child_samples,
            random_state=self.cfg.random_state,
            n_jobs=-1,
            verbose=-1,
        )

    def fit(self, train_feat_df: pd.DataFrame) -> RankerFitReport:
        """Fit grouped CV diagnostics and final frozen LightGBM model on archive data."""
        if train_feat_df.empty:
            raise ValueError("Cannot train CandidateRanker on an empty candidate pool.")

        X = train_feat_df[self.feature_names].fillna(0.0)
        y = compute_ranking_target(train_feat_df, self.variable, self.cfg.target_mode)
        groups = train_feat_df["query_idx"].to_numpy()

        n_unique_groups = int(len(np.unique(groups)))
        n_splits = min(self.cfg.n_folds, n_unique_groups)
        oof_preds = np.zeros(len(y), dtype=np.float64)

        if n_splits >= 2:
            gkf = GroupKFold(n_splits=n_splits)
            for tr_idx, va_idx in gkf.split(X, y, groups):
                fold_model = self._make_estimator()
                fold_model.fit(X.iloc[tr_idx], y[tr_idx])
                oof_preds[va_idx] = fold_model.predict(X.iloc[va_idx])
            oof_rmse = float(np.sqrt(np.mean((y - oof_preds) ** 2)))
        else:
            oof_rmse = float("nan")

        # Fit final frozen model on full historical archive training pool
        self.model = self._make_estimator()
        self.model.fit(X, y)

        self.fit_report = RankerFitReport(
            n_rows=int(len(train_feat_df)),
            n_queries=n_unique_groups,
            oof_rmse=oof_rmse,
            feature_names=list(self.feature_names),
        )
        return self.fit_report

    def score(
        self,
        feat_df: pd.DataFrame,
        *,
        mode: str = "ltr",
        soft_lambda: float = 0.3,
    ) -> np.ndarray:
        """Return lower-is-better candidate utility scores.

        Supported modes:
        - "ltr": frozen pointwise LightGBM prediction
        - "distance": normalized patch L2 distance (L1/L2/L4)
        - "soft_geo": patch distance + lambda * soft_geo_dist (L3)
        - "geo_blend": blended patch + geographic compatibility (L5)
        """
        if feat_df.empty:
            return np.empty(0, dtype=np.float64)

        if mode == "distance":
            return feat_df["norm_l2_dist"].to_numpy(dtype=np.float64)

        if mode == "soft_geo":
            return (
                feat_df["norm_l2_dist"].to_numpy(dtype=np.float64)
                + soft_lambda * feat_df["soft_geo_dist"].to_numpy(dtype=np.float64)
            )

        if mode == "geo_blend":
            w_p = self.cfg.analytic_patch_weight
            w_g = self.cfg.analytic_geo_weight
            w_a = self.cfg.analytic_aspect_weight
            base = (
                w_p * feat_df["norm_l2_dist"].to_numpy(dtype=np.float64)
                + w_g * feat_df["soft_geo_dist"].to_numpy(dtype=np.float64)
            )
            if self.variable == "wind" and "dir_cos_alignment" in feat_df.columns:
                dir_penalty = 0.5 * (1.0 - feat_df["dir_cos_alignment"].to_numpy(dtype=np.float64))
                return base + w_a * dir_penalty
            return base

        if mode == "ltr":
            if self.model is None:
                raise RuntimeError("CandidateRanker must be fitted before scoring in 'ltr' mode.")
            X = feat_df[self.feature_names].fillna(0.0)
            return self.model.predict(X).astype(np.float64)

        raise ValueError(f"Unsupported scoring mode '{mode}'.")
