"""End-to-end Geo-RAC pipeline and Table 4 ablation ladder runner."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from georac.config import GeoRACConfig, ScalarCorrectionParams
from georac.corrector import (
    apply_scalar_correction,
    apply_wind_correction,
    calibrate_scalar_params_on_archive,
    select_neighbors,
)
from georac.metrics import compute_rmse, relative_improvement_pct
from georac.ontology import StationOntology
from georac.ranker import CandidateRanker, RankerFitReport, build_candidate_features
from georac.retrieval import LocalAnalogRetriever


@dataclass
class PredictionOutput:
    """Structured predictions plus case-level analog evidence for traceability."""

    predictions: pd.DataFrame
    selected_analogs: pd.DataFrame
    metrics: dict[str, float]


class GeoRACPipeline:
    """Unified Geo-RAC training and inference pipeline (zero test-set leakage).

    All normalization statistics, ranking models, and correction parameters are
    fitted exclusively on the historical archive and frozen prior to inference.
    """

    def __init__(self, variable: str, config: GeoRACConfig | None = None) -> None:
        if variable not in {"t2m", "msl", "wind"}:
            raise ValueError(f"Unsupported variable '{variable}'. Expected 't2m', 'msl', or 'wind'.")
        self.variable = variable
        self.config = config or GeoRACConfig()
        self.retriever = LocalAnalogRetriever(variable, self.config.retrieval, self.config.tiers)
        self.ranker = CandidateRanker(variable, self.config.ranker)
        self.ontology: StationOntology | None = None
        self.scalar_params: ScalarCorrectionParams = self.config.scalar_params.get(
            variable, ScalarCorrectionParams(alpha=1.0, beta=0.0)
        )
        self.fit_report: RankerFitReport | None = None
        self._is_fitted = False

    def fit(
        self,
        history_df: pd.DataFrame,
        ontology: StationOntology,
        *,
        protocol: str = "cold_start",
        calibrate_scalar_on_archive: bool = False,
        max_train_queries: int | None = None,
        max_tier: int = 4,
        enable_hard_filter: bool = True,
        enable_soft_ranking: bool = True,
        enable_national_fallback: bool = True,
    ) -> RankerFitReport | None:
        """Index historical archive, fit ontology normalization, and train frozen ranker.

        - In `cold_start`, archive queries retrieve cross-station analogs (`station_id != query`).
        - In `warm_start`, archive is split chronologically in half; the later half queries the
          strictly earlier half at the same station so no future leakage occurs.
        """
        hist = history_df.reset_index(drop=True).copy()
        hist["station_id"] = hist["station_id"].astype(str)
        hist["valid_time"] = pd.to_datetime(hist["valid_time"], utc=True)

        self.ontology = ontology
        self.ontology.fit_archive_normalization(hist["station_id"].unique())
        self.retriever.index_archive(hist)

        if not self.config.ranker.enabled:
            self._is_fitted = True
            return None

        rng = np.random.default_rng(self.config.ranker.random_state)
        if protocol == "warm_start":
            split_time = hist["valid_time"].quantile(0.5)
            train_queries = hist.loc[hist["valid_time"] >= split_time].reset_index(drop=True)
            max_valid_time = split_time
            exclude_self = False
        elif protocol == "cold_start":
            train_queries = hist
            max_valid_time = None
            exclude_self = True
        else:
            raise ValueError(f"Unknown protocol '{protocol}'.")

        if max_train_queries is not None and len(train_queries) > max_train_queries:
            sample_idx = np.sort(rng.choice(len(train_queries), size=max_train_queries, replace=False))
            train_queries = train_queries.iloc[sample_idx].reset_index(drop=True)

        train_pool = self.retriever.retrieve(
            train_queries,
            self.ontology,
            protocol=protocol,
            max_tier=max_tier,
            enable_hard_filter=enable_hard_filter,
            enable_soft_ranking=enable_soft_ranking,
            enable_national_fallback=enable_national_fallback,
            exclude_same_station=exclude_self,
            max_valid_time=max_valid_time,
        )
        train_feats = build_candidate_features(train_pool, self.ontology, self.variable)
        self.fit_report = self.ranker.fit(train_feats)

        # Optional archive-only H3-B calibration (never touches evaluation queries)
        if calibrate_scalar_on_archive and self.variable in {"t2m", "msl"} and not train_feats.empty:
            train_feats["score"] = self.ranker.score(train_feats, mode="ltr")
            sel = select_neighbors(train_feats, self.config.selection)
            mean_res = np.full(len(train_queries), np.nan, dtype=np.float64)
            for qi, grp in sel.groupby("query_idx", sort=False):
                mean_res[int(qi)] = float(grp["nb_residual"].mean())
            self.scalar_params = calibrate_scalar_params_on_archive(
                train_queries[f"obs_{self.variable}"].to_numpy(dtype=np.float64),
                train_queries[f"pred_{self.variable}"].to_numpy(dtype=np.float64),
                mean_res,
            )

        self._is_fitted = True
        return self.fit_report

    def predict(
        self,
        query_df: pd.DataFrame,
        *,
        protocol: str = "cold_start",
        score_mode: str | None = None,
        max_tier: int = 4,
        enable_hard_filter: bool = True,
        enable_soft_ranking: bool = True,
        enable_national_fallback: bool = True,
        adaptive_selection: bool | None = None,
    ) -> PredictionOutput:
        """Run retrieval, reranking, adaptive selection, and variable-specific correction."""
        if not self._is_fitted or self.ontology is None:
            raise RuntimeError("Pipeline must call fit() before predict().")

        qdf = query_df.reset_index(drop=True).copy()
        qdf["station_id"] = qdf["station_id"].astype(str)

        pool = self.retriever.retrieve(
            qdf,
            self.ontology,
            protocol=protocol,
            max_tier=max_tier,
            enable_hard_filter=enable_hard_filter,
            enable_soft_ranking=enable_soft_ranking,
            enable_national_fallback=enable_national_fallback,
            exclude_same_station=(protocol == "cold_start"),
        )
        feats = build_candidate_features(pool, self.ontology, self.variable)

        effective_mode = score_mode or ("ltr" if self.config.ranker.enabled else "distance")
        if not feats.empty:
            feats["score"] = self.ranker.score(
                feats,
                mode=effective_mode,
                soft_lambda=self.config.tiers.soft_ranking_lambda,
            )

        sel_cfg = self.config.selection
        if adaptive_selection is not None:
            sel_cfg = replace(sel_cfg, adaptive=adaptive_selection)
        selected = select_neighbors(feats, sel_cfg)

        out = pd.DataFrame(
            {
                "query_idx": np.arange(len(qdf), dtype=np.int64),
                "station_id": qdf["station_id"].to_numpy(),
                "valid_time": qdf["valid_time"].to_numpy(),
            }
        )
        metrics: dict[str, float] = {}

        if self.variable in {"t2m", "msl"}:
            corrected, n_sel = apply_scalar_correction(qdf, selected, self.variable, self.scalar_params, sel_cfg)
            out[f"pred_{self.variable}"] = qdf[f"pred_{self.variable}"].to_numpy(dtype=np.float64)
            out[f"corr_{self.variable}"] = corrected
            out["n_neighbors"] = n_sel
            if f"obs_{self.variable}" in qdf.columns:
                obs = qdf[f"obs_{self.variable}"].to_numpy(dtype=np.float64)
                out[f"obs_{self.variable}"] = obs
                base_rmse = compute_rmse(obs, out[f"pred_{self.variable}"].to_numpy())
                corr_rmse = compute_rmse(obs, corrected)
                metrics = {
                    f"{self.variable}_baseline_rmse": base_rmse,
                    f"{self.variable}_georac_rmse": corr_rmse,
                    f"{self.variable}_improve_pct": relative_improvement_pct(base_rmse, corr_rmse),
                }
        else:
            u_cor, v_cor, n_sel = apply_wind_correction(qdf, selected, self.config.wind_params, sel_cfg)
            out["pred_u10"] = qdf["pred_u10"].to_numpy(dtype=np.float64)
            out["pred_v10"] = qdf["pred_v10"].to_numpy(dtype=np.float64)
            out["corr_u10"] = u_cor
            out["corr_v10"] = v_cor
            out["n_neighbors"] = n_sel
            if "obs_u10" in qdf.columns and "obs_v10" in qdf.columns:
                obs_u = qdf["obs_u10"].to_numpy(dtype=np.float64)
                obs_v = qdf["obs_v10"].to_numpy(dtype=np.float64)
                out["obs_u10"] = obs_u
                out["obs_v10"] = obs_v
                u_base = compute_rmse(obs_u, out["pred_u10"].to_numpy())
                u_corr = compute_rmse(obs_u, u_cor)
                v_base = compute_rmse(obs_v, out["pred_v10"].to_numpy())
                v_corr = compute_rmse(obs_v, v_cor)
                metrics = {
                    "u10_baseline_rmse": u_base,
                    "u10_georac_rmse": u_corr,
                    "u10_improve_pct": relative_improvement_pct(u_base, u_corr),
                    "v10_baseline_rmse": v_base,
                    "v10_georac_rmse": v_corr,
                    "v10_improve_pct": relative_improvement_pct(v_base, v_corr),
                }

        return PredictionOutput(predictions=out, selected_analogs=selected, metrics=metrics)


ABLATION_LAYERS: list[dict[str, Any]] = [
    {"id": "L1", "name": "Cross-AnEn (flat)", "max_tier": 0, "hard": False, "soft": False, "fallback": False, "score": "distance", "adaptive": False},
    {"id": "L2", "name": "+ Hard ontology", "max_tier": 2, "hard": True, "soft": False, "fallback": False, "score": "distance", "adaptive": False},
    {"id": "L3", "name": "+ Soft ontology ranking", "max_tier": 3, "hard": True, "soft": True, "fallback": False, "score": "soft_geo", "adaptive": False},
    {"id": "L4", "name": "+ National fallback", "max_tier": 4, "hard": True, "soft": True, "fallback": True, "score": "soft_geo", "adaptive": False},
    {"id": "L5", "name": "+ Geographic reranking", "max_tier": 4, "hard": True, "soft": True, "fallback": True, "score": "geo_blend", "adaptive": False},
    {"id": "L6", "name": "+ LTR ranker (fixed K)", "max_tier": 4, "hard": True, "soft": True, "fallback": True, "score": "ltr", "adaptive": False},
    {"id": "L7", "name": "Full Geo-RAC (adaptive K)", "max_tier": 4, "hard": True, "soft": True, "fallback": True, "score": "ltr", "adaptive": True},
]


def run_ablation_ladder(
    variable: str,
    history_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ontology: StationOntology,
    config: GeoRACConfig | None = None,
    *,
    calibrate_scalar_on_archive: bool = False,
) -> pd.DataFrame:
    """Run the L0-L7 cold-start component ablation ladder (Table 4)."""
    pipe = GeoRACPipeline(variable=variable, config=config)
    pipe.fit(
        history_df,
        ontology,
        protocol="cold_start",
        calibrate_scalar_on_archive=calibrate_scalar_on_archive,
    )

    rows: list[dict[str, Any]] = []
    # L0: Bilinear baseline
    if variable in {"t2m", "msl"}:
        l0_rmse = compute_rmse(test_df[f"obs_{variable}"].to_numpy(), test_df[f"pred_{variable}"].to_numpy())
        rows.append({"layer": "L0", "variant": "Bilinear", "rmse": l0_rmse, "improve_pct": 0.0, "avg_neighbors": 0.0})
    else:
        u0 = compute_rmse(test_df["obs_u10"].to_numpy(), test_df["pred_u10"].to_numpy())
        v0 = compute_rmse(test_df["obs_v10"].to_numpy(), test_df["pred_v10"].to_numpy())
        rows.append(
            {
                "layer": "L0",
                "variant": "Bilinear",
                "u10_rmse": u0,
                "u10_improve_pct": 0.0,
                "v10_rmse": v0,
                "v10_improve_pct": 0.0,
                "avg_neighbors": 0.0,
            }
        )

    for spec in ABLATION_LAYERS:
        res = pipe.predict(
            test_df,
            protocol="cold_start",
            score_mode=spec["score"],
            max_tier=spec["max_tier"],
            enable_hard_filter=spec["hard"],
            enable_soft_ranking=spec["soft"],
            enable_national_fallback=spec["fallback"],
            adaptive_selection=spec["adaptive"],
        )
        avg_k = float(res.predictions["n_neighbors"].mean())
        if variable in {"t2m", "msl"}:
            rows.append(
                {
                    "layer": spec["id"],
                    "variant": spec["name"],
                    "rmse": res.metrics[f"{variable}_georac_rmse"],
                    "improve_pct": res.metrics[f"{variable}_improve_pct"],
                    "avg_neighbors": avg_k,
                }
            )
        else:
            rows.append(
                {
                    "layer": spec["id"],
                    "variant": spec["name"],
                    "u10_rmse": res.metrics["u10_georac_rmse"],
                    "u10_improve_pct": res.metrics["u10_improve_pct"],
                    "v10_rmse": res.metrics["v10_georac_rmse"],
                    "v10_improve_pct": res.metrics["v10_improve_pct"],
                    "avg_neighbors": avg_k,
                }
            )

    return pd.DataFrame(rows)
