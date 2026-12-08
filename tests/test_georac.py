"""Unit and integration tests for the Geo-RAC academic reference implementation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from georac.config import GeoRACConfig, ScalarCorrectionParams, SelectionConfig, TierConfig
from georac.corrector import apply_scalar_correction, select_neighbors
from georac.metrics import compute_rmse, station_blocked_bootstrap
from georac.ontology import StationOntology
from georac.pipeline import GeoRACPipeline, run_ablation_ladder
from scripts.generate_synthetic_data import generate_synthetic_benchmark


def test_four_tier_cascade_respects_disjoint_and_fallback() -> None:
    ontology, history_df, _, cold_df = generate_synthetic_benchmark(
        n_archive_stations=20,
        n_cold_stations=10,
        n_history_steps=10,
        n_test_steps=4,
        seed=7,
    )
    arch_sids = sorted(history_df["station_id"].unique().tolist())
    ontology.fit_archive_normalization(arch_sids)
    tier_cfg = TierConfig(cascade_mode="first_non_empty")

    for q_sid in cold_df["station_id"].unique():
        res = ontology.select_tier_candidates(q_sid, arch_sids, tier_cfg, exclude_self=True)
        assert q_sid not in res.station_ids
        assert res.selected_tier in {1, 2, 3, 4}
        assert len(res.station_ids) >= 1


def test_adaptive_neighbor_selection_and_h3b_scalar() -> None:
    scored = pd.DataFrame(
        {
            "query_idx": [0, 0, 0, 0],
            "score": [0.2, 0.5, 1.1, 2.5],
            "l2_dist": [1.0, 1.0, 1.0, 1.0],
            "nb_residual": [2.0, 4.0, 6.0, 10.0],
        }
    )
    sel = select_neighbors(scored, SelectionConfig(adaptive=True, score_margin=1.0, min_neighbors=1, max_neighbors=15))
    assert len(sel) == 3  # scores 0.2, 0.5, 1.1 are within 0.2 + 1.0 = 1.2

    qdf = pd.DataFrame({"pred_t2m": [290.0]})
    corr, counts = apply_scalar_correction(
        qdf,
        sel,
        "t2m",
        ScalarCorrectionParams(alpha=1.0, beta=0.3),
        SelectionConfig(weighting="uniform"),
    )
    assert counts[0] == 3
    assert np.isclose(corr[0], 290.0 + 4.0 + 0.3)


def test_end_to_end_warm_cold_and_ablation_without_test_leakage() -> None:
    ontology, history_df, warm_df, cold_df = generate_synthetic_benchmark(
        n_archive_stations=36,
        n_cold_stations=24,
        n_history_steps=24,
        n_test_steps=10,
        seed=42,
    )
    cfg = GeoRACConfig()
    cfg.ranker.n_estimators = 40

    # Cold-start scalar T2M improves over raw bilinear forecast
    pipe = GeoRACPipeline("t2m", config=cfg)
    report = pipe.fit(history_df, ontology, protocol="cold_start", calibrate_scalar_on_archive=True)
    assert report is not None and np.isfinite(report.oof_rmse)

    # Confirm test observations are NOT required during predict()
    cold_no_obs = cold_df.drop(columns=["obs_t2m", "obs_msl", "obs_u10", "obs_v10"])
    pred_no_obs = pipe.predict(cold_no_obs, protocol="cold_start")
    pred_with_obs = pipe.predict(cold_df, protocol="cold_start")
    assert np.allclose(
        pred_no_obs.predictions["corr_t2m"].to_numpy(),
        pred_with_obs.predictions["corr_t2m"].to_numpy(),
    )
    assert pred_with_obs.metrics["t2m_georac_rmse"] < pred_with_obs.metrics["t2m_baseline_rmse"]

    # Confirm cold-start wind runs end-to-end and returns valid finite vectors
    wind_pipe = GeoRACPipeline("wind", config=cfg)
    wind_pipe.fit(history_df, ontology, protocol="cold_start")
    wind_res = wind_pipe.predict(cold_df, protocol="cold_start")
    assert np.all(np.isfinite(wind_res.predictions["corr_u10"].to_numpy()))
    assert np.all(np.isfinite(wind_res.predictions["corr_v10"].to_numpy()))

    # Confirm ablation ladder returns all L0..L7 rows
    ladder = run_ablation_ladder("t2m", history_df, cold_df, ontology, config=cfg, calibrate_scalar_on_archive=True)
    assert list(ladder["layer"]) == ["L0", "L1", "L2", "L3", "L4", "L5", "L6", "L7"]

    # Confirm station-blocked bootstrap CI produces ordered bounds
    boot = station_blocked_bootstrap(
        pred_with_obs.predictions["station_id"].to_numpy(),
        pred_with_obs.predictions["obs_t2m"].to_numpy(),
        pred_with_obs.predictions["pred_t2m"].to_numpy(),
        pred_with_obs.predictions["corr_t2m"].to_numpy(),
        n_resamples=100,
        seed=42,
    )
    assert boot.baseline_ci[0] <= boot.baseline_ci[1]
    assert boot.corrected_ci[0] <= boot.corrected_ci[1]
    assert compute_rmse(pred_with_obs.predictions["obs_t2m"], pred_with_obs.predictions["corr_t2m"]) == boot.corrected_rmse
