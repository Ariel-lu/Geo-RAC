"""Unit tests verifying Geo-RAC core retrieval, leakage guards (B1/B2), Eqs. 5-9, and fallbacks."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from georac.backends.numpy_backend import ExactNumpyBackend
from georac.correction import (
    adaptive_neighbor_weights,
    apply_wind_eq69,
    predict_scalar_eq5,
    predict_wind_eq69,
)
from georac.retrieval import (
    SEVEN_DAYS_S,
    TWO_WEEKS_S,
    build_four_tier_pools,
    extract_retrieval_vectors,
    to_utc_seconds,
)


def _mock_station_arrays() -> tuple[list[str], dict[str, int], dict[str, np.ndarray]]:
    sids = ["Q", "H_T1", "H_T2_HARD", "H_T3_SOFT", "H_T4_NAT", "H_FAR_DIFF"]
    sid_to_idx = {s: i for i, s in enumerate(sids)}
    st_arr = {
        "lat": np.array([30.0, 30.5, 33.0, 33.0, 40.0, 42.0], dtype=np.float32),
        "lon": np.array([104.0, 104.0, 104.0, 104.0, 104.0, 104.0], dtype=np.float32),
        "elev": np.array([500.0, 510.0, 800.0, 1500.0, 600.0, 600.0], dtype=np.float32),
        "rix500": np.array([0.1, 0.1, 0.2, 0.8, 0.1, 0.1], dtype=np.float32),
        "rix5k": np.array([0.1, 0.1, 0.2, 0.8, 0.1, 0.1], dtype=np.float32),
        "rix10k": np.array([0.1, 0.1, 0.2, 0.8, 0.1, 0.1], dtype=np.float32),
        "tpi5k": np.zeros(6, dtype=np.float32),
        "z0": np.full(6, 0.1, dtype=np.float32),
        "slope_std": np.zeros(6, dtype=np.float32),
        "water": np.array([0.1, 0.1, 0.2, 0.8, 0.1, 0.1], dtype=np.float32),
        "sigma_h": np.zeros(6, dtype=np.float32),
        "elev_std": np.zeros(6, dtype=np.float32),
        "aspect": np.array([0.0, 90.0, 180.0, np.nan, 0.0, 45.0], dtype=np.float32),
        "highland": np.zeros(6, dtype=np.float32),
        "terrain": np.array([1, 1, 1, 1, 1, 2], dtype=np.int32),
        "surface": np.ones(6, dtype=np.int32),
        "urban": np.ones(6, dtype=np.int32),
    }
    return sids, sid_to_idx, st_arr


def test_four_tier_cascade_and_self_exclusion() -> None:
    sids, sid_to_idx, st_arr = _mock_station_arrays()

    p1, c1 = build_four_tier_pools(["Q"], sids, sid_to_idx, st_arr, exclude_self=True)
    assert p1["Q"] == ["H_T1"] and c1["tier1_station_count"] == 1

    p2, c2 = build_four_tier_pools(["Q"], ["Q", "H_T2_HARD", "H_T3_SOFT", "H_T4_NAT"], sid_to_idx, st_arr, exclude_self=True)
    assert p2["Q"] == ["H_T2_HARD"] and c2["tier2_station_count"] == 1

    p3, c3 = build_four_tier_pools(["Q"], ["Q", "H_T3_SOFT", "H_T4_NAT"], sid_to_idx, st_arr, exclude_self=True)
    assert p3["Q"] == ["H_T3_SOFT"] and c3["tier3_station_count"] == 1

    p4, c4 = build_four_tier_pools(["Q"], ["Q", "H_T4_NAT", "H_FAR_DIFF"], sid_to_idx, st_arr, exclude_self=True)
    assert p4["Q"] == ["H_T4_NAT"] and c4["tier4_station_count"] == 1

    p5, c5 = build_four_tier_pools(["Q"], ["Q", "H_FAR_DIFF"], sid_to_idx, st_arr, exclude_self=True)
    assert p5["Q"] == [] and c5["fallback_station_count"] == 1


def test_adaptive_weights_min_k_one() -> None:
    s = np.array([[0.1, 5.0, 6.0, 7.0]], dtype=np.float64)
    d = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float64)
    fin = np.ones_like(s, dtype=bool)
    w, act = adaptive_neighbor_weights(
        s, d, fin, np.array([0.1]), np.array([5.4]), rel_margin=0.01, max_k=4, idw_power=0.0
    )
    assert bool(act[0]) is True
    assert (w[0] > 0).sum() == 1 and pytest.approx(w[0, 0]) == 1.0


def test_wind_eq69_preserves_orthogonal_forecast_axis() -> None:
    pu, pv = np.array([3.0]), np.array([0.0])
    wu, wv = np.array([0.0]), np.array([4.0])
    wspd = np.array([4.0])
    act = np.array([True])
    theta = np.array([0.5, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    cu, cv = apply_wind_eq69(pu, pv, wu, wv, wspd, act, theta)
    assert np.allclose(cu, 0.0, atol=1e-6)
    assert np.allclose(cv, 4.0, atol=1e-6)


def test_wind_eval_refuses_test_stat_estimation_and_is_batch_invariant(tmp_path: Path) -> None:
    """Regression test for B1: never estimate wind normalization stats on test inputs."""
    h_pre = tmp_path / "h_pre.parquet"
    h_raw = tmp_path / "h_raw.parquet"
    q_a = tmp_path / "q_a.parquet"
    q_b = tmp_path / "q_b.parquet"

    pd.DataFrame({"joint_vec_wind_t2m_9x9": [[1.0] * 243]}).to_parquet(h_pre)
    pd.DataFrame({f"patch_{c}_9x9": [[1.0] * 81, [5.0] * 81] for c in ("u10", "v10", "t2m")}).to_parquet(h_raw)
    pd.DataFrame({f"patch_{c}_9x9": [[1.0] * 81, [2.0] * 81] for c in ("u10", "v10", "t2m")}).to_parquet(q_a)
    pd.DataFrame({f"patch_{c}_9x9": [[1.0] * 81, [9.0] * 81] for c in ("u10", "v10", "t2m")}).to_parquet(q_b)

    # Precomputed history + raw test must raise ValueError at eval time
    _, pre_stats, pre_mode = extract_retrieval_vectors(h_pre, "wind", allow_fit_stats=True)
    assert pre_stats is None and pre_mode == "precomputed"
    with pytest.raises(ValueError):
        extract_retrieval_vectors(q_a, "wind", pre_stats, allow_fit_stats=False, expected_wind_mode=pre_mode)

    # Raw history + frozen stats -> first test sample must be strictly invariant to other test samples
    _, raw_stats, raw_mode = extract_retrieval_vectors(h_raw, "wind", allow_fit_stats=True)
    assert raw_stats is not None and raw_mode == "raw_patches"
    va, _, _ = extract_retrieval_vectors(q_a, "wind", raw_stats, allow_fit_stats=False, expected_wind_mode=raw_mode)
    vb, _, _ = extract_retrieval_vectors(q_b, "wind", raw_stats, allow_fit_stats=False, expected_wind_mode=raw_mode)
    assert np.allclose(va[0], vb[0], atol=1e-7)


def test_timestamp_ns_us_parity_and_7day_boundary() -> None:
    """Regression test for B2: ns and us timestamps yield identical UTC seconds & 7-day exclusion."""
    base = pd.Timestamp("2025-05-01T00:00:00Z")
    times = [
        base,
        base + pd.Timedelta(seconds=SEVEN_DAYS_S),       # exactly 7 days -> excluded
        base + pd.Timedelta(seconds=SEVEN_DAYS_S + 1),   # 7 days + 1s -> kept
        base + pd.Timedelta(seconds=TWO_WEEKS_S),        # exactly 14 days -> block 1
    ]
    s_ns = pd.Series(pd.DatetimeIndex(times).as_unit("ns"))
    s_us = pd.Series(pd.DatetimeIndex(times).as_unit("us"))
    sec_ns = to_utc_seconds(s_ns)
    sec_us = to_utc_seconds(s_us)
    assert np.array_equal(sec_ns, sec_us)
    assert int(sec_us[3] - sec_us[0]) == TWO_WEEKS_S

    vecs = np.zeros((4, 8), dtype=np.float32)
    backend = ExactNumpyBackend(vecs, sec_us, {"S0": np.arange(4, dtype=np.int64)})
    _, rows = backend.search_station_pool(vecs[:1], sec_us[:1], ["S0"], top_k=4, exclude_window_s=SEVEN_DAYS_S)
    valid_rows = sorted(int(r) for r in rows[0] if r >= 0)
    assert valid_rows == [2, 3]


def test_empty_pool_fallback_returns_raw_forecast() -> None:
    df_s = pd.DataFrame({"pred_t2m": [288.5, 291.0]})
    hits_s = {"dist": np.full((2, 4), np.nan, dtype=np.float32), "nb_bias": np.full((2, 4), np.nan, dtype=np.float32)}
    scores = np.full((2, 4), np.inf, dtype=np.float32)
    out_s = predict_scalar_eq5(
        stage3_params={"rel_margin": 1.0, "max_k": 4, "alpha": 1.0, "beta": 0.5},
        df_te_blind=df_s, hits_te=hits_s, test_2d=scores, var="t2m",
    )
    assert np.allclose(out_s["pred"], out_s["base"]) and not out_s["active"].any()

    df_w = pd.DataFrame({"pred_u10": [2.0], "pred_v10": [-1.5]})
    hits_w = {
        "dist": np.full((1, 4), np.nan, dtype=np.float32),
        "nb_obs_u": np.full((1, 4), np.nan, dtype=np.float32),
        "nb_obs_v": np.full((1, 4), np.nan, dtype=np.float32),
    }
    out_w = predict_wind_eq69(
        stage3_params={"rel_margin": 1.0, "max_k": 4, "idw_power": 1.0, "theta_eq69": [0.5, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.5]},
        df_te_blind=df_w, hits_te=hits_w, test_2d=np.full((1, 4), np.inf, dtype=np.float32),
    )
    assert np.allclose(out_w["pred_u"], out_w["base_u"]) and np.allclose(out_w["pred_v"], out_w["base_v"])
