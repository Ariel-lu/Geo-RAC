"""Unit tests verifying Geo-RAC paper fidelity, leakage guards, and end-to-end execution."""
from __future__ import annotations

import numpy as np
import pytest

from georac.correction import adaptive_neighbor_weights, apply_wind_eq69
from georac.retrieval import build_four_tier_pools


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
    # Forecast along +x (3, 0); neighbor along +y (0, 4).
    # With lam=0, a_par=1, b_par=0, a_perp=1, b_perp=0 -> output must recover exact neighbor (0, 4),
    # verifying d_hat was NOT overwritten by d* during Eq. 6 direction blending!
    pu, pv = np.array([3.0]), np.array([0.0])
    wu, wv = np.array([0.0]), np.array([4.0])
    wspd = np.array([4.0])
    act = np.array([True])
    theta = np.array([0.5, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    cu, cv = apply_wind_eq69(pu, pv, wu, wv, wspd, act, theta)
    assert np.allclose(cu, 0.0, atol=1e-6)
    assert np.allclose(cv, 4.0, atol=1e-6)
