"""Evaluation metrics and station-blocked bootstrap confidence intervals (Appendix F)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute root mean squared error over finite pairs."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(mask):
        return float("nan")
    return float(np.sqrt(np.mean((yt[mask] - yp[mask]) ** 2)))


def relative_improvement_pct(baseline_rmse: float, corrected_rmse: float) -> float:
    """Return positive percentage RMSE reduction relative to baseline."""
    if not np.isfinite(baseline_rmse) or baseline_rmse <= 0:
        return float("nan")
    return float((baseline_rmse - corrected_rmse) / baseline_rmse * 100.0)


@dataclass(frozen=True)
class BootstrapSummary:
    """Station-blocked 95% bootstrap confidence interval summary (Appendix F)."""

    baseline_rmse: float
    corrected_rmse: float
    delta_rmse: float
    baseline_ci: tuple[float, float]
    corrected_ci: tuple[float, float]
    paired_delta_ci: tuple[float, float]
    n_stations: int
    n_resamples: int


def station_blocked_bootstrap(
    station_ids: np.ndarray,
    y_true: np.ndarray,
    y_baseline: np.ndarray,
    y_corrected: np.ndarray,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> BootstrapSummary:
    """Draw station-blocked bootstrap resamples with replacement (Appendix F)."""
    sids = np.asarray(station_ids).astype(str)
    yt = np.asarray(y_true, dtype=np.float64)
    yb = np.asarray(y_baseline, dtype=np.float64)
    yc = np.asarray(y_corrected, dtype=np.float64)

    mask = np.isfinite(yt) & np.isfinite(yb) & np.isfinite(yc)
    sids, yt, yb, yc = sids[mask], yt[mask], yb[mask], yc[mask]

    uniq_stations, inv = np.unique(sids, return_inverse=True)
    n_st = len(uniq_stations)
    sq_base = (yt - yb) ** 2
    sq_corr = (yt - yc) ** 2

    sse_base = np.bincount(inv, weights=sq_base, minlength=n_st)
    sse_corr = np.bincount(inv, weights=sq_corr, minlength=n_st)
    counts = np.bincount(inv, minlength=n_st).astype(np.float64)

    rng = np.random.default_rng(seed)
    boot_base = np.empty(n_resamples, dtype=np.float64)
    boot_corr = np.empty(n_resamples, dtype=np.float64)
    boot_delta = np.empty(n_resamples, dtype=np.float64)

    for b in range(n_resamples):
        drawn = rng.integers(0, n_st, size=n_st)
        mult = np.bincount(drawn, minlength=n_st).astype(np.float64)
        total_n = float(np.sum(mult * counts))
        rb = float(np.sqrt(np.sum(mult * sse_base) / total_n))
        rc = float(np.sqrt(np.sum(mult * sse_corr) / total_n))
        boot_base[b] = rb
        boot_corr[b] = rc
        boot_delta[b] = rb - rc

    base_rmse = compute_rmse(yt, yb)
    corr_rmse = compute_rmse(yt, yc)
    return BootstrapSummary(
        baseline_rmse=base_rmse,
        corrected_rmse=corr_rmse,
        delta_rmse=base_rmse - corr_rmse,
        baseline_ci=(float(np.percentile(boot_base, 2.5)), float(np.percentile(boot_base, 97.5))),
        corrected_ci=(float(np.percentile(boot_corr, 2.5)), float(np.percentile(boot_corr, 97.5))),
        paired_delta_ci=(float(np.percentile(boot_delta, 2.5)), float(np.percentile(boot_delta, 97.5))),
        n_stations=n_st,
        n_resamples=n_resamples,
    )
