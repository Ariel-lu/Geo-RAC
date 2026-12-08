"""Configuration dataclasses and YAML loader for Geo-RAC."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class TierConfig:
    """Four-tier geographic candidate retrieval thresholds (Section 3.3, Table 1)."""

    tier1_radius_km: float = 150.0
    tier2_radius_km: float = 500.0
    tier3_radius_km: float = 500.0
    national_radius_km: float = 3000.0
    cascade_mode: str = "first_non_empty"  # "first_non_empty" | "progressive_union"
    min_pool_stations: int = 20
    # Hard ontology filter rules (Table 13)
    max_elev_diff_m: float = 500.0
    max_rix_diff: float = 0.3
    max_water_diff: float = 0.4
    require_terrain_match: bool = True
    # Tier 4 national fallback elevation cap
    fallback_max_elev_diff_m: float = 1000.0
    # Soft geographic ranking weights
    soft_weights: dict[str, float] = field(
        default_factory=lambda: {
            "elev": 0.4,
            "roughness": 0.3,
            "water_frac": 0.2,
            "terrain_class": 0.1,
        }
    )
    soft_ranking_lambda: float = 0.3


@dataclass
class RetrievalConfig:
    """Local analog vector retrieval configuration (Section 3.2, Appendix C.3)."""

    patch_size: int = 9
    fetch_k: int = 50
    month_tolerance: int | None = 2


@dataclass
class RankerConfig:
    """Pointwise LightGBM reranker hyperparameters (Section 3.4)."""

    enabled: bool = True
    target_mode: str = "observation_similarity"  # "observation_similarity" | "residual_similarity"
    n_folds: int = 5
    n_estimators: int = 100
    learning_rate: float = 0.05
    max_depth: int = 5
    num_leaves: int = 31
    min_child_samples: int = 30
    random_state: int = 42
    # Analytic scoring weights for ablation layers without LTR
    analytic_patch_weight: float = 0.5
    analytic_geo_weight: float = 0.3
    analytic_aspect_weight: float = 0.2


@dataclass
class SelectionConfig:
    """Adaptive neighbor selection configuration (Section 3.5)."""

    adaptive: bool = True
    score_margin: float = 1.0
    min_neighbors: int = 1
    max_neighbors: int = 15
    weighting: str = "idw"  # "idw" | "uniform"


@dataclass
class ScalarCorrectionParams:
    """Frozen H3-B affine residual correction parameters (Eq. 5)."""

    alpha: float = 1.0
    beta: float = 0.0


@dataclass
class WindCorrectionParams:
    """Frozen two-stage direction-aware wind correction parameters (Appendix D)."""

    dir_blend_gamma: float = 0.97
    along_alpha: float = 0.74
    along_beta: float = 1.5
    cross_alpha: float = 0.44
    cross_beta: float = 0.5
    speed_prior_alpha: float = 1.4
    speed_prior_beta: float = -1.0
    fusion_lambda: float = 0.5


@dataclass
class GeoRACConfig:
    """Top-level configuration container for Geo-RAC."""

    tiers: TierConfig = field(default_factory=TierConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    ranker: RankerConfig = field(default_factory=RankerConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    scalar_params: dict[str, ScalarCorrectionParams] = field(
        default_factory=lambda: {
            "t2m": ScalarCorrectionParams(alpha=1.0, beta=0.3),
            "msl": ScalarCorrectionParams(alpha=1.0, beta=-60.0),
        }
    )
    wind_params: WindCorrectionParams = field(default_factory=WindCorrectionParams)


def _merge_dataclass(instance: Any, overrides: dict[str, Any] | None) -> None:
    if not overrides:
        return
    for key, value in overrides.items():
        if hasattr(instance, key):
            setattr(instance, key, value)


def load_config(path: str | Path | None = None) -> GeoRACConfig:
    """Load GeoRACConfig from a YAML file, falling back to paper defaults."""
    cfg = GeoRACConfig()
    if path is None:
        return cfg

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    _merge_dataclass(cfg.tiers, raw.get("tiers"))
    _merge_dataclass(cfg.retrieval, raw.get("retrieval"))
    _merge_dataclass(cfg.ranker, raw.get("ranker"))
    _merge_dataclass(cfg.selection, raw.get("selection"))
    _merge_dataclass(cfg.wind_params, raw.get("wind_params"))

    scalar_raw = raw.get("scalar_params") or {}
    for var_name, params in scalar_raw.items():
        if isinstance(params, dict):
            cfg.scalar_params[var_name] = ScalarCorrectionParams(
                alpha=float(params.get("alpha", 1.0)),
                beta=float(params.get("beta", 0.0)),
            )
    return cfg
