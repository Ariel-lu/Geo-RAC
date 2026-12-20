"""Geo-RAC: Geography-Aware Retrieval-Augmented Correction for Zero-Shot Downscaling."""

from georac.ontology import load_terrain_ontology, build_station_arrays
from georac.retrieval import build_four_tier_pools, retrieve_candidates
from georac.reranker import fit_ltr_5fold, score_ltr_blind
from georac.correction import (
    adaptive_neighbor_weights,
    apply_wind_eq69,
    fit_scalar_eq5,
    predict_scalar_eq5,
    fit_wind_eq69,
    predict_wind_eq69,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "load_terrain_ontology",
    "build_station_arrays",
    "build_four_tier_pools",
    "retrieve_candidates",
    "fit_ltr_5fold",
    "score_ltr_blind",
    "adaptive_neighbor_weights",
    "apply_wind_eq69",
    "fit_scalar_eq5",
    "predict_scalar_eq5",
    "fit_wind_eq69",
    "predict_wind_eq69",
]
