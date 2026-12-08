"""Geo-RAC: Geography-Aware Retrieval-Augmented Correction (Academic Reference)."""

from georac.config import GeoRACConfig, load_config
from georac.metrics import compute_rmse, station_blocked_bootstrap
from georac.ontology import StationOntology
from georac.pipeline import GeoRACPipeline, run_ablation_ladder

__all__ = [
    "GeoRACConfig",
    "GeoRACPipeline",
    "StationOntology",
    "compute_rmse",
    "load_config",
    "run_ablation_ladder",
    "station_blocked_bootstrap",
]
__version__ = "0.1.0"
