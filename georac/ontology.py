"""Terrain-informed station ontology and four-tier candidate pool builder.

Implements the 15-dimensional station descriptor g_s (Eq. 1), hard ontology
filtering H(g_q, g_s), soft geographic similarity phi(g_q, g_s), and the
four-tier geographic retrieval strategy (Section 3.3, Table 1).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from georac.config import TierConfig

EARTH_RADIUS_KM = 6371.0088

CONTINUOUS_DESCRIPTOR_FIELDS = (
    "lat",
    "lon",
    "elev",
    "rix500m",
    "rix5km",
    "rix10km",
    "tpi5km",
    "z0",
    "sigma_slope",
    "f_water",
    "sigma_h",
    "sigma_elev",
)

CATEGORICAL_DESCRIPTOR_FIELDS = (
    "tau_sfc",
    "tau_ter",
    "f_high",
)

ALL_DESCRIPTOR_FIELDS = CONTINUOUS_DESCRIPTOR_FIELDS + CATEGORICAL_DESCRIPTOR_FIELDS


def haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Compute great-circle distance in kilometers between one point and an array."""
    phi1 = math.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = phi2 - phi1
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + math.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))


@dataclass(frozen=True)
class CandidatePoolResult:
    """Result of tier-based station candidate selection for a query station."""

    station_ids: list[str]
    selected_tier: int
    distances_km: dict[str, float]
    soft_geo_distances: dict[str, float]


class StationOntology:
    """Container for station geographic descriptors and cross-station compatibility."""

    def __init__(self, table: pd.DataFrame) -> None:
        required = {"station_id", *ALL_DESCRIPTOR_FIELDS}
        missing = required - set(table.columns)
        if missing:
            raise ValueError(f"Ontology table missing required columns: {sorted(missing)}")

        df = table.copy()
        df["station_id"] = df["station_id"].astype(str)
        for col in CONTINUOUS_DESCRIPTOR_FIELDS:
            df[col] = df[col].astype(np.float64)
        for col in CATEGORICAL_DESCRIPTOR_FIELDS:
            df[col] = df[col].astype(np.int64)

        self.df = df.drop_duplicates(subset=["station_id"]).set_index("station_id")
        self._min: dict[str, float] = {}
        self._span: dict[str, float] = {}

    @classmethod
    def from_json(cls, path: str | Path) -> StationOntology:
        """Load station ontology descriptors from a JSON mapping or list of records."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            rows = [{"station_id": str(sid), **vals} for sid, vals in raw.items()]
        elif isinstance(raw, list):
            rows = raw
        else:
            raise ValueError("Ontology JSON must be a dict keyed by station_id or a list of dicts.")
        return cls(pd.DataFrame(rows))

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> StationOntology:
        return cls(df)

    def fit_archive_normalization(self, archive_station_ids: Iterable[str]) -> None:
        """Fit min-max normalization bounds strictly on historical archive stations."""
        valid = [str(s) for s in archive_station_ids if str(s) in self.df.index]
        if not valid:
            raise ValueError("No archive stations found in ontology table.")
        sub = self.df.loc[valid]
        for col in CONTINUOUS_DESCRIPTOR_FIELDS:
            lo = float(sub[col].min())
            hi = float(sub[col].max())
            span = hi - lo
            self._min[col] = lo
            self._span[col] = span if span > 1e-8 else 1.0

    def _norm(self, col: str, values: np.ndarray) -> np.ndarray:
        if col not in self._min:
            lo = float(self.df[col].min())
            span = float(self.df[col].max()) - lo
            span = span if span > 1e-8 else 1.0
            return (values - lo) / span
        return (values - self._min[col]) / self._span[col]

    def get_station(self, station_id: str) -> pd.Series:
        sid = str(station_id)
        if sid not in self.df.index:
            raise KeyError(f"Station '{sid}' not found in ontology table.")
        return self.df.loc[sid]

    def compute_pair_metrics(
        self,
        query_station_id: str,
        candidate_station_ids: list[str],
        tier_cfg: TierConfig,
    ) -> pd.DataFrame:
        """Compute geo distance, hard ontology match H, and soft geo distance phi."""
        q = self.get_station(query_station_id)
        cand_ids = [str(s) for s in candidate_station_ids if str(s) in self.df.index]
        if not cand_ids:
            return pd.DataFrame(
                columns=["station_id", "geo_dist_km", "hard_pass", "soft_geo_dist", "elev_diff_m", "terrain_match"]
            )

        cands = self.df.loc[cand_ids]
        geo_dist = haversine_km(
            float(q["lat"]),
            float(q["lon"]),
            cands["lat"].to_numpy(dtype=np.float64),
            cands["lon"].to_numpy(dtype=np.float64),
        )

        elev_diff = np.abs(cands["elev"].to_numpy() - float(q["elev"]))
        rix_diff = np.abs(cands["rix5km"].to_numpy() - float(q["rix5km"]))
        water_diff = np.abs(cands["f_water"].to_numpy() - float(q["f_water"]))
        terrain_match = (cands["tau_ter"].to_numpy() == int(q["tau_ter"]))

        hard_pass = (
            (elev_diff <= tier_cfg.max_elev_diff_m)
            & (rix_diff <= tier_cfg.max_rix_diff)
            & (water_diff <= tier_cfg.max_water_diff)
        )
        if tier_cfg.require_terrain_match:
            hard_pass = hard_pass & terrain_match

        # Soft geographic distance phi(g_q, g_s) over archive-normalized descriptors
        w = tier_cfg.soft_weights
        d_elev = np.abs(self._norm("elev", cands["elev"].to_numpy()) - self._norm("elev", np.array([float(q["elev"])]))[0])
        d_z0 = np.abs(self._norm("z0", cands["z0"].to_numpy()) - self._norm("z0", np.array([float(q["z0"])]))[0])
        d_water = np.abs(
            self._norm("f_water", cands["f_water"].to_numpy()) - self._norm("f_water", np.array([float(q["f_water"])]))[0]
        )
        d_ter = (~terrain_match).astype(np.float64)

        soft_geo = (
            w.get("elev", 0.4) * d_elev
            + w.get("roughness", 0.3) * d_z0
            + w.get("water_frac", 0.2) * d_water
            + w.get("terrain_class", 0.1) * d_ter
        )

        return pd.DataFrame(
            {
                "station_id": cand_ids,
                "geo_dist_km": geo_dist,
                "hard_pass": hard_pass,
                "soft_geo_dist": soft_geo,
                "elev_diff_m": elev_diff,
                "terrain_match": terrain_match,
            }
        )

    def select_tier_candidates(
        self,
        query_station_id: str,
        archive_station_ids: list[str],
        tier_cfg: TierConfig,
        *,
        max_tier: int = 4,
        enable_hard_filter: bool = True,
        enable_soft_ranking: bool = True,
        enable_national_fallback: bool = True,
        exclude_self: bool = True,
    ) -> CandidatePoolResult:
        """Select admissible archive stations using the four-tier geographic policy.

        Tier 1: d_geo < 150 km (pure patch distance, no hard filter)
        Tier 2: d_geo <= 500 km and hard ontology filter H = 1
        Tier 3: d_geo <= 500 km sorted by soft geographic distance phi
        Tier 4: National ontology-based twins with elevation cap
        """
        q_sid = str(query_station_id)
        pool_ids = [str(s) for s in archive_station_ids if (not exclude_self or str(s) != q_sid)]

        # Flat cross-station retrieval (Layer 1 baseline: max_tier == 0)
        metrics = self.compute_pair_metrics(q_sid, pool_ids, tier_cfg)
        dist_map = dict(zip(metrics["station_id"], metrics["geo_dist_km"]))
        soft_map = dict(zip(metrics["station_id"], metrics["soft_geo_dist"]))

        if max_tier <= 0:
            return CandidatePoolResult(
                station_ids=metrics["station_id"].tolist(),
                selected_tier=0,
                distances_km=dist_map,
                soft_geo_distances=soft_map,
            )

        tier_sets: list[tuple[int, list[str]]] = []

        # Tier 1: nearby stations within 150 km (Table 1: d_geo <= 150 km)
        t1 = metrics.loc[metrics["geo_dist_km"] <= tier_cfg.tier1_radius_km, "station_id"].tolist()
        tier_sets.append((1, t1))

        # Tier 2: <= 500 km with hard ontology filter
        if max_tier >= 2:
            if enable_hard_filter:
                t2_mask = (metrics["geo_dist_km"] <= tier_cfg.tier2_radius_km) & metrics["hard_pass"]
            else:
                t2_mask = metrics["geo_dist_km"] <= tier_cfg.tier2_radius_km
            t2 = metrics.loc[t2_mask, "station_id"].tolist()
            tier_sets.append((2, t2))

        # Tier 3: <= 500 km ranked by soft geographic distance phi
        if max_tier >= 3 and enable_soft_ranking:
            t3_df = metrics.loc[metrics["geo_dist_km"] <= tier_cfg.tier3_radius_km].sort_values(
                ["soft_geo_dist", "geo_dist_km"]
            )
            t3 = t3_df["station_id"].tolist()
            tier_sets.append((3, t3))

        # Tier 4: National ontology-based twins with elevation cap
        if max_tier >= 4 and enable_national_fallback:
            t4_mask = (
                (metrics["geo_dist_km"] <= tier_cfg.national_radius_km)
                & (metrics["elev_diff_m"] <= tier_cfg.fallback_max_elev_diff_m)
                & metrics["terrain_match"]
            )
            t4_df = metrics.loc[t4_mask].sort_values(["soft_geo_dist", "geo_dist_km"])
            t4 = t4_df["station_id"].tolist()
            if not t4:
                t4 = metrics.sort_values(["soft_geo_dist", "geo_dist_km"])["station_id"].tolist()
            tier_sets.append((4, t4))

        if tier_cfg.cascade_mode == "progressive_union":
            accumulated: list[str] = []
            seen: set[str] = set()
            final_tier = 0
            for tier_idx, sids in tier_sets:
                final_tier = tier_idx
                for sid in sids:
                    if sid not in seen:
                        seen.add(sid)
                        accumulated.append(sid)
                if len(accumulated) >= tier_cfg.min_pool_stations:
                    break
            return CandidatePoolResult(
                station_ids=accumulated,
                selected_tier=final_tier,
                distances_km=dist_map,
                soft_geo_distances=soft_map,
            )

        # Paper Eq. (3): first non-empty tier
        for tier_idx, sids in tier_sets:
            if sids:
                return CandidatePoolResult(
                    station_ids=sids,
                    selected_tier=tier_idx,
                    distances_km=dist_map,
                    soft_geo_distances=soft_map,
                )

        return CandidatePoolResult(
            station_ids=[],
            selected_tier=0,
            distances_km=dist_map,
            soft_geo_distances=soft_map,
        )
