"""Local vector retrieval engine for Geo-RAC (no Milvus/HDFS dependency).

Implements:
- Scalar retrieval vectors: flattened 9x9 local forecast patches (81-dim, Appendix C.3 Eq. 8)
- Wind retrieval vectors: concatenated z-score normalized 9x9 patches of
  (u10, v10, t2m) (243-dim, Appendix C.3 Eq. 9) with archive-derived statistics
- Warm-start same-station search (Eq. 2) and cold-start four-tier search (Table 1)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from georac.config import RetrievalConfig, TierConfig
from georac.ontology import StationOntology


def _circular_month_diff(m1: np.ndarray, m2: int) -> np.ndarray:
    diff = np.abs(m1.astype(np.int32) - int(m2))
    return np.minimum(diff, 12 - diff)


@dataclass
class WindChannelStats:
    """Channel-wise standardization statistics fitted strictly on the historical archive."""

    mean_u10: float
    std_u10: float
    mean_v10: float
    std_v10: float
    mean_t2m: float
    std_t2m: float

    @classmethod
    def fit(cls, history_df: pd.DataFrame) -> WindChannelStats:
        def _stats(col: str) -> tuple[float, float]:
            arr = np.vstack([np.asarray(x, dtype=np.float64).ravel() for x in history_df[col]])
            mu = float(np.nanmean(arr))
            sd = float(np.nanstd(arr))
            return mu, sd if sd >= 1e-6 else 1.0

        mu_u, sd_u = _stats("patch_u10")
        mu_v, sd_v = _stats("patch_v10")
        mu_t, sd_t = _stats("patch_t2m")
        return cls(mu_u, sd_u, mu_v, sd_v, mu_t, sd_t)


def extract_retrieval_vectors(
    df: pd.DataFrame,
    variable: str,
    wind_stats: WindChannelStats | None = None,
) -> np.ndarray:
    """Build retrieval matrix (N, D) from local 9x9 forecast patches (Appendix C.3)."""
    if variable in {"t2m", "msl"}:
        col = f"patch_{variable}"
        if col not in df.columns:
            raise ValueError(f"Missing scalar patch column '{col}'.")
        return np.vstack([np.asarray(x, dtype=np.float32).ravel() for x in df[col]])

    if variable == "wind":
        for col in ("patch_u10", "patch_v10", "patch_t2m"):
            if col not in df.columns:
                raise ValueError(f"Missing wind retrieval patch column '{col}'.")
        if wind_stats is None:
            raise ValueError("wind_stats must be fitted on historical archive before encoding wind vectors.")
        pu = (np.vstack([np.asarray(x, dtype=np.float32).ravel() for x in df["patch_u10"]]) - wind_stats.mean_u10) / wind_stats.std_u10
        pv = (np.vstack([np.asarray(x, dtype=np.float32).ravel() for x in df["patch_v10"]]) - wind_stats.mean_v10) / wind_stats.std_v10
        pt = (np.vstack([np.asarray(x, dtype=np.float32).ravel() for x in df["patch_t2m"]]) - wind_stats.mean_t2m) / wind_stats.std_t2m
        return np.concatenate([pu, pv, pt], axis=1).astype(np.float32)

    raise ValueError(f"Unsupported variable '{variable}'. Expected 't2m', 'msl', or 'wind'.")


class LocalAnalogRetriever:
    """In-memory exact L2 analog retriever supporting warm-start and 4-tier cold-start."""

    def __init__(
        self,
        variable: str,
        retrieval_cfg: RetrievalConfig,
        tier_cfg: TierConfig,
    ) -> None:
        self.variable = variable
        self.retrieval_cfg = retrieval_cfg
        self.tier_cfg = tier_cfg
        self.wind_stats: WindChannelStats | None = None
        self._archive_df: pd.DataFrame | None = None
        self._archive_vecs: np.ndarray | None = None
        self._station_to_indices: dict[str, np.ndarray] = {}
        self._archive_stations: list[str] = []

    def index_archive(self, history_df: pd.DataFrame) -> None:
        """Index historical archive records and freeze channel normalization statistics."""
        df = history_df.reset_index(drop=True).copy()
        df["station_id"] = df["station_id"].astype(str)
        if "month" not in df.columns:
            df["month"] = pd.to_datetime(df["valid_time"], utc=True).dt.month.astype(np.int32)

        if self.variable == "wind":
            self.wind_stats = WindChannelStats.fit(df)

        self._archive_vecs = extract_retrieval_vectors(df, self.variable, self.wind_stats)
        self._archive_df = df

        station_groups: dict[str, list[int]] = {}
        for idx, sid in enumerate(df["station_id"].tolist()):
            station_groups.setdefault(sid, []).append(idx)
        self._station_to_indices = {sid: np.asarray(idxs, dtype=np.int64) for sid, idxs in station_groups.items()}
        self._archive_stations = sorted(self._station_to_indices.keys())

    @property
    def archive_stations(self) -> list[str]:
        return list(self._archive_stations)

    def _gather_indices(self, station_ids: Iterable[str]) -> np.ndarray:
        chunks = [self._station_to_indices[s] for s in station_ids if s in self._station_to_indices]
        if not chunks:
            return np.empty(0, dtype=np.int64)
        return np.concatenate(chunks)

    def retrieve(
        self,
        query_df: pd.DataFrame,
        ontology: StationOntology,
        *,
        protocol: str = "cold_start",
        max_tier: int = 4,
        enable_hard_filter: bool = True,
        enable_soft_ranking: bool = True,
        enable_national_fallback: bool = True,
        exclude_same_station: bool | None = None,
        max_valid_time: pd.Timestamp | None = None,
        top_k: int | None = None,
    ) -> pd.DataFrame:
        """Retrieve top-K historical analogs per query with full case traceability metadata."""
        if self._archive_df is None or self._archive_vecs is None:
            raise RuntimeError("Retriever must call index_archive(history_df) before retrieve().")

        qdf = query_df.reset_index(drop=True).copy()
        qdf["station_id"] = qdf["station_id"].astype(str)
        if "month" not in qdf.columns:
            qdf["month"] = pd.to_datetime(qdf["valid_time"], utc=True).dt.month.astype(np.int32)

        q_vecs = extract_retrieval_vectors(qdf, self.variable, self.wind_stats)
        k = int(top_k or self.retrieval_cfg.fetch_k)
        arch = self._archive_df
        arch_sids = arch["station_id"].to_numpy()
        arch_times_arr = arch["valid_time"].to_numpy()
        arch_months = arch["month"].to_numpy(dtype=np.int32)
        arch_times_utc = pd.to_datetime(arch["valid_time"], utc=True) if max_valid_time is not None else None

        q_months_all = qdf["month"].to_numpy(dtype=np.int32)
        q_times_all = qdf["valid_time"].to_numpy()

        if exclude_same_station is None:
            exclude_same_station = protocol == "cold_start"

        # Collect flat numpy arrays for fast vectorized DataFrame assembly
        out_q_idx: list[np.ndarray] = []
        out_arch_idx: list[np.ndarray] = []
        out_tier: list[np.ndarray] = []
        out_rank: list[np.ndarray] = []
        out_l2: list[np.ndarray] = []
        out_norm_l2: list[np.ndarray] = []
        out_geo_dist: list[np.ndarray] = []
        out_soft_geo: list[np.ndarray] = []

        for sid, grp in qdf.groupby("station_id", sort=False):
            q_indices = grp.index.to_numpy(dtype=np.int64)

            if protocol == "warm_start":
                cand_sids = [sid] if sid in self._station_to_indices else []
                selected_tier = 0
                dist_map = {sid: 0.0}
                soft_map = {sid: 0.0}
            elif protocol == "cold_start":
                pool_res = ontology.select_tier_candidates(
                    sid,
                    self._archive_stations,
                    self.tier_cfg,
                    max_tier=max_tier,
                    enable_hard_filter=enable_hard_filter,
                    enable_soft_ranking=enable_soft_ranking,
                    enable_national_fallback=enable_national_fallback,
                    exclude_self=exclude_same_station,
                )
                cand_sids = pool_res.station_ids
                selected_tier = pool_res.selected_tier
                dist_map = pool_res.distances_km
                soft_map = pool_res.soft_geo_distances
            else:
                raise ValueError(f"Unknown protocol '{protocol}'. Expected 'warm_start' or 'cold_start'.")

            base_cand_idx = self._gather_indices(cand_sids)
            if max_valid_time is not None and arch_times_utc is not None and len(base_cand_idx) > 0:
                time_mask = (arch_times_utc.iloc[base_cand_idx] < max_valid_time).to_numpy()
                base_cand_idx = base_cand_idx[time_mask]

            if len(base_cand_idx) == 0:
                continue

            base_vecs = self._archive_vecs[base_cand_idx]
            base_months = arch_months[base_cand_idx]
            base_geo = np.array([dist_map.get(s, 0.0) for s in arch_sids[base_cand_idx]], dtype=np.float64)
            base_soft = np.array([soft_map.get(s, 0.0) for s in arch_sids[base_cand_idx]], dtype=np.float64)

            # Group queries at this station by month so L2 distances are computed via batched BLAS
            q_m_station = q_months_all[q_indices]
            for m_val in np.unique(q_m_station):
                sub_q_indices = q_indices[q_m_station == m_val]
                if self.retrieval_cfg.month_tolerance is not None:
                    m_mask = _circular_month_diff(base_months, int(m_val)) <= self.retrieval_cfg.month_tolerance
                    cand_idx = base_cand_idx[m_mask]
                    cand_vecs = base_vecs[m_mask]
                    cand_geo = base_geo[m_mask]
                    cand_soft = base_soft[m_mask]
                else:
                    cand_idx = base_cand_idx
                    cand_vecs = base_vecs
                    cand_geo = base_geo
                    cand_soft = base_soft

                n_cand = len(cand_idx)
                if n_cand == 0:
                    continue

                take = min(k, n_cand)
                qv_batch = q_vecs[sub_q_indices].astype(np.float64)
                cv_f64 = cand_vecs.astype(np.float64)
                # Squared Euclidean distance matrix: ||q||^2 + ||c||^2 - 2 q c^T
                q_sq = np.sum(qv_batch * qv_batch, axis=1, keepdims=True)
                c_sq = np.sum(cv_f64 * cv_f64, axis=1, keepdims=True).T
                sq_dists = np.maximum(q_sq + c_sq - 2.0 * (qv_batch @ cv_f64.T), 0.0)
                dist_mat = np.sqrt(sq_dists)

                for row_pos, qi in enumerate(sub_q_indices):
                    d_row = dist_mat[row_pos]
                    if take < n_cand:
                        top_local = np.argpartition(d_row, take - 1)[:take]
                        top_local = top_local[np.argsort(d_row[top_local])]
                    else:
                        top_local = np.argsort(d_row)

                    top_d = d_row[top_local]
                    d_min = float(top_d[0])
                    d_span = float(top_d[-1] - d_min)
                    norm_d = (top_d - d_min) / d_span if d_span > 1e-8 else np.zeros(take, dtype=np.float64)

                    out_q_idx.append(np.full(take, int(qi), dtype=np.int64))
                    out_arch_idx.append(cand_idx[top_local])
                    out_tier.append(np.full(take, int(selected_tier), dtype=np.int32))
                    out_rank.append(np.arange(take, dtype=np.int32))
                    out_l2.append(top_d)
                    out_norm_l2.append(norm_d)
                    out_geo_dist.append(cand_geo[top_local])
                    out_soft_geo.append(cand_soft[top_local])

        if not out_q_idx:
            return pd.DataFrame()

        qi_cat = np.concatenate(out_q_idx)
        ai_cat = np.concatenate(out_arch_idx)

        data: dict[str, np.ndarray] = {
            "query_idx": qi_cat,
            "query_station_id": qdf["station_id"].to_numpy()[qi_cat],
            "query_valid_time": q_times_all[qi_cat],
            "query_month": q_months_all[qi_cat],
            "tier": np.concatenate(out_tier),
            "rank": np.concatenate(out_rank),
            "nb_archive_idx": ai_cat,
            "nb_station_id": arch_sids[ai_cat],
            "nb_valid_time": arch_times_arr[ai_cat],
            "nb_month": arch_months[ai_cat],
            "l2_dist": np.concatenate(out_l2),
            "norm_l2_dist": np.concatenate(out_norm_l2),
            "geo_dist_km": np.concatenate(out_geo_dist),
            "soft_geo_dist": np.concatenate(out_soft_geo),
        }

        if self.variable in {"t2m", "msl"}:
            p_col = f"pred_{self.variable}"
            o_col = f"obs_{self.variable}"
            nb_obs = arch[o_col].to_numpy(dtype=np.float64)[ai_cat]
            nb_pred = arch[p_col].to_numpy(dtype=np.float64)[ai_cat]
            data["query_pred"] = qdf[p_col].to_numpy(dtype=np.float64)[qi_cat]
            data["nb_obs"] = nb_obs
            data["nb_pred"] = nb_pred
            data["nb_residual"] = nb_obs - nb_pred
            if o_col in qdf.columns:
                data["query_obs"] = qdf[o_col].to_numpy(dtype=np.float64)[qi_cat]
        else:
            nb_ou = arch["obs_u10"].to_numpy(dtype=np.float64)[ai_cat]
            nb_ov = arch["obs_v10"].to_numpy(dtype=np.float64)[ai_cat]
            nb_pu = arch["pred_u10"].to_numpy(dtype=np.float64)[ai_cat]
            nb_pv = arch["pred_v10"].to_numpy(dtype=np.float64)[ai_cat]
            data["query_pred_u10"] = qdf["pred_u10"].to_numpy(dtype=np.float64)[qi_cat]
            data["query_pred_v10"] = qdf["pred_v10"].to_numpy(dtype=np.float64)[qi_cat]
            data["nb_obs_u10"] = nb_ou
            data["nb_obs_v10"] = nb_ov
            data["nb_pred_u10"] = nb_pu
            data["nb_pred_v10"] = nb_pv
            data["nb_residual_u10"] = nb_ou - nb_pu
            data["nb_residual_v10"] = nb_ov - nb_pv
            if "obs_u10" in qdf.columns and "obs_v10" in qdf.columns:
                data["query_obs_u10"] = qdf["obs_u10"].to_numpy(dtype=np.float64)[qi_cat]
                data["query_obs_v10"] = qdf["obs_v10"].to_numpy(dtype=np.float64)[qi_cat]

        return pd.DataFrame(data)
