"""Zero-dependency exact batched L2 vector backend (default in reference implementation)."""
from __future__ import annotations

import numpy as np
from georac.backends.base import VectorBackend


class ExactNumpyBackend(VectorBackend):
    """Exact squared-L2 Top-K search using mean-centered float32 BLAS with query chunking."""

    def __init__(
        self,
        archive_vecs: np.ndarray,
        archive_times_s: np.ndarray,
        station_to_rows: dict[str, np.ndarray],
        query_chunk_size: int = 256,
    ) -> None:
        self.v_mean = archive_vecs.mean(axis=0, dtype=np.float64).astype(np.float32)
        self.vh_c = (archive_vecs - self.v_mean).astype(np.float32)
        self.vh_n2 = np.sum(self.vh_c * self.vh_c, axis=1, dtype=np.float32)
        self.archive_times_s = archive_times_s
        self.station_to_rows = station_to_rows
        self.query_chunk_size = query_chunk_size

    def search_station_pool(
        self,
        query_vecs: np.ndarray,
        query_times_s: np.ndarray,
        pool_station_ids: list[str],
        top_k: int,
        exclude_window_s: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_q = len(query_vecs)
        dists_out = np.full((n_q, top_k), np.nan, dtype=np.float32)
        rows_out = np.full((n_q, top_k), -1, dtype=np.int64)

        hi_list = [
            self.station_to_rows[s]
            for s in pool_station_ids
            if s in self.station_to_rows and len(self.station_to_rows[s]) > 0
        ]
        if not hi_list:
            return dists_out, rows_out

        hi = np.concatenate(hi_list)
        if len(hi) == 0:
            return dists_out, rows_out

        vh_sub = self.vh_c[hi]
        vh_n2_sub = self.vh_n2[hi]
        ht_sub = self.archive_times_s[hi]

        vq_c = (query_vecs - self.v_mean).astype(np.float32)
        vq_n2 = np.sum(vq_c * vq_c, axis=1, dtype=np.float32)
        m_avail = min(top_k, len(hi))

        for start in range(0, n_q, self.query_chunk_size):
            end = min(start + self.query_chunk_size, n_q)
            d2 = vq_n2[start:end, None] + vh_n2_sub[None, :] - 2.0 * (vq_c[start:end] @ vh_sub.T)
            np.maximum(d2, 0.0, out=d2)

            if exclude_window_s > 0:
                tdiff = np.abs(query_times_s[start:end, None] - ht_sub[None, :])
                d2[tdiff <= exclude_window_s] = np.inf

            top_local = np.argpartition(d2, kth=m_avail - 1, axis=1)[:, :m_avail]
            r_idx = np.arange(end - start)[:, None]
            top_d = d2[r_idx, top_local]
            order = np.argsort(top_d, axis=1)
            top_local = top_local[r_idx, order]
            top_d = top_d[r_idx, order]
            valid = np.isfinite(top_d)

            dists_out[start:end, :m_avail] = np.where(valid, top_d, np.nan).astype(np.float32)
            rows_out[start:end, :m_avail] = np.where(valid, hi[top_local], -1)

        return dists_out, rows_out
