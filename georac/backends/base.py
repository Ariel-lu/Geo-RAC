"""Abstract vector retrieval backend interface for Geo-RAC."""
from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class VectorBackend(ABC):
    """Interface for Top-K L2 vector search over station-filtered historical records."""

    @abstractmethod
    def search_station_pool(
        self,
        query_vecs: np.ndarray,
        query_times_s: np.ndarray,
        pool_station_ids: list[str],
        top_k: int,
        exclude_window_s: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(squared_l2_dists, archive_row_indices)` of shape `(N_q, top_k)`.

        Invalid / missing slots are filled with `(np.nan, -1)`.
        """
