"""Optional Milvus HNSW retrieval backend matching Paper §3.2 and §4.1 deployment."""
from __future__ import annotations

from typing import Any
import numpy as np
from georac.backends.base import VectorBackend


class MilvusBackend(VectorBackend):
    """Thin adapter around `pymilvus.MilvusClient` for station-filtered HNSW L2 search.

    Requires optional dependency `pymilvus>=2.4.0`. Collection schema must expose:
      - vector field (`vec_field`, metric_type="L2")
      - scalar fields `station_id` (VARCHAR), `valid_time_s` (INT64), and `row_idx` (INT64).
    """

    def __init__(
        self,
        uri: str,
        collection_name: str,
        vec_field: str,
        token: str | None = None,
        db_name: str = "default",
        search_ef: int = 128,
        batch_size: int = 64,
    ) -> None:
        try:
            from pymilvus import MilvusClient
        except ImportError as exc:
            raise ImportError(
                "MilvusBackend requires `pymilvus>=2.4.0`. Install it via `pip install pymilvus` "
                "or use the default zero-dependency `ExactNumpyBackend`."
            ) from exc

        kwargs: dict[str, Any] = {"uri": uri, "db_name": db_name}
        if token:
            kwargs["token"] = token
        self.client = MilvusClient(**kwargs)
        self.collection_name = collection_name
        self.vec_field = vec_field
        self.search_ef = search_ef
        self.batch_size = batch_size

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
        if not pool_station_ids or n_q == 0:
            return dists_out, rows_out

        quoted = ", ".join(f'"{s}"' for s in pool_station_ids)
        base_filter = f"station_id in [{quoted}]"

        for start in range(0, n_q, self.batch_size):
            end = min(start + self.batch_size, n_q)
            if exclude_window_s > 0:
                # Per-query temporal exclusion for warm-start training
                for i in range(start, end):
                    t_lo = int(query_times_s[i]) - exclude_window_s
                    t_hi = int(query_times_s[i]) + exclude_window_s
                    expr = f"{base_filter} and (valid_time_s < {t_lo} or valid_time_s > {t_hi})"
                    res = self.client.search(
                        collection_name=self.collection_name,
                        data=[query_vecs[i].tolist()],
                        anns_field=self.vec_field,
                        limit=top_k,
                        filter=expr,
                        search_params={"metric_type": "L2", "params": {"ef": max(self.search_ef, top_k)}},
                        output_fields=["row_idx"],
                    )
                    for r, hit in enumerate(res[0][:top_k]):
                        dists_out[i, r] = float(hit["distance"])
                        rows_out[i, r] = int(hit["entity"]["row_idx"])
            else:
                res = self.client.search(
                    collection_name=self.collection_name,
                    data=query_vecs[start:end].tolist(),
                    anns_field=self.vec_field,
                    limit=top_k,
                    filter=base_filter,
                    search_params={"metric_type": "L2", "params": {"ef": max(self.search_ef, top_k)}},
                    output_fields=["row_idx"],
                )
                for offset, hits in enumerate(res):
                    for r, hit in enumerate(hits[:top_k]):
                        dists_out[start + offset, r] = float(hit["distance"])
                        rows_out[start + offset, r] = int(hit["entity"]["row_idx"])

        return dists_out, rows_out
