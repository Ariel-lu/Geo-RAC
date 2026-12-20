"""Pluggable vector retrieval backends (exact NumPy default + optional Milvus HNSW adapter)."""

from georac.backends.base import VectorBackend
from georac.backends.numpy_backend import ExactNumpyBackend
from georac.backends.milvus_backend import MilvusBackend

__all__ = ["VectorBackend", "ExactNumpyBackend", "MilvusBackend"]
