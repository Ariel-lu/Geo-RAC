"""Paper Eq. 1: 15-dimensional station terrain ontology and archive normalization (§3.1)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

SOFT_TERRAIN_KEYS = ("elev", "rix5k", "tpi5k", "z0", "water", "sigma_h", "slope_std")


def haversine_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Great-circle distance in kilometers between coordinate arrays."""
    earth_r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * earth_r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def normalize_station_key(station_id: str) -> str:
    core = str(station_id).split("-")[0].strip()
    if core in ("", "nan"):
        return core
    return core[:5] if len(core) >= 5 else core


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        x = float(val)
        return default if not math.isfinite(x) else x
    except (TypeError, ValueError):
        return default


def _dig(obj: Any, *keys: str, default: Any = None) -> Any:
    cur = obj
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
    return default if cur is None else cur


def load_terrain_ontology(ontology_path: Path) -> dict[str, dict[str, Any]]:
    """Load the 15-dimensional station terrain descriptor g_s defined in Paper Eq. 1.

    Supports both flat `{"stations": {sid: {...}}}` JSON format and hierarchical
    province/city/district station ontology JSON files.
    """
    raw = json.loads(Path(ontology_path).read_text(encoding="utf-8"))

    records: list[tuple[str, dict[str, Any]]] = []
    if isinstance(raw.get("stations"), dict) and raw["stations"]:
        records = [(str(k), v) for k, v in raw["stations"].items()]
    else:
        for prov in raw.get("provinces", []):
            for city in prov.get("cities", []):
                for dist in city.get("districts", []):
                    for k, v in (dist.get("stations") or {}).items():
                        records.append((str(k), v))

    terrain_vocab: dict[str, int] = {}
    surface_vocab: dict[str, int] = {}
    urban_vocab: dict[str, int] = {}

    def _encode(vocab: dict[str, int], val: Any) -> int:
        s = str(val or "unknown")
        if s not in vocab:
            vocab[s] = len(vocab) + 1
        return vocab[s]

    table: dict[str, dict[str, Any]] = {}
    for key, st in records:
        if "elev_m" in st and "rix_5km" in st:
            # Flat canonical schema (see data/README.md)
            sid = str(st.get("station_id") or key)
            elev_m = _safe_float(st.get("elev_m"), 0.0)
            rec = {
                "lat": _safe_float(st.get("lat"), float("nan")),
                "lon": _safe_float(st.get("lon"), float("nan")),
                "elev_m": elev_m,
                "rix_500m": _safe_float(st.get("rix_500m"), 0.0),
                "rix_5km": _safe_float(st.get("rix_5km"), 0.0),
                "rix_10km": _safe_float(st.get("rix_10km"), 0.0),
                "tpi_5km": _safe_float(st.get("tpi_5km"), 0.0),
                "z0": _safe_float(st.get("z0"), 0.1),
                "slope_std": _safe_float(st.get("slope_std"), 0.0),
                "water_frac": _safe_float(st.get("water_frac"), 0.0),
                "sigma_h": _safe_float(st.get("sigma_h"), 0.0),
                "elev_std": _safe_float(st.get("elev_std"), 0.0),
                "aspect_deg": _safe_float(st.get("aspect_deg"), float("nan")),
                "terrain_code": _encode(terrain_vocab, st.get("terrain_type")),
                "surface_code": _encode(surface_vocab, st.get("surface_type")),
                "urban_code": _encode(urban_vocab, st.get("urban_level")),
                "is_highland": 1.0 if (st.get("is_highland") or elev_m >= 1500.0) else 0.0,
            }
        else:
            # Hierarchical ontology schema
            ident = st.get("station_identity") or {}
            tm = _dig(st, "algorithm_group_station_terrain", "terrain_metrics", default={})
            had = _dig(st, "algorithm_group_station_terrain", "had_isd_labels", default={})
            env = st.get("station_environment_class") or {}
            ts_der = _dig(st, "phase1_raster_ontology", "terrain_structure", "layers", "derived", default={})
            ps = ts_der.get("point_sample") or {}
            bs = ts_der.get("by_scale") or {}
            r500 = bs.get("radius_500m") or {}
            r1k = bs.get("radius_1000m") or {}
            r5k = bs.get("radius_5000m") or {}
            r10k = bs.get("radius_10000m") or {}

            elev_m = _safe_float(ident.get("elevation_m"), _safe_float(tm.get("elevation_m"), 0.0))
            rix500 = _safe_float(_dig(r500, "terrain_indices", "rix"), _safe_float(tm.get("rix_500m"), 0.0))
            rix1k = _safe_float(_dig(r1k, "terrain_indices", "rix"), rix500)
            rix5k = _safe_float(_dig(r5k, "terrain_indices", "rix"), _safe_float(tm.get("rix_5km"), rix1k))
            rix10k = _safe_float(_dig(r10k, "terrain_indices", "rix"), _safe_float(tm.get("rix_10km"), rix5k))
            tpi500 = _safe_float(_dig(r500, "terrain_indices", "tpi_m"), 0.0)
            tpi5k = _safe_float(_dig(r5k, "terrain_indices", "tpi_m"), _safe_float(tm.get("tpi_5km"), tpi500))
            er5k = _safe_float(_dig(r5k, "elevation", "range_m"), 0.0)
            elev_std = _safe_float(_dig(r5k, "elevation", "std_m"), _safe_float(tm.get("elev_std_5km"), er5k / 4.0))
            sigma_h = _safe_float(tm.get("sigma_h_5km"), elev_std)
            slope_std = _safe_float(_dig(r5k, "slope", "std_deg"), _safe_float(tm.get("slope_std_5km"), 0.0))
            z0 = _safe_float(tm.get("z0", ps.get("z0")), 0.1)
            water_frac = _safe_float(tm.get("water_frac_5km"), 0.0)
            aspect_deg = _safe_float(
                ps.get("aspect_deg"), _safe_float(_dig(r5k, "slope", "aspect_vector_mean_deg"), float("nan"))
            )
            sid = str(ident.get("station_id") or key)
            rec = {
                "lat": _safe_float(ident.get("lat"), float("nan")),
                "lon": _safe_float(ident.get("lon"), float("nan")),
                "elev_m": elev_m,
                "rix_500m": rix500,
                "rix_5km": rix5k,
                "rix_10km": rix10k,
                "tpi_5km": tpi5k,
                "z0": z0,
                "slope_std": slope_std,
                "water_frac": water_frac,
                "sigma_h": sigma_h,
                "elev_std": elev_std,
                "aspect_deg": aspect_deg,
                "terrain_code": _encode(terrain_vocab, env.get("terrain_type")),
                "surface_code": _encode(surface_vocab, env.get("surface_type")),
                "urban_code": _encode(urban_vocab, env.get("urban_level")),
                "is_highland": 1.0 if (had.get("is_highland") or elev_m >= 1500.0) else 0.0,
            }

        table[sid] = rec
        table[key] = rec
        table[normalize_station_key(sid)] = rec
    return table


def build_station_arrays(
    all_sids: list[str],
    ont_table: dict[str, dict[str, Any]],
    fallback_coords: dict[str, tuple[float, float]] | None = None,
) -> dict[str, np.ndarray]:
    """Pack station ontology attributes into aligned NumPy arrays indexed by station index."""
    m = len(all_sids)
    fallback_coords = fallback_coords or {}
    schema = [
        ("lat", np.float32, 0.0), ("lon", np.float32, 0.0), ("elev", np.float32, 0.0),
        ("rix500", np.float32, 0.0), ("rix5k", np.float32, 0.0), ("rix10k", np.float32, 0.0),
        ("tpi5k", np.float32, 0.0), ("z0", np.float32, 0.1), ("slope_std", np.float32, 0.0),
        ("water", np.float32, 0.0), ("sigma_h", np.float32, 0.0), ("elev_std", np.float32, 0.0),
        ("aspect", np.float32, np.nan), ("highland", np.float32, 0.0),
        ("terrain", np.int32, 0), ("surface", np.int32, 0), ("urban", np.int32, 0),
    ]
    out = {k: np.full(m, d, dtype=dt) for k, dt, d in schema}
    field_map = {
        "lat": "lat", "lon": "lon", "elev": "elev_m", "rix500": "rix_500m", "rix5k": "rix_5km",
        "rix10k": "rix_10km", "tpi5k": "tpi_5km", "z0": "z0", "slope_std": "slope_std",
        "water": "water_frac", "sigma_h": "sigma_h", "elev_std": "elev_std",
        "aspect": "aspect_deg", "highland": "is_highland",
        "terrain": "terrain_code", "surface": "surface_code", "urban": "urban_code",
    }
    for i, sid in enumerate(all_sids):
        rec = ont_table.get(sid) or ont_table.get(normalize_station_key(sid))
        if rec is not None:
            for k, rk in field_map.items():
                out[k][i] = rec[rk]
        if (not math.isfinite(float(out["lat"][i]))) or (out["lat"][i] == 0.0 and out["lon"][i] == 0.0):
            if sid in fallback_coords:
                out["lat"][i], out["lon"][i] = fallback_coords[sid]
    return out


def compute_archive_minmax_stats(
    archive_sids: list[str],
    sid_to_idx: dict[str, int],
    st_arr: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute §3.1 Min-Max normalization statistics exclusively from historical archive stations."""
    h_idx = np.array([sid_to_idx[s] for s in archive_sids], dtype=np.int32)
    h_soft = np.column_stack([st_arr[k][h_idx] for k in SOFT_TERRAIN_KEYS]).astype(np.float64)
    s_min = np.nanmin(h_soft, axis=0)
    s_rng = np.maximum(np.nanmax(h_soft, axis=0) - s_min, 1e-6)
    return s_min, s_rng
