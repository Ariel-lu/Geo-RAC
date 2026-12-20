# Data Preparation & Schema Specification

In accordance with the **Data Provenance** statement in Section 5 of our KDD 2027 paper, this repository does **not** redistribute restricted meteorological observation datasets. Instead, this document specifies the public upstream data sources and the exact Parquet / JSON schemas expected by `georac`.

For immediate end-to-end verification without external downloads, run:
```bash
python examples/synthetic_demo.py
```

---

## 1. Public Upstream Data Sources

| Component | Source | Access / License |
| :--- | :--- | :--- |
| **Historical Surface Observations (2025)** | NOAA Integrated Surface Database (ISD) | Public open data ([NOAA NCEI ISD](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database)) |
| **ECMWF HRES Analysis Fields** | ECMWF High-Resolution Analysis (`0.25°`, `00/06/12/18 UTC`) | ECMWF Open Data / Archive |
| **FengWu AI Weather Forecasts** | FengWu v1 (6 h lead time, ERA5-initialized) | Open-weights AI NWP model |
| **Terrain & Elevation Descriptors** | Open DEM / Land-cover rasters (e.g., Copernicus DEM / ESA WorldCover) | Open public geospatial rasters |
| **2026 Held-Out Observations** | China Meteorological Administration (CMA / NMIC) | Restricted operational observations (not redistributed) |

---

## 2. Expected Directory Layout

```text
<DATA_ROOT>/
├── ontology/
│   └── station_ontology.json
└── <source>/                     # e.g., hres or fengwu
    ├── history/
    │   ├── history_t2m_direct.parquet
    │   ├── history_msl_direct.parquet
    │   └── history_wind_direct.parquet
    └── test/
        ├── warm/
        │   ├── test_t2m_direct.parquet
        │   ├── test_msl_direct.parquet
        │   └── test_wind_direct.parquet
        └── cold/
            ├── test_t2m_coldstart.parquet
            ├── test_msl_coldstart.parquet
            └── test_wind_coldstart.parquet
```

---

## 3. Parquet File Schemas

### Upstream Data Preparation Contract (Performed Before Ingestion)
- **Timestamps**: Stored as UTC (`timestamp[ns, utc]` or `timestamp[us, utc]`; both precisions are normalized internally to UTC epoch seconds).
- **Time windows & station splits**: Historical archive covers `2025-01-01` to `2025-08-24` (266 stations); held-out test window covers `2026-06-24` to `2026-09-27` (266 warm-start stations overlapping the archive, 1,900 disjoint cold-start stations).
- **Temporal matching, deduplication & QC**: Station observations are paired to gridded fields within a `±5 min` tolerance, deduplicated by `(station_id, valid_time)`, and quality-controlled upstream prior to Parquet export.

### Scalar Files (`t2m`, `msl`)
| Column | Type | Description |
| :--- | :--- | :--- |
| `station_id` | `string` | Unique station identifier |
| `station_lat` / `station_lon` | `float32` | Station latitude / longitude (degrees) |
| `valid_time` | `timestamp[utc]` | Forecast valid timestamp |
| `month` | `int16` | Calendar month (`1..12`) |
| `pred_<var>` | `float32` | Bilinearly interpolated upstream forecast (`K` for T2M, `Pa` for MSL) |
| `obs_<var>` | `float32` | Quality-controlled station observation (read ONLY during fit or final evaluation) |
| `patch_<var>_9x9` | `list<float32>[81]` | Flattened $9 \times 9$ local forecast patch centered on the station |

### Wind Files (`wind`)
| Column | Type | Description |
| :--- | :--- | :--- |
| `station_id`, `station_lat`, `station_lon`, `valid_time`, `month` | — | Same as scalar files |
| `pred_u10`, `pred_v10` | `float32` | Bilinearly interpolated 10 m wind components ($\mathrm{m\,s^{-1}}$) |
| `obs_u10`, `obs_v10` | `float32` | Observed 10 m wind components ($\mathrm{m\,s^{-1}}$) |
| `patch_u10_9x9`, `patch_v10_9x9`, `patch_t2m_9x9` | `list<float32>[81]` | Flattened $9 \times 9$ local forecast patches (normalized from archive statistics into 243-dim vector per §3.2) |

---

## 4. Station Terrain Ontology JSON (`station_ontology.json`, Paper Eq. 1)

```json
{
  "stations": {
    "54511": {
      "station_id": "54511",
      "lat": 39.80,
      "lon": 116.47,
      "elev_m": 31.3,
      "rix_500m": 0.02,
      "rix_5km": 0.03,
      "rix_10km": 0.04,
      "tpi_5km": -2.1,
      "z0": 0.45,
      "slope_std": 0.8,
      "water_frac": 0.02,
      "sigma_h": 6.4,
      "elev_std": 6.4,
      "aspect_deg": 135.0,
      "terrain_type": "plain",
      "surface_type": "urban",
      "urban_level": "high",
      "is_highland": false
    }
  }
}
```
