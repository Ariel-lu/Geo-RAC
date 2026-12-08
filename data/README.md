# Data Provenance and Input Schema

## Station Identifier Lists

In accordance with Section 5 (*Ethical Considerations*) of the paper, this directory provides the station identifier lists used in the evaluation for community auditing:

- `stations/stations_266.txt`: 266 WMO 5-digit station IDs comprising the 2025 historical archive (sourced from the public [NOAA Integrated Surface Database (ISD)](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database)) and the warm-start evaluation set.
- `stations/stations_1900.txt`: 1,900 disjoint WMO/CMA 5-digit station IDs comprising the unseen zero-shot cold-start evaluation set.

Only standard 5-digit station identifiers are redistributed here. Surface evaluation observations from NMIC/CMA are not redistributed.

---

## Expected Parquet Schema (Aligned Archive / Evaluation Files)

Both `--history` and `--test` inputs passed to `scripts/evaluate.py` are station-level Parquet tables with one row per `(station_id, valid_time)` pair:

| Column | Type | Description |
| :--- | :--- | :--- |
| `station_id` | `str` | Station identifier matching the ontology table |
| `valid_time` | `datetime64[ns, UTC]` | Valid timestamp in UTC |
| `month` | `int` (optional) | Calendar month `1..12` (auto-derived from `valid_time` if omitted) |
| `pred_t2m`, `obs_t2m` | `float` | Bilinearly interpolated forecast and observation for 2 m temperature (K) |
| `patch_t2m` | `list[float]` (len 81) | Flattened $9 \times 9$ local forecast patch around the station |
| `pred_msl`, `obs_msl` | `float` | Bilinearly interpolated forecast and observation for mean sea-level pressure (Pa) |
| `patch_msl` | `list[float]` (len 81) | Flattened $9 \times 9$ local forecast patch around the station |
| `pred_u10`, `pred_v10`, `obs_u10`, `obs_v10` | `float` | 10 m zonal/meridional wind components ($\text{m}\,\text{s}^{-1}$) |
| `patch_u10`, `patch_v10`, `patch_t2m` | `list[float]` (len 81 each) | Local $9 \times 9$ patches used to construct the 243-dim wind retrieval vector |

For inference-only runs, `obs_*` columns may be omitted in `--test`.

---

## Expected Station Ontology JSON Schema (Eq. 1)

`--ontology` accepts a JSON list of station records (or a JSON object keyed by `station_id`) containing the 15-dimensional station terrain descriptor $\mathbf{g}_s$:

```json
[
  {
    "station_id": "50136",
    "lat": 52.97,
    "lon": 122.52,
    "elev": 438.5,
    "rix500m": 0.08,
    "rix5km": 0.11,
    "rix10km": 0.12,
    "tpi5km": -5.2,
    "z0": 0.18,
    "sigma_slope": 3.4,
    "f_water": 0.02,
    "sigma_h": 28.5,
    "sigma_elev": 31.0,
    "tau_sfc": 2,
    "tau_ter": 1,
    "f_high": 0
  }
]
```

Run `python scripts/generate_synthetic_data.py` to generate valid synthetic Parquet and ontology JSON files matching this exact schema.
