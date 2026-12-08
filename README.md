# Geo-RAC

**Geography-Aware Retrieval-Augmented Correction for Zero-Shot Downscaling of AI Weather Forecasts**

*Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD 2027), San Jose, CA, USA*

Yaxin Song, Nanxi Chen*, Mingxuan Zhao, Xilei Lu, Mingyuan Zhang, Cheng Deng, Zexing Tao, Haodong Liu, and Lingbo Li

---

## Overview

**Geo-RAC** is a geography-aware retrieval-augmented post-processing framework for station-level downscaling of coarse gridded weather fields (e.g., FengWu AI forecasts and ECMWF HRES analysis fields) under both **warm-start** (same-station history) and **zero-shot cold-start** (unseen target stations without local archives) protocols.

For each station-level query, Geo-RAC executes three stages:
1. **Query Representation (`georac/retrieval.py`, `georac/ontology.py`)**: Extracts a local $9 \times 9$ gridded forecast patch (81-dim for `T2M`/`MSL`; 243-dim normalized `(U10, V10, T2M)` concatenation for wind) alongside a 15-dimensional station terrain descriptor $\mathbf{g}_s$.
2. **Four-Tier Geography-Aware Retrieval & Reranking (`georac/ontology.py`, `georac/ranker.py`)**: Restricts cross-station search via a four-tier geographic cascade (150 km local $\rightarrow$ 500 km hard ontology filter $\rightarrow$ 500 km soft geographic ranking $\rightarrow$ national ontology twins) and reranks retrieved analogs with a pointwise LightGBM cross-station compatibility model trained via 5-fold grouped cross-validation on historical archive records.
3. **Adaptive Neighbor Selection & Variable-Specific Correction (`georac/corrector.py`)**: Selects analogs within a learned score margin $\Delta$ up to $K_{\max}$, applies affine residual transfer (H3-B) for scalars (`T2M`, `MSL`), and applies two-stage direction blending plus along-/cross-stream rescaling for vector wind (`U10`, `V10`). Every corrected forecast retains its supporting historical analog list for case-level traceability.

> **Release Scope Note**: This repository provides a clean, self-contained **academic reference implementation** aligned with the methodology described in the KDD 2027 paper. To keep the public release lightweight, reproducible on a single CPU, and free of proprietary dependencies, the following production/internal components are intentionally omitted or simplified:
> - Distributed Milvus HNSW / HDFS infrastructure is replaced by an in-memory exact-L2 retriever (using archive-fitted $9 \times 9$ channel statistics and an optional configurable seasonal window `month_tolerance` in `configs/default.yaml`).
> - The reranker uses a standard single-model pointwise LightGBM regressor over core meteorological and terrain-ontology features, omitting production feature augmenters (e.g., MSL-gradient/gap augmenters) and regime-specialized wind rankers.
> - Both `first_non_empty` (Eq. 3) and `progressive_union` (minimum candidate pool size $N_{\min}$) geographic cascade modes are supported via `configs/default.yaml`.
> - Non-redistributable NMIC/CMA surface observations and proprietary high-resolution terrain-ontology generation pipelines are omitted; all normalization statistics, ranking models, and correction coefficients are estimated strictly on the historical archive and frozen before evaluation.

---

## Repository Structure

```text
Geo-RAC/
├── configs/
│   └── default.yaml                 # Paper-aligned default configuration (Table 1, §3.4-3.5, App. D)
├── data/
│   ├── README.md                    # Data provenance, Parquet schema, and ontology format
│   └── stations/
│       ├── stations_266.txt         # 266 historical archive WMO station IDs (NOAA ISD)
│       └── stations_1900.txt        # 1,900 disjoint cold-start station IDs for community auditing
├── georac/
│   ├── config.py                    # Dataclass configuration and YAML loader
│   ├── ontology.py                  # 15-dim terrain descriptor, H(g_q, g_s), phi(g_q, g_s), 4-tier cascade
│   ├── retrieval.py                 # Local exact-L2 analog retriever (scalar & wind channels)
│   ├── ranker.py                    # Pointwise LightGBM compatibility ranker & analytic baselines
│   ├── corrector.py                 # Adaptive selection, H3-B scalar transfer, Appendix D wind correction
│   ├── pipeline.py                  # Unified fit/predict pipeline & L0-L7 ablation ladder
│   └── metrics.py                   # Station-level RMSE and station-blocked bootstrap 95% CI
├── scripts/
│   ├── generate_synthetic_data.py   # Synthetic benchmark generator (no external data required)
│   ├── run_demo.py                  # End-to-end demo: warm/cold eval, L0-L7 ablation, bootstrap CI, traceability
│   └── evaluate.py                  # CLI for evaluating user-supplied aligned Parquet datasets
├── tests/
│   └── test_georac.py               # Unit and integration tests (including zero-leakage check)
├── LICENSE                          # Non-Commercial Academic Research License
├── pyproject.toml
└── requirements.txt
```

---

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

---

## Quickstart (Self-Contained Demo)

Run the end-to-end synthetic benchmark without any external database or proprietary observations:

```bash
python scripts/run_demo.py
```

This runs in under 30 seconds on CPU and outputs:
- Warm-start and cold-start RMSE comparisons across `T2M`, `MSL`, `U10`, and `V10`
- The `L0`–`L7` cold-start component ablation ladder (Table 4 structure)
- Station-blocked 95% bootstrap confidence intervals (Appendix F)
- A case-level analog traceability table for an individual cold-start query

To verify the unit and integration test suite:

```bash
pytest -q
```

---

## Evaluating on Aligned Datasets

If you have prepared aligned station-level Parquet files and a station ontology JSON matching the schema documented in [data/README.md](data/README.md), run:

```bash
# Example: generate synthetic Parquet/JSON inputs to inspect the expected format
python scripts/generate_synthetic_data.py --output-dir outputs/synthetic_data

# Run cold-start evaluation on T2M with station-blocked bootstrap CIs
python scripts/evaluate.py \
  --history outputs/synthetic_data/history_2025.parquet \
  --test outputs/synthetic_data/test_2026_cold.parquet \
  --ontology outputs/synthetic_data/ontology.json \
  --variable t2m \
  --protocol cold_start \
  --config configs/default.yaml \
  --output-dir outputs/eval_t2m

# Run the L0-L7 cold-start ablation ladder
python scripts/evaluate.py \
  --history outputs/synthetic_data/history_2025.parquet \
  --test outputs/synthetic_data/test_2026_cold.parquet \
  --ontology outputs/synthetic_data/ontology.json \
  --variable t2m \
  --ablation \
  --output-dir outputs/ablation_t2m
```

---

## Data Provenance & Ethical Statement

- **Public upstream sources**: Historical station observations (2025 archive, 266 stations) are drawn from the public [NOAA Integrated Surface Database (ISD)](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database). Gridded inputs come from ECMWF HRES analysis fields and FengWu AI forecasts under their respective open research licenses.
- **Non-redistributed evaluation observations**: 2026 surface evaluation observations from NMIC/CMA are not redistributed in this repository. In accordance with Section 5 of the paper, we release the WMO/CMA 5-digit station identifier lists ([stations_266.txt](data/stations/stations_266.txt) and [stations_1900.txt](data/stations/stations_1900.txt)) for community auditing.

---

## License

This repository is released under the **Geo-RAC Non-Commercial Academic Research License** (see [LICENSE](LICENSE)). Use for academic research, teaching, and reproducibility evaluation is permitted subject to the terms in `LICENSE`. Any commercial use requires prior written permission from the copyright holders.

---

## Citation

If you find Geo-RAC useful in your research, please cite:

```bibtex
@inproceedings{song2027georac,
  title     = {{Geo-RAC}: Geography-Aware Retrieval-Augmented Correction for Zero-Shot Downscaling of {AI} Weather Forecasts},
  author    = {Song, Yaxin and Chen, Nanxi and Zhao, Mingxuan and Lu, Xilei and Zhang, Mingyuan and Deng, Cheng and Tao, Zexing and Liu, Haodong and Li, Lingbo},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27)},
  year      = {2027},
  address   = {San Jose, CA, USA},
  publisher = {ACM},
  doi       = {10.1145/3862868.387165}
}
```
