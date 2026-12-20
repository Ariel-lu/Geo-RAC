# Geo-RAC: Geography-Aware Retrieval-Augmented Correction for Zero-Shot Downscaling of AI Weather Forecasts

[![Conference](https://img.shields.io/badge/KDD-2027%20Accepted-blue.svg)](https://kdd.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-yellow.svg)](https://www.python.org/)

Official **Reference Implementation** for the KDD 2027 paper:

> **Geo-RAC: Geography-Aware Retrieval-Augmented Correction for Zero-Shot Downscaling of AI Weather Forecasts**  
> Yaxin Song, Nanxi Chen\*, Mingxuan Zhao, Xilei Lu, Mingyuan Zhang, Cheng Deng, Zexing Tao, Haodong Liu, and Lingbo Li.  
> *Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '27).*

---

## Overview

**Geo-RAC** shifts station-level meteorological downscaling from parameter-absorbed black-box regression to **explicitly retrieved, case-level traceable analog correction**:

1. **Query & Terrain Representation (§3.1–3.2, Eq. 1)**: Encodes each station with a 15-dimensional terrain ontology $\mathbf{g}_s$ and extracts local $9 \times 9$ meteorological forecast patches (81-dim for `T2M`/`MSL`, 243-dim normalized joint `[U10, V10, T2M]` for wind).
2. **Four-Tier Geography-Aware Retrieval (§3.3, Eqs. 2–3, Table 1)**:
   - *Warm-start*: Same-station historical retrieval with $\pm 7$-day exclusion during training.
   - *Zero-shot cold-start*: Progressive four-tier cascade (`Tier 1 ≤ 150 km` → `Tier 2 ≤ 500 km + hard ontology filter` → `Tier 3 ≤ 500 km soft terrain distance φ` → `Tier 4 national ontology twins`; empty pools fall back to raw forecasts per §3.6).
3. **Learned Cross-Station Reranking & Analytical Correction (§3.4–3.5, Eqs. 4–9)**:
   - 5-fold GroupKFold pointwise LightGBM reranker with per-fold feature/label isolation.
   - Adaptive neighbor selection ($\min K = 1$, relative margin $\Delta$, cap $K_{\max}$).
   - Variable-specific analytical correction: unweighted residual transfer (Eq. 5) for `T2M`/`MSL`, and two-stage direction blending + orthogonal along-/cross-stream component rescaling (Eqs. 6–9) for `U10`/`V10`.

---

## Scope of This Reference Implementation

This repository provides a **clean, canonical, paper-verbatim reference implementation** designed for readability, community auditing, and zero-dependency reproducibility:

- **Exact Paper Equations**: Implements Eq. 1 (15-dim ontology), Eqs. 2–3 (four-tier cascade), Eq. 4 (5-fold GroupKFold LTR), Eq. 5 (unweighted arithmetic residual transfer), Eqs. 6–9 (orthogonal wind correction), and §3.6 physical two-stage `fit` → `eval` freezing.
- **Canonical Default Hyperparameters**: Uses clean default hyperparameters (`configs/default_hres.yaml`, `configs/default_fengwu.yaml`) without production-specific exhaustive grid search or deployment heuristics, so exact numbers on custom datasets may vary slightly from the tuned benchmark tables in the paper.
- **Pluggable Vector Backends**: Defaults to a zero-dependency exact NumPy L2 backend (`georac/backends/numpy_backend.py`) for instant reproducibility, while providing an optional `MilvusBackend` adapter (`georac/backends/milvus_backend.py`) matching the Milvus HNSW deployment described in §3.2 and §4.1.

---

## Installation

```bash
git clone https://github.com/Ariel-lu/Geo-RAC.git
cd Geo-RAC
pip install -e .
```

Optional dependencies:
```bash
pip install -e ".[milvus]"   # For Milvus HNSW backend
pip install -e ".[dev]"      # For running pytest suite
```

---

## Quickstart (Zero-Data Synthetic Demo)

Verify the complete two-stage pipeline (`Fit & Freeze` → `Blind Eval`) across both warm-start and disjoint cold-start protocols (`T2M` and `Wind`) in under 15 seconds:

```bash
python examples/synthetic_demo.py
```

Run the unit test suite:
```bash
pytest -v
```

---

## Running on Real Datasets

Prepare your dataset following [`data/README.md`](data/README.md), then execute the physical two-stage protocol:

```bash
# Phase 1: Fit & freeze all models/parameters strictly on the historical archive
python scripts/run_georac.py \
  --config configs/default_hres.yaml \
  --data-root /path/to/data \
  --model-dir artifacts/hres_models \
  --stage fit

# Phase 2: Blind evaluation on held-out test queries using frozen artifacts only
python scripts/run_georac.py \
  --config configs/default_hres.yaml \
  --data-root /path/to/data \
  --model-dir artifacts/hres_models \
  --output-json artifacts/hres_results.json \
  --stage eval
```

---

## Repository Structure

```text
Geo-RAC/
├── configs/
│   ├── default_hres.yaml          # Canonical HRES configuration
│   └── default_fengwu.yaml        # Canonical FengWu configuration
├── data/
│   └── README.md                  # Public data sources & Parquet/JSON schemas
├── examples/
│   └── synthetic_demo.py          # Zero-data 1-click end-to-end demo
├── georac/
│   ├── ontology.py                # Eq. 1 15-dim terrain ontology & §3.1 normalization
│   ├── retrieval.py               # Eqs. 2-3 four-tier cascade & retrieval orchestration
│   ├── reranker.py                # §3.4 Eq. 4 5-fold GroupKFold LightGBM LTR
│   ├── correction.py              # §3.4 adaptive-K (min_k=1) & §3.5 Eqs. 5-9
│   ├── pipeline.py                # §3.6 two-stage fit/freeze -> blind eval
│   └── backends/
│       ├── base.py                # Abstract VectorBackend interface
│       ├── numpy_backend.py       # Default zero-dependency exact L2 backend
│       └── milvus_backend.py      # Optional Milvus HNSW adapter
├── scripts/
│   └── run_georac.py              # CLI entrypoint
├── tests/
│   └── test_georac.py             # Unit tests (cascade, self-exclusion, Eqs. 5-9)
├── LICENSE                        # Apache-2.0
├── pyproject.toml
└── requirements.txt
```

---

## Citation

If you find this repository helpful in your research, please cite:

```bibtex
@inproceedings{song2027georac,
  title     = {Geo-RAC: Geography-Aware Retrieval-Augmented Correction for Zero-Shot Downscaling of AI Weather Forecasts},
  author    = {Song, Yaxin and Chen, Nanxi and Zhao, Mingxuan and Lu, Xilei and Zhang, Mingyuan and Deng, Cheng and Tao, Zexing and Liu, Haodong and Li, Lingbo},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '27)},
  year      = {2027}
}
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).
