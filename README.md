# Geo-RAC: Geography-Aware Retrieval-Augmented Correction for Zero-Shot Downscaling of AI Weather Forecasts

[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-yellow.svg)](https://www.python.org/)

Official **Reference Implementation** of **Geo-RAC**:

> **Geo-RAC: Geography-Aware Retrieval-Augmented Correction for Zero-Shot Downscaling of AI Weather Forecasts**  
> Yaxin Song, Nanxi Chen\*, Mingxuan Zhao, Xilei Lu, Mingyuan Zhang, Cheng Deng, Zexing Tao, Haodong Liu, and Lingbo Li.  
> *Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '27).*

---

## Scope of This Reference Implementation

This repository provides the official reference implementation of Geo-RAC. It illustrates the core retrieval, reranking, and correction procedures using representative default settings and a NumPy retrieval backend. The released configuration is intended for method inspection and experimentation. Exact reproduction of the paper's benchmark scores requires the corresponding evaluation data and experimental settings. Restricted station observations are not redistributed.

### Implementation Notes & Explicit Scope Differences
- **Retrieval backend & distance metric**: Defaults to exact batched squared-L2 retrieval via `georac/backends/numpy_backend.py` (`||x_i - x_q||_2^2`), which requires no external vector-database service; an optional `MilvusBackend` HNSW adapter (`georac/backends/milvus_backend.py`) is provided for deployment integration. In wind IDW weighting (`wind_idw_power`), raising squared L2 distance to `-p` corresponds to Euclidean distance raised to `-2p`.
- **Meteorological reranking descriptors**: Uses $9 \times 9$ local spatial patch summary/gradient features across all channels plus query-vs-candidate MSL-gradient similarity. No separate $15 \times 15$ synoptic patch input is required or included in this reference release.
- **Geographic feature scaling**: Continuous terrain descriptors are Min-Max normalized from historical archive statistics when computing soft geographic distance $\phi$ (Tier 2–4). Hard ontology filters (`Δelev <= 500 m`, `ΔRIX <= 0.3`, `Δwater <= 0.4`) and the tree-based LightGBM ranker operate on physical scales (monotonic linear scaling is invariant for decision trees).
- **Default hyperparameters**: Uses representative single-pass defaults (`configs/default_hres.yaml`, `configs/default_fengwu.yaml`) without exhaustive production hyperparameter grid search.

---

## Framework Overview

1. **Query & Terrain Representation (§3.1–3.2, Eq. 1)**: Encodes each station with a 15-dimensional terrain ontology $\mathbf{g}_s$ and extracts local $9 \times 9$ forecast patches (81-dim for `T2M`/`MSL`, 243-dim archive-normalized joint `[U10, V10, T2M]` for wind).
2. **Four-Tier Geography-Aware Retrieval (§3.3, Eqs. 2–3, Table 1)**:
   - *Warm-start*: Same-station historical retrieval with $\pm 7$-day exclusion during training.
   - *Zero-shot cold-start*: Progressive four-tier cascade (`Tier 1 ≤ 150 km` → `Tier 2 ≤ 500 km + hard ontology filter` → `Tier 3 ≤ 500 km soft terrain distance φ` → `Tier 4 national ontology twins`; empty pools fall back to raw forecasts per §3.6).
3. **Learned Cross-Station Reranking & Analytical Correction (§3.4–3.5, Eqs. 4–9)**:
   - 5-fold GroupKFold pointwise LightGBM reranker (absolute observation error for scalars; Euclidean 2D vector observation error for wind) with per-fold feature and label isolation.
   - Adaptive neighbor selection ($\min K = 1$, relative margin $\Delta$, cap $K_{\max}$).
   - Analytical correction: unweighted residual transfer (Eq. 5) for `T2M`/`MSL`, and two-stage direction blending + orthogonal along-/cross-stream component rescaling (Eqs. 6–9) for `U10`/`V10`.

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

## Quickstart (Synthetic Demo & Tests)

Verify the complete two-stage pipeline (`Fit & Freeze` → `Blind Eval`) across both warm-start and disjoint cold-start protocols (`T2M`, `MSL`, and `Wind`) on synthetic data:

```bash
python examples/synthetic_demo.py
```

Run the unit test suite:
```bash
pytest -v
```

---

## Running on Custom Datasets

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
│   ├── default_hres.yaml          # Representative HRES configuration
│   └── default_fengwu.yaml        # Representative FengWu configuration
├── data/
│   └── README.md                  # Public data sources & Parquet/JSON data contract
├── examples/
│   └── synthetic_demo.py          # Synthetic end-to-end demo (T2M, MSL, Wind)
├── georac/
│   ├── ontology.py                # Eq. 1 15-dim terrain ontology & §3.1 normalization
│   ├── retrieval.py               # Eqs. 2-3 four-tier cascade & retrieval orchestration
│   ├── reranker.py                # §3.4 Eq. 4 5-fold GroupKFold LightGBM LTR
│   ├── correction.py              # §3.4 adaptive-K (min_k=1) & §3.5 Eqs. 5-9
│   ├── pipeline.py                # §3.6 two-stage fit/freeze -> blind eval
│   └── backends/
│       ├── base.py                # Abstract VectorBackend interface
│       ├── numpy_backend.py       # Default exact squared-L2 backend
│       └── milvus_backend.py      # Optional Milvus HNSW adapter
├── scripts/
│   └── run_georac.py              # CLI entrypoint
├── tests/
│   └── test_georac.py             # Unit & regression tests
├── LICENSE                        # Apache-2.0 (full official text)
├── pyproject.toml
└── requirements.txt
```

---

## Citation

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
