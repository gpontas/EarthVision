# EarthVision

[![CI](https://github.com/gpontas/EarthVision/actions/workflows/ci.yml/badge.svg)](https://github.com/gpontas/EarthVision/actions/workflows/ci.yml)

**Do extra satellite bands help classify land cover, and does the gain hold in places the model hasn't seen?**

- Compared RGB (`B04, B03, B02`) with all 13 Sentinel-2 bands on 27,000 EuroSAT patches (`EuroSAT_MS` GeoTIFFs; image-level classification, not segmentation)
- Stratified random split (`N = 4,050`): `97.2%` accuracy with RGB, `98.5%` with 13 bands (`3` seeds)
- Unseen 25 km blocks (`N = 3,994`): `94.2%` with RGB, `97.1%` with 13 bands (`3` seeds)
- On every seed, one 25 km block (`EPSG:32633_26_181`) accounts for `53–56` of `55–63` RGB `PermanentCrop → River` errors and `1.34–1.46 pp` of the accuracy gain
- PyTorch, scikit-learn, Rasterio, Docker, GitHub Actions

![Held-out test Accuracy and Macro F1 across Random Forest and CNN models on Stratified Random and Spatial 25 km splits](results/figures/model_comparison_test.png)
*Figure 1. Held-out test Accuracy and Macro F1 across both splits. The y-axis is intentionally truncated (`0.65–1.02`) so `±1 SD` error bars (Stratified and Spatial 25 km CNNs, seeds `42–44`) and RGB vs MS gaps remain readable; Random Forest baselines (`seed = 42`) have no error bars.*

---

## Key Details & Evaluation Design

- **Task:** Whole-patch multi-class classification (10 land-cover classes per 64 × 64 patch). This repository does **not** perform pixel-level semantic segmentation.
- **Controlled spectral comparison:** Both RGB and 13-band models read from the **same** 13-band `uint16` GeoTIFF files in `EuroSAT_MS`. The separately distributed `EuroSAT_RGB` JPEGs are never used because 8-bit scaling and JPEG compression would confound the spectral comparison.
- **Evaluation:** Held-out test metrics are reported on both a primary **stratified random split** (`N = 4,050`) and a **spatially grouped 25 km native UTM split** (`N = 3,994`) to measure generalization to unseen 25 km blocks.

---

## Held-Out Test Results

All metrics come directly from [`results/test_summary.json`](results/test_summary.json). Both Stratified and Spatial 25 km CNN rows report `mean ± std` across seeds `42–44` (`n = 3`); Random Forest baselines are single-seed (`seed = 42`).

| Split | Model | Bands | Seeds | Test Accuracy | Macro F1 | MS − RGB (Acc / Macro F1) |
|---|---|---|---|---:|---:|---:|
| Stratified Random (`N = 4,050`) | Random Forest | RGB (`B04, B03, B02`) | `42` | `0.8007` | `0.7920` | — |
| Stratified Random (`N = 4,050`) | Random Forest | All 13 bands | `42` | `0.9119` | `0.9080` | `+11.11 pp` / `+11.60 pp` |
| Stratified Random (`N = 4,050`) | `EuroSATCNN` | RGB (`B04, B03, B02`) | `42–44` (`n=3`) | `0.9720 ± 0.0021` | `0.9712 ± 0.0022` | — |
| Stratified Random (`N = 4,050`) | `EuroSATCNN` | All 13 bands | `42–44` (`n=3`) | **`0.9848 ± 0.0007`** | **`0.9843 ± 0.0008`** | **`+1.28 ± 0.14 pp` / `+1.30 ± 0.15 pp`** *(paired)* |
| Spatial 25 km (`N = 3,994`) | Random Forest | RGB (`B04, B03, B02`) | `42` | `0.7414` | `0.7325` | — |
| Spatial 25 km (`N = 3,994`) | Random Forest | All 13 bands | `42` | `0.8440` | `0.8375` | `+10.27 pp` / `+10.50 pp` |
| Spatial 25 km (`N = 3,994`) | `EuroSATCNN` | RGB (`B04, B03, B02`) | `42–44` (`n=3`) | `0.9425 ± 0.0033` | `0.9400 ± 0.0035` | — |
| Spatial 25 km (`N = 3,994`) | `EuroSATCNN` | All 13 bands | `42–44` (`n=3`) | **`0.9714 ± 0.0071`** | **`0.9704 ± 0.0073`** | **`+2.89 ± 1.03 pp` / `+3.03 ± 1.08 pp`** *(paired)* |

*Note: All numbers are rounded to 4 decimals (2 decimals for percentage points). Exact full-precision values are stored in [`results/test_summary.json`](results/test_summary.json) and `results/runs/<run_id>/test_metrics.json`.*

### Per-Class Spectral Gain (CNN: 13-Band MS − RGB)

The 13-band model's largest gains on unseen 25 km blocks are on `PermanentCrop` and `River`. NIR is a likely reason, but this comparison does not isolate individual bands.

- **Largest Spatial 25 km gains (3-seed mean):** `PermanentCrop` **`+11.75 pp`**, `River` **`+10.99 pp`** (Stratified 3-seed means: `+3.11 pp` and `+3.14 pp`). **Caution:** one block (`EPSG:32633_26_181`) drives most of this jump on **every seed** — without it, the `PermanentCrop` F1 gain falls to `1.94–5.17 pp` and the `River` F1 gain falls to `4.28–5.19 pp` across seeds `42–44` (see [Error Analysis](#error-analysis--sample-predictions)).
- **Negative Spatial 25 km deltas (3-seed mean):** `Forest` **`-1.00 pp`**, `Highway` **`-0.38 pp`**, `Pasture` **`-0.19 pp`** *(on the 3-seed Stratified CNN all 10 classes are positive, including `Forest +0.29 pp`, `Highway +0.40 pp`, `Pasture +0.83 pp`)*.

![Paired per-class F1 delta for CNN 13-band MS minus RGB on Stratified Random and Spatial 25 km test splits](results/figures/per_class_f1_delta_test.png)
*Figure 2. Per-class F1 delta (13-band MS minus RGB, percentage points) for `EuroSATCNN`, sorted by Spatial 25 km gain.*

---

## Error Analysis & Sample Predictions

On the **unseen 25 km blocks** test split (`N = 3,994`, `seed = 42`), joining `cnn_rgb_spatial_seed42/test_predictions.csv` and `cnn_ms_spatial_seed42/test_predictions.csv` on `sample_id` gives:

- **MS right & RGB wrong:** `193` patches
- **RGB right & MS wrong:** `73` patches
- **Both right:** `3,687` patches
- **Both wrong:** `41` patches

Across **all 3 seeds**, the RGB CNN consistently confuses `PermanentCrop` with `River` in the same single 25 km block (`EPSG:32633_26_181`, `112` patches), while the 13-band CNN produces **`0`** `PermanentCrop → River` errors on every seed. Removing that single block reduces the accuracy gain sharply on every seed — and on `seed = 43`, the 95% whole-block bootstrap interval crosses zero:

| Seed (spatial test split, `N = 3,994`) | `PermanentCrop → River` RGB (in `EPSG:32633_26_181` / total) | MS | Acc gain: all blocks → w/o block (`pp`) | `PermanentCrop` F1 gain: all → w/o (`pp`) | `River` F1 gain: all → w/o (`pp`) | 95% block-bootstrap CI (`pp`, 5,000 draws) |
|---|---:|---:|---:|---:|---:|---:|
| `42` | `56 / 60` | `0` | `3.00` → `1.65` | `12.04` → `4.15` | `11.68` → `5.19` | `[0.88, 6.27]` |
| `43` | `53 / 55` | `0` | `1.80` → `0.46` | `9.60` → `1.94` | `10.61` → `4.47` | `[-0.48, 4.99]` |
| `44` | `56 / 63` | `0` | `3.86` → `2.40` | `13.61` → `5.17` | `10.70` → `4.28` | `[1.49, 7.36]` |

Reproduce these exact numbers with [`src/earthvision/block_analysis.py`](src/earthvision/block_analysis.py); outputs are saved in [`results/spatial_block_analysis.json`](results/spatial_block_analysis.json), [`results/spatial_block_analysis_seed43.json`](results/spatial_block_analysis_seed43.json), and [`results/spatial_block_analysis_seed44.json`](results/spatial_block_analysis_seed44.json). Each bootstrap interval resamples whole blocks with replacement (`seed = 0`) and does not include variation between training seeds.

![Paired True-Color RGB and NIR False-Color views of selected Spatial 25 km test disagreements](results/figures/rgb_vs_ms_disagreements_test.png)
*Figure 3. Selected unseen 25 km block test disagreements where 13-band MS succeeded and RGB failed (capped at 2 per true class). NIR False-Color (`B08/B04/B03`) is shown for visual contrast only and does not by itself isolate which bands drove the model's decision. Contains modified Copernicus Sentinel data [2015–2017].*

![Representative held-out test predictions across all 10 EuroSAT classes](results/figures/representative_predictions_test.png)
*Figure 4. Deterministic median-confidence correct held-out test patch per class from `cnn_ms_stratified_seed42`. Contains modified Copernicus Sentinel data [2015–2017].*

![Single-patch prediction card for River/River_1012.tif](results/figures/sample_prediction_card.png)
*Figure 5. End-to-end `python -m earthvision.predict` card on held-out test patch `River/River_1012.tif` (`River`: `95.3%`, runner-up `Highway`: `4.2%`, `PermanentCrop`: `0.2%`). Contains modified Copernicus Sentinel data [2015–2017].*

---

## Methodology & Leakage Prevention

- **Dataset verification ([`data/README.md`](data/README.md)):** All `27,000` GeoTIFFs verified directly with `rasterio` — 13 bands (`B01, B02, B03, B04, B05, B06, B07, B08, B09, B10, B11, B12, B8A`), `64 × 64` pixels, `uint16`, `0` non-finite files, `0` exact duplicate array hashes, non-null UTM CRS across 10 zones (`EPSG:32627`–`EPSG:32636`).
- **Frozen splits ([`data/splits/`](data/splits/)):** Generated once from `configs/splits_v1.json` (`seed = 42`) and reused across every run:
  - `stratified_random_v1.csv`: `18,900` train / `4,050` val / `4,050` test. Because EuroSAT patches cluster tightly, `50.07%` of `val` and `51.14%` of `test` lie `<1 km` from a training patch.
  - `spatial_utm25km_v1.csv`: two-stage `StratifiedGroupKFold` over `1,807` native UTM 25 km grid blocks (`1,244` train / `281` val / `282` test; `0` shared blocks): `19,012` train / `3,994` val / `3,994` test. Residual boundary proximity (`test → train`): `3` patches (`0.08%`) `<640 m` (`min 339.25 m`), median `9,392.27 m`. Because test blocks sit among training blocks at a median distance of `9.4 km`, this tests generalization to **unseen 25 km blocks**, not a completely separate geographic region.
- **Preprocessing & augmentation:** Train-only per-band standardization (`BandStandardizer`), $D_4$ dihedral flips/rotations (preserving reflectance values; no color jitter), and strict 13-band / `(64, 64)` GeoTIFF validation.
- **Models:**
  - *Classical baseline:* Per-band summary statistics (`mean`, `std`, `p10`, `p50`, `p90`) + `RandomForestClassifier` (`n_estimators = 200`).
  - *CNN:* From-scratch 4-stage strided `EuroSATCNN` (`channels = [32, 64, 128, 256]`, `convs_per_stage = 2`, deterministic `mean(dim=(2, 3))` global average pooling) trained without ImageNet pretraining so RGB and 13-band architectures remain strictly comparable. Checkpoints are saved/loaded with `weights_only=True`.
- **Locked test evaluation:** `train.py` reads only `train` and `val` splits. `evaluate.py` requires explicit `--split test --allow-test` and locks evaluation to the checkpoint's recorded `split_csv`.
- **CPU inference latency & git provenance:** See [`docs/benchmarks_and_provenance.md`](docs/benchmarks_and_provenance.md) (4 stratified latency runs with separate CNN vs RF scopes, plus exact training/evaluation commit provenance including `git_dirty` flags).
- **Technical decisions:** Logged in [`docs/decisions.md`](docs/decisions.md).

---

## Setup & Usage

Requires Python 3.10+. On Linux, Docker, and CI, install CPU-only PyTorch before `pyproject.toml` dependencies (`requirements.txt` is a pinned snapshot of the Windows / Python 3.14 development environment).

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
python -m pytest -q -m "not data"
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -e ".[dev]"
python -m pytest -q -m "not data"
```

*(Run `python -m pytest -q` after downloading EuroSAT into `data/raw/EuroSAT_MS` to include the dataset-backed test.)*

### Docker

The Dockerfile uses a single-stage `python:3.12-slim` image with CPU-only PyTorch, excludes raw datasets and `results/`, and runs as a non-root user.

```bash
docker build -t earthvision .

# Run tests that do not require the EuroSAT download
docker run --rm earthvision python -m pytest -q -m "not data" -o cache_dir=/tmp/.pytest_cache

# Run inference on a local GeoTIFF using read-only bind mounts
docker run --rm \
  -v "$(pwd)/data/raw:/app/data/raw:ro" \
  -v "$(pwd)/checkpoints:/app/checkpoints:ro" \
  earthvision python -m earthvision.predict \
    --checkpoint checkpoints/cnn_ms_stratified_seed42/best.pt \
    --input data/raw/EuroSAT_MS/River/River_1012.tif
```

### CLI Commands

```bash
# 1. Download EuroSAT_MS (see data/README.md for checksum verification)

# 2. Regenerate frozen splits (already committed in data/splits/)
python -m earthvision.splits --config configs/splits_v1.json

# 3. Train a baseline or CNN run (uses train/val only)
python -m earthvision.train --config configs/baseline_rgb_stratified.json
python -m earthvision.train --config configs/cnn_ms_stratified.json --seed 42

# 4. Evaluate a frozen checkpoint (defaults to --split val)
python -m earthvision.evaluate --checkpoint checkpoints/cnn_ms_stratified_seed42/best.pt --split test --allow-test

# 5. Reproduce the spatial block error concentration & bootstrap CI
python -m earthvision.block_analysis --output results/spatial_block_analysis.json --overwrite

# 6. Predict on GeoTIFF file(s) or directories and optionally render a prediction card
python -m earthvision.predict \
  --checkpoint checkpoints/cnn_ms_stratified_seed42/best.pt \
  --input data/raw/EuroSAT_MS/River/River_1012.tif \
  --save-figure results/figures/sample_prediction_card.png

# 7. Regenerate report comparison figures from frozen test artifacts
python -m earthvision.visualize \
  --summary results/test_summary.json \
  --runs-dir results/runs \
  --data-dir data/raw/EuroSAT_MS \
  --output-dir results/figures
```

---

## Repository Layout

```text
earthvision/
├── .github/workflows/ci.yml  # Ubuntu pytest + Docker build/test workflow
├── configs/                  # JSON configs for splits, RF baselines, and CNN runs
├── data/
│   ├── README.md             # Sources, licences, checksums, verified dataset facts
│   ├── splits/               # Committed frozen split CSVs + metadata
│   └── raw/                  # Downloaded GeoTIFFs (gitignored)
├── docs/
│   ├── benchmarks_and_provenance.md  # CPU latency table & git provenance details
│   └── decisions.md                  # Technical decision log
├── notebooks/exploration.ipynb       # Data exploration notebook (run locally with EuroSAT_MS)
├── results/
│   ├── figures/                        # Report comparison & sample prediction figures
│   ├── runs/<run_id>/                  # Per-run configs, metrics, predictions, confusion matrices
│   ├── spatial_block_analysis*.json    # Block concentration & bootstrap CI outputs (seeds 42–44)
│   └── test_summary.json               # Aggregated held-out test metrics and deltas (16 runs)
├── src/earthvision/                  # Installable package (splits, dataset, preprocessing,
│                                     # models, train, evaluate, predict, visualize, block_analysis)
├── tests/                            # Unit and integration tests (pytest)
├── Dockerfile
├── LICENSE
├── pyproject.toml
└── requirements.txt                  # Pinned Windows / Python 3.14 dev snapshot
```

---

## Limitations & Future Work

**Current limitations:**
- Random Forest baselines were run with a single seed (`seed = 42`), while both Stratified and Spatial 25 km CNN arms have 3 seeds (`42–44`).
- Nearly all `PermanentCrop → River` RGB errors on unseen 25 km blocks (`53–56` of `55–63` across seeds `42–44`) come from one block (`EPSG:32633_26_181`), making the overall and per-class unseen-block gain sensitive to that block (on `seed = 43`, the 95% block-bootstrap CI crosses zero: `[-0.48, 4.99] pp`).
- Three spatial `test` patches (`0.08%`) sit `<640 m` from a training patch across UTM block borders (documented in `data/splits/splits_metadata.json`).
- Training and latency benchmarks were executed on CPU only (initial 12 runs on Windows 11 with `torch 2.15.0+cpu`; Spatial CNN seeds `43–44` in WSL 2 Linux with `torch 2.16.0+cpu`).
- Coverage is limited to a single European-focused dataset (patch centroids span latitude `[27.9671°, 65.2378°]`, longitude `[-20.9939°, 33.5290°]`).
- EuroSAT assigns a single label per 64 × 64 patch; remaining MS errors commonly involve mixed land-cover patches (e.g., riverbanks with roads or crops) or spectrally similar canopies (`Forest` / `Pasture`).

**Future work:**
- A band-ablation experiment (`RGB + NIR`, removing atmospheric bands `B01`/`B09`/`B10`) to separate individual band contributions.
- Scaling to multi-label, larger Sentinel-1/Sentinel-2 benchmarks such as **reBEN / BigEarthNet v2.0**.
- Pixel-level cloud and cloud-shadow segmentation on Sentinel-2 using **CloudSEN12+**.

---

## How This Was Built

I built this project with an AI coding assistant (Google Antigravity), which wrote most of the code. I approved the design of each component and checked the results.

---

## Attribution & Licence

- **Upstream Sentinel-2 data:**
  > Contains modified Copernicus Sentinel data [2015–2017]
- **Dataset citations (EuroSAT, MIT licence, Zenodo record 7711810):**
  - P. Helber, B. Bischke, A. Dengel, D. Borth. *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.* IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2019.
  - P. Helber, B. Bischke, A. Dengel. *Introducing EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.* IGARSS 2018, pp. 204–207.
- **Code licence:** [MIT License](LICENSE)
