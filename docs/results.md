# Detailed Results, Methodology & Reference

Full experimental tables, figures, methodology, setup commands, and repository layout moved out of the top-level [`README.md`](../README.md). For CPU inference latency benchmarks and git provenance, see [`docs/benchmarks_and_provenance.md`](benchmarks_and_provenance.md).

---

## Held-Out Test Results (All 22 Runs)

Group means/SDs and RGB-vs-13-band comparisons come directly from [`results/test_summary.json`](../results/test_summary.json); paired ablation deltas and block-level counts come from saved `test_metrics.json`, `test_predictions.csv`, and `results/spatial_block_analysis*.json`. All CNN rows (including band ablation arms) report `mean ± std` across seeds `42–44` (`n = 3`); Random Forest baselines are single-seed (`seed = 42`).

| Split | Model | Bands | Seeds | Test Accuracy | Macro F1 | MS − RGB (Acc / Macro F1) |
|---|---|---|---|---:|---:|---:|
| Stratified Random (`N = 4,050`) | Random Forest | RGB (`B04, B03, B02`) | `42` | `0.8007` | `0.7920` | — |
| Stratified Random (`N = 4,050`) | Random Forest | All 13 bands | `42` | `0.9119` | `0.9080` | `+11.11 pp` / `+11.60 pp` |
| Stratified Random (`N = 4,050`) | `EuroSATCNN` | RGB (`B04, B03, B02`) | `42–44` (`n=3`) | `0.9720 ± 0.0021` | `0.9712 ± 0.0022` | — |
| Stratified Random (`N = 4,050`) | `EuroSATCNN` | All 13 bands | `42–44` (`n=3`) | **`0.9848 ± 0.0007`** | **`0.9843 ± 0.0008`** | **`+1.28 ± 0.14 pp` / `+1.30 ± 0.15 pp`** *(paired)* |
| Spatial 25 km (`N = 3,994`) | Random Forest | RGB (`B04, B03, B02`) | `42` | `0.7414` | `0.7325` | — |
| Spatial 25 km (`N = 3,994`) | Random Forest | All 13 bands | `42` | `0.8440` | `0.8375` | `+10.27 pp` / `+10.50 pp` |
| Spatial 25 km (`N = 3,994`) | `EuroSATCNN` | RGB (`B04, B03, B02`) | `42–44` (`n=3`) | `0.9425 ± 0.0033` | `0.9400 ± 0.0035` | — |
| Spatial 25 km (`N = 3,994`) | `EuroSATCNN` | RGB + NIR (`4` bands) | `42–44` (`n=3`) | `0.9504 ± 0.0195` | `0.9497 ± 0.0201` | `+0.79 ± 2.23 pp` / `+0.97 ± 2.30 pp` *(paired)* |
| Spatial 25 km (`N = 3,994`) | `EuroSATCNN` | No Atmos (`10` bands) | `42–44` (`n=3`) | **`0.9721 ± 0.0019`** | **`0.9712 ± 0.0019`** | **`+2.96 ± 0.48 pp` / `+3.12 ± 0.51 pp`** *(paired)* |
| Spatial 25 km (`N = 3,994`) | `EuroSATCNN` | All 13 bands | `42–44` (`n=3`) | `0.9714 ± 0.0071` | `0.9704 ± 0.0073` | `+2.89 ± 1.03 pp` / `+3.03 ± 1.08 pp` *(paired)* |

![Held-out test Accuracy and Macro F1 across Random Forest and CNN models on Stratified Random and Spatial 25 km splits](../results/figures/model_comparison_test.png)
*Figure 1. Held-out test Accuracy and Macro F1 across both splits. The y-axis is intentionally truncated (`0.65–1.02`) so `±1 SD` error bars (Stratified and Spatial 25 km CNNs, seeds `42–44`) and RGB vs MS gaps remain readable; Random Forest baselines (`seed = 42`) have no error bars.*

---

## Band Ablation (Spatial 25 km Split, 3 Seeds)

To isolate which Sentinel-2 bands drive the unseen-block gain, two intermediate band subsets were trained with identical architecture, hyperparameters, and seeds (`42–44`) on `spatial_utm25km_v1.csv` (`N = 3,994`): `configs/cnn_rgbnir_spatial.json` (`B04, B03, B02, B08`) and `configs/cnn_noatmos_spatial.json` (10 bands, excluding the three 60 m atmospheric bands `B01, B09, B10`).

![Band ablation on unseen 25 km blocks comparing RGB, RGB+NIR, No Atmos (10 bands), and All MS (13 bands)](../results/figures/band_ablation_spatial.png)
*Figure 2. Spatial 25 km CNN held-out test Accuracy and Macro F1 across 4 band subsets (`mean ± 1 SD`, seeds `42–44`).*

| Band subset | Seed `42` (acc / best ep) | Seed `43` (acc / best ep) | Seed `44` (acc / best ep) | Mean Acc ± SD | `PermanentCrop → River` in block `181` | Total errors in block `181` (`n = 112`) |
|---|---:|---:|---:|---:|---:|---:|
| RGB (`3` bands) | `0.9414` (`25/25`) | `0.9462` (`25/25`) | `0.9399` (`21/25`) | `0.9425 ± 0.0033` | `56, 53, 56` | `59, 56, 63` |
| RGB + NIR (`4` bands) | `0.9675` (`25/25`) | `0.9291` (`08/15`) | `0.9547` (`25/25`) | `0.9504 ± 0.0195` | **`0, 0, 0`** | `9, 25, 18` |
| No Atmos (`10` bands) | `0.9740` (`25/25`) | `0.9702` (`22/25`) | `0.9722` (`24/25`) | **`0.9721 ± 0.0019`** | **`0, 0, 0`** | `18, 27, 4` |
| All MS (`13` bands) | `0.9715` (`20/25`) | `0.9642` (`21/25`) | `0.9785` (`24/25`) | `0.9714 ± 0.0071` | **`0, 0, 0`** | `3, 2, 2` |

Key observations:
- **NIR (`B08`) eliminates the `PermanentCrop → River` confusion:** adding only `B08` drops `PermanentCrop → River` errors in `EPSG:32633_26_181` from `53–56` to **`0`** on every seed (`0, 0, 1` across the entire test set) and lifts 3-seed mean `River` F1 from `0.8768` to `0.9793` (vs `0.9867` for all 13 bands).
- **NIR alone is unstable across seeds:** `cnn_rgbnir_spatial_seed43` early-stopped at epoch `8/15` (`0.9291`, `-1.70 pp` below RGB). Adding the red-edge and SWIR bands (`10` bands) recovers `AnnualCrop` (`0.9049 → 0.9432`), `HerbaceousVegetation` (`0.9174 → 0.9675`), `Pasture` (`0.9208 → 0.9555`), and `PermanentCrop` (`0.9015 → 0.9290`).
- **60 m atmospheric bands (`B01, B09, B10`) add no mean accuracy gain:** paired `10b − 13b` is `+0.08 ± 0.63 pp` acc (`+0.09 ± 0.64 pp` F1), and `10b` shows lower seed-to-seed variance (`SD = 0.0019` vs `0.0071`). All three `10b` seeds yield 95% block-bootstrap CIs strictly above zero vs RGB (`[1.61, 5.62]`, `[1.12, 4.07]`, and `[0.98, 6.61] pp`; `5,000` draws, `seed = 0`, saved in [`spatial_block_analysis_noatmos_seed42.json`](../results/spatial_block_analysis_noatmos_seed42.json), [`seed43`](../results/spatial_block_analysis_noatmos_seed43.json), and [`seed44`](../results/spatial_block_analysis_noatmos_seed44.json)). There is a class-level trade-off: `13b` leads on `PermanentCrop` (`0.9567` vs `0.9290`) and `AnnualCrop` (`0.9639` vs `0.9432`), and made fewer errors inside block `EPSG:32633_26_181` (`2–3` vs `4–27` for `10b`, mostly `PermanentCrop → AnnualCrop`: `18, 25, 4`), while `10b` leads on `Pasture` (`0.9555` vs `0.9348`) and `Forest` (`0.9847` vs `0.9692`).

---

## Per-Class Spectral Gain (CNN: 13-Band MS − RGB)

The 13-band model's largest gains on unseen 25 km blocks are on `PermanentCrop` and `River`. As the [band ablation above](#band-ablation-spatial-25-km-split-3-seeds) shows, adding `B08` (NIR) alone eliminates the `PermanentCrop → River` confusion and captures most of the `River` F1 gain (`0.8768 → 0.9793`).

- **Largest Spatial 25 km gains (3-seed mean):** `PermanentCrop` **`+11.75 pp`**, `River` **`+10.99 pp`** (Stratified 3-seed means: `+3.11 pp` and `+3.14 pp`). **Caution:** one block (`EPSG:32633_26_181`) drives most of this jump on **every seed** — without it, the `PermanentCrop` F1 gain falls to `1.94–5.17 pp` and the `River` F1 gain falls to `4.28–5.19 pp` across seeds `42–44`.
- **Negative Spatial 25 km deltas (3-seed mean):** `Forest` **`-1.00 pp`**, `Highway` **`-0.38 pp`**, `Pasture` **`-0.19 pp`** *(on the 3-seed Stratified CNN all 10 classes are positive, including `Forest +0.29 pp`, `Highway +0.40 pp`, `Pasture +0.83 pp`)*.

![Paired per-class F1 delta for CNN 13-band MS minus RGB on Stratified Random and Spatial 25 km test splits](../results/figures/per_class_f1_delta_test.png)
*Figure 3. Per-class F1 delta (13-band MS minus RGB, percentage points) for `EuroSATCNN`, sorted by Spatial 25 km gain.*

---

## Spatial Block Error Analysis

Across all 3 seeds, the RGB CNN consistently confuses `PermanentCrop` with `River` in the same single 25 km block (`EPSG:32633_26_181`, `112` patches), while the 13-band CNN produces **`0`** `PermanentCrop → River` errors on every seed. Removing that single block reduces the accuracy gain sharply on every seed — and on `seed = 43`, the 95% whole-block bootstrap interval crosses zero:

| Seed (spatial test split, `N = 3,994`) | `PermanentCrop → River` RGB (in `EPSG:32633_26_181` / total) | MS | Acc gain: all blocks → w/o block (`pp`) | `PermanentCrop` F1 gain: all → w/o (`pp`) | `River` F1 gain: all → w/o (`pp`) | 95% block-bootstrap CI (`pp`, 5,000 draws) |
|---|---:|---:|---:|---:|---:|---:|
| `42` | `56 / 60` | `0` | `3.00` → `1.65` | `12.04` → `4.15` | `11.68` → `5.19` | `[0.88, 6.27]` |
| `43` | `53 / 55` | `0` | `1.80` → `0.46` | `9.60` → `1.94` | `10.61` → `4.47` | `[-0.48, 4.99]` |
| `44` | `56 / 63` | `0` | `3.86` → `2.40` | `13.61` → `5.17` | `10.70` → `4.28` | `[1.49, 7.36]` |

Reproduced from saved predictions by [`src/earthvision/block_analysis.py`](../src/earthvision/block_analysis.py) → [`results/spatial_block_analysis.json`](../results/spatial_block_analysis.json), [`results/spatial_block_analysis_seed43.json`](../results/spatial_block_analysis_seed43.json), and [`results/spatial_block_analysis_seed44.json`](../results/spatial_block_analysis_seed44.json). Each bootstrap interval resamples whole blocks with replacement (`seed = 0`) and excludes variation between training seeds.

On `seed = 42`, joining `cnn_rgb_spatial_seed42/test_predictions.csv` and `cnn_ms_spatial_seed42/test_predictions.csv` on `sample_id` gives `193` MS-right / RGB-wrong, `73` RGB-right / MS-wrong, `3,687` both right, and `41` both wrong.

![Paired True-Color RGB and NIR False-Color views of selected Spatial 25 km test disagreements](../results/figures/rgb_vs_ms_disagreements_test.png)
*Figure 4. Selected unseen 25 km block test disagreements where 13-band MS succeeded and RGB failed (capped at 2 per true class). NIR False-Color (`B08/B04/B03`) is shown for visual contrast only and does not isolate which bands drove the model's decision. Contains modified Copernicus Sentinel data [2015–2017].*

![Representative held-out test predictions across all 10 EuroSAT classes](../results/figures/representative_predictions_test.png)
*Figure 5. Deterministic median-confidence correct held-out test patch per class from `cnn_ms_stratified_seed42`. Contains modified Copernicus Sentinel data [2015–2017].*

![Single-patch prediction card for River/River_1012.tif](../results/figures/sample_prediction_card.png)
*Figure 6. End-to-end `python -m earthvision.predict` card on held-out test patch `River/River_1012.tif` (`River`: `95.3%`, runner-up `Highway`: `4.2%`, `PermanentCrop`: `0.2%`). Contains modified Copernicus Sentinel data [2015–2017].*

---

## Methodology & Leakage Prevention

- **Dataset verification ([`data/README.md`](../data/README.md)):** All `27,000` GeoTIFFs verified directly with `rasterio` — 13 bands (`B01, B02, B03, B04, B05, B06, B07, B08, B09, B10, B11, B12, B8A`), `64 × 64` pixels, `uint16`, `0` non-finite files, `0` exact duplicate array hashes, non-null UTM CRS across 10 zones (`EPSG:32627`–`EPSG:32636`).
- **Frozen splits ([`data/splits/`](../data/splits/)):** Generated once from `configs/splits_v1.json` (`seed = 42`) and reused across every run:
  - `stratified_random_v1.csv`: `18,900` train / `4,050` val / `4,050` test. Because EuroSAT patches cluster tightly, `50.07%` of `val` and `51.14%` of `test` lie `<1 km` from a training patch.
  - `spatial_utm25km_v1.csv`: two-stage `StratifiedGroupKFold` over `1,807` native UTM 25 km grid blocks (`1,244` train / `281` val / `282` test; `0` shared blocks): `19,012` train / `3,994` val / `3,994` test. Residual boundary proximity (`test → train`): `3` patches (`0.08%`) `<640 m` (`min 339.25 m`), median `9,392.27 m`.
- **Preprocessing & augmentation:** Train-only per-band standardization (`BandStandardizer`), $D_4$ dihedral flips/rotations (preserving reflectance values; no color jitter), and strict 13-band / `(64, 64)` GeoTIFF validation.
- **Models:**
  - *Classical baseline:* Per-band summary statistics (`mean`, `std`, `p10`, `p50`, `p90`) + `RandomForestClassifier` (`n_estimators = 200`).
  - *CNN:* From-scratch 4-stage strided `EuroSATCNN` (`channels = [32, 64, 128, 256]`, `convs_per_stage = 2`, deterministic `mean(dim=(2, 3))` global average pooling) trained without ImageNet pretraining so RGB and 13-band architectures remain strictly comparable. Checkpoints are saved/loaded with `weights_only=True`.
- **Locked test evaluation:** `train.py` reads only `train` and `val` splits. `evaluate.py` requires explicit `--split test --allow-test` and locks evaluation to the checkpoint's recorded `split_csv`.
- **Technical decisions:** Logged in [`docs/decisions.md`](decisions.md).

---

## Setup, Docker & CLI Reference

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

### Docker

Single-stage `python:3.12-slim` image with CPU-only PyTorch, non-root user, raw data and `results/` excluded:

```bash
docker build -t earthvision .

# Run non-data tests inside the container
docker run --rm earthvision python -m pytest -q -m "not data" -o cache_dir=/tmp/.pytest_cache

# Run inference on a local GeoTIFF via read-only bind mounts
docker run --rm \
  -v "$(pwd)/data/raw:/app/data/raw:ro" \
  -v "$(pwd)/checkpoints:/app/checkpoints:ro" \
  earthvision python -m earthvision.predict \
    --checkpoint checkpoints/cnn_ms_stratified_seed42/best.pt \
    --input data/raw/EuroSAT_MS/River/River_1012.tif
```

### Pretrained Weights & Sample Patches (`v1.0.0`)

Pretrained spatial CNN checkpoints (`seed = 42`, `spatial_utm25km_v1.csv`) and 5 sample EuroSAT GeoTIFF patches (`PermanentCrop_1940.tif`, `River_1012.tif`, `AnnualCrop_1627.tif`, `Residential_2589.tif`, `Forest_321.tif`, with MIT and Copernicus attribution) are attached to the [v1.0.0 release](https://github.com/gpontas/EarthVision/releases/tag/v1.0.0):

- `cnn_rgb_spatial_seed42_best.pt` (`4,725,029` B, SHA-256 `5235cae57fc79c694249ea86b1c567db39e5cf4635253cc4a000c415a1e34bf3`)
- `cnn_ms_spatial_seed42_best.pt` (`4,736,933` B, SHA-256 `7b2e77760b160be39457263f421bb89bf462698d84c35e58837720b802c6a76b`)
- `sample_patches.zip` (`406,752` B, SHA-256 `90116109166878bc638020d8d018d4ebc51a8730d31e97709eb4a0295f161623`)

```bash
# Download release assets (authenticated via gh while repo is private; direct URLs work once public)
gh release download v1.0.0 --repo gpontas/EarthVision --dir demo_v1
python -m zipfile -e demo_v1/sample_patches.zip demo_v1
python -m earthvision.predict --checkpoint demo_v1/cnn_rgb_spatial_seed42_best.pt --input demo_v1/sample_patches/PermanentCrop_1940.tif
python -m earthvision.predict --checkpoint demo_v1/cnn_ms_spatial_seed42_best.pt --input demo_v1/sample_patches/PermanentCrop_1940.tif

# Optional interactive Streamlit demo
pip install -e ".[demo]"
streamlit run app.py
```

### Full CLI Commands

```bash
# 1. Download EuroSAT_MS (see data/README.md for checksum verification)

# 2. Regenerate frozen splits (already committed in data/splits/)
python -m earthvision.splits --config configs/splits_v1.json

# 3. Train a baseline or CNN run (uses train/val only)
python -m earthvision.train --config configs/baseline_rgb_stratified.json
python -m earthvision.train --config configs/cnn_ms_stratified.json --seed 42

# 4. Evaluate a frozen checkpoint (defaults to --split val)
python -m earthvision.evaluate --checkpoint checkpoints/cnn_ms_stratified_seed42/best.pt --split test --allow-test

# 5. Rebuild aggregated held-out test summary across all runs
python -m earthvision.summarize --runs-dir results/runs --split test --output results/test_summary.json --overwrite

# 6. Reproduce spatial block error concentration & bootstrap CI
python -m earthvision.block_analysis --output results/spatial_block_analysis.json --overwrite

# 7. Predict on GeoTIFF file(s) or directories and optionally render a prediction card
python -m earthvision.predict \
  --checkpoint checkpoints/cnn_ms_stratified_seed42/best.pt \
  --input data/raw/EuroSAT_MS/River/River_1012.tif \
  --save-figure results/figures/sample_prediction_card.png

# 8. Regenerate all report figures (including hero image & spatial block error map)
python -m earthvision.visualize \
  --summary results/test_summary.json \
  --runs-dir results/runs \
  --data-dir data/raw/EuroSAT_MS \
  --output-dir results/figures \
  --include-hero-and-map \
  --split-csv data/splits/spatial_utm25km_v1.csv \
  --overwrite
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
│   ├── benchmarks_and_provenance.md  # Historical CPU latency notes & git provenance
│   ├── decisions.md                  # Technical decision log
│   ├── results.md                    # This file (full tables, figures, CLI reference)
│   └── what_i_learned.md             # First-person project reflections
├── notebooks/exploration.ipynb       # Executed exploration notebook with saved outputs
├── results/
│   ├── exploration/                  # Exploration plots
│   ├── figures/                      # Report comparison, hero & error-map figures
│   ├── runs/<run_id>/                # Per-run configs, metrics, predictions, confusion matrices
│   ├── spatial_block_analysis*.json  # Block concentration & bootstrap CI outputs (seeds 42–44)
│   └── test_summary.json             # Aggregated held-out test metrics and deltas (22 runs)
├── src/earthvision/                  # Installable package (utils, splits, dataset, preprocessing,
│                                     # models, train, checkpoints, metrics, plots, evaluate,
│                                     # summarize, predict, visualize, block_analysis)
├── tests/                            # Unit and integration tests (pytest)
├── app.py                            # Optional interactive Streamlit demo
├── Dockerfile
├── LICENSE
├── pyproject.toml
└── requirements.txt                  # Pinned Windows / Python 3.14 dev snapshot
```

---

## Limitations & Future Work

- Random Forest baselines were run with a single seed (`seed = 42`), while both Stratified and Spatial 25 km CNN arms have 3 seeds (`42–44`).
- Nearly all `PermanentCrop → River` RGB errors on unseen 25 km blocks (`53–56` of `55–63` across seeds `42–44`) come from one block (`EPSG:32633_26_181`), making the overall and per-class unseen-block gain sensitive to that block (on `seed = 43`, the 95% block-bootstrap CI crosses zero: `[-0.48, 4.99] pp`).
- Individual band contributions beyond the 4-subset ablation (`RGB`, `RGB+NIR`, `No Atmos`, `All MS`) — e.g., isolating red-edge vs SWIR bands — have not been run.
- Three spatial `test` patches (`0.08%`) sit `<640 m` from a training patch across UTM block borders (documented in `data/splits/splits_metadata.json`).
- Training (and historical stratified latency measurements) ran on CPU only (`12` initial runs on Windows 11 with `torch 2.15.0+cpu`; `10` runs in WSL 2 Linux with Python `3.12.3` and `torch 2.16.0+cpu`: Spatial CNN seeds `43–44` and all `6` band-ablation runs).
- Coverage is limited to a single European-focused dataset (patch centroids span latitude `[27.9671°, 65.2378°]`, longitude `[-20.9939°, 33.5290°]`).
- EuroSAT assigns a single label per 64 × 64 patch; remaining MS errors commonly involve mixed land-cover patches or spectrally similar canopies (`Forest` / `Pasture`).
