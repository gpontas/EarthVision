# EarthVision

[![CI](https://github.com/gpontas/EarthVision/actions/workflows/ci.yml/badge.svg)](https://github.com/gpontas/EarthVision/actions/workflows/ci.yml)

Do all 13 Sentinel-2 satellite bands beat RGB alone when classifying land cover — and does that gain hold in places the model has not seen? (Whole-patch classification on EuroSAT, not segmentation.)

**Short answer:** 13 bands beat RGB by **2.9 points** on unseen 25 km blocks across 3 seeds, and roughly half of that gain comes from a single 25 km area.

![PermanentCrop_1940 true-color RGB (RGB CNN: River) next to its NIR false-color view for visual contrast (13-band CNN: PermanentCrop)](results/figures/hero_crop_vs_river.png)
*One test patch from block EPSG:32633_26_181 (seed 42). Contains modified Copernicus Sentinel data [2015–2017].*

## Results (EuroSAT CNN, 3 seeds)

| Split | RGB (3 bands) | Multispectral (13 bands) | Acc gain |
|---|---:|---:|---:|
| Stratified random (4,050 patches) | 97.2% acc / 97.1% F1 | 98.5% acc / 98.4% F1 | +1.3 pp |
| Unseen 25 km blocks (3,994 patches) | 94.2% acc / 94.0% F1 | 97.1% acc / 97.0% F1 | +2.9 pp |

Full tables (including Random Forest baselines, standard deviations, per-class deltas, and methodology) live in [docs/results.md](docs/results.md). Historical CPU latency notes and git provenance are in [docs/benchmarks_and_provenance.md](docs/benchmarks_and_provenance.md).

## What surprised me

Across all three seeds, the RGB model labels 55–63 PermanentCrop patches as River — and the 13-band model makes zero of those mistakes. But **53–56 of them come from the same single 25 km block** (EPSG:32633_26_181, 112 patches). Without that one block, the overall accuracy gain shrinks from 1.8–3.9 points to 0.5–2.4 points, and on seed 43 the 95% block-bootstrap interval crosses zero (−0.5 to 5.0 points).

![WGS 84 map of the 282 unseen 25 km test blocks colored by mean RGB and 13-band MS CNN error rate](results/figures/spatial_block_error_map.png)
*Mean error rate across 3 seeds for all 282 unseen test blocks (dot size = patches per block). Full per-seed numbers are in [docs/results.md](docs/results.md#spatial-block-error-analysis).*

## Band ablation (unseen 25 km blocks, 3 seeds)

Adding just **NIR (`B08`)** eliminates the `PermanentCrop → River` error in `EPSG:32633_26_181` (from `53–56` down to `0` across all 3 seeds; `River` F1 jumps from `87.7%` to `97.9%`). On its own, however, `RGB + NIR` is unstable across seeds (`95.0% ± 2.0%` acc; `seed 43` stopped early at epoch `8` and trailed RGB by `1.7 pp`). Dropping the three 60 m atmospheric bands (`B01, B09, B10`) matches full 13-band MS with tighter variance (**`97.2% ± 0.2%`** vs `97.1% ± 0.7%` acc, paired `+0.1 ± 0.6 pp`). See [docs/results.md](docs/results.md#band-ablation-spatial-25-km-split-3-seeds) and [band_ablation_spatial.png](results/figures/band_ablation_spatial.png).

## Try it

These commands work right away without downloading the 2.1 GB EuroSAT archive (on Linux, install CPU PyTorch first — see [docs/results.md](docs/results.md#setup-docker--cli-reference)):

```bash
pip install -e ".[dev]"
python -m pytest -q -m "not data"
python -m earthvision.block_analysis
```

Or run inference on a sample Sentinel-2 patch using the pretrained spatial CNN weights from the [v1.0.0 release](https://github.com/gpontas/EarthVision/releases/tag/v1.0.0):

```bash
gh release download v1.0.0 --repo gpontas/EarthVision --dir demo_v1
python -m zipfile -e demo_v1/sample_patches.zip demo_v1
python -m earthvision.predict --checkpoint demo_v1/cnn_rgb_spatial_seed42_best.pt --input demo_v1/sample_patches/PermanentCrop_1940.tif
python -m earthvision.predict --checkpoint demo_v1/cnn_ms_spatial_seed42_best.pt --input demo_v1/sample_patches/PermanentCrop_1940.tif
```

For training, Docker, rebuilding `test_summary.json`, and regenerating every figure, see [docs/results.md](docs/results.md#setup-docker--cli-reference).

## Limits & how this was built

- One European dataset (EuroSAT, 27,000 Sentinel-2 patches from 2015–2017); unseen 25 km blocks sit among training blocks rather than on another continent.
- One block drives a large share of the unseen-block RGB-vs-MS gain, and red-edge/SWIR bands are tested only as a group (not individually).
- Random Forest baselines were run on a single seed (42), and all training ran on CPU.

**How this was built:** I built this project with an AI coding assistant (Google Antigravity), which wrote most of the code. I approved the design of each component and checked the results.

Contains modified Copernicus Sentinel data [2015–2017]. Dataset: [EuroSAT](https://zenodo.org/records/7711810) (Helber et al., 2019, MIT). Code: [MIT License](LICENSE).
