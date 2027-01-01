# CPU Inference Benchmarks & Reproducibility Provenance

Detailed benchmark measurements and git-provenance metadata moved out of the top-level [`README.md`](../README.md).

---

## CPU Inference Latency (4 Stratified Runs Only)

*Note: The `--benchmark-inference` helper was removed during refactoring to keep the evaluation pipeline focused on accuracy and generalization; the historical measurements below remain preserved in the original 4 stratified `test_metrics.json` files.*

Latency benchmarks were recorded **only on the 4 stratified runs below** (`seed = 42` for CNN; spatial 25 km runs and CNN seeds `43–44` were not latency-benchmarked). CNN and Random Forest use **different measurement scopes** and should not be compared head-to-head without accounting for scope differences. Both exclude GeoTIFF disk I/O.

- **Hardware:** `Windows-11-10.0.26200-SP0`, `AMD64`, `Intel64 Family 6 Model 142 Stepping 12, GenuineIntel`, 8 logical CPUs, `device = "cpu"`.
- **Method:** All reported `ms/patch` values are **means** timed with `time.perf_counter` on CPU (`torch.inference_mode` with `10` warm-up / `50` timed iterations for CNN; `extract_patch_band_stats` + `sklearn predict_proba` with `5` warm-up / `30` timed iterations for Random Forest).

| Run | Scope (excl. GeoTIFF I/O) | Threads / Jobs | Batch 1 (`ms/patch` / `patches/s`) | Batch 64 (`ms/patch` / `patches/s`) |
|---|---|---|---:|---:|
| `cnn_rgb_stratified_seed42` | `model_forward_only` (excl. standardization, synthetic `float32`) | `torch_num_threads = 4` | `3.48 ms` / `287.71` | `1.47 ms` / `681.21` |
| `cnn_ms_stratified_seed42` | `model_forward_only` (excl. standardization, synthetic `float32`) | `torch_num_threads = 4` | `3.75 ms` / `266.77` | `1.59 ms` / `628.39` |
| `baseline_rgb_stratified` | `feature_extract_plus_predict_proba` (real split patches) | `rf_n_jobs = 4` | `49.17 ms` / `20.34` | `1.24 ms` / `809.54` |
| `baseline_ms_stratified` | `feature_extract_plus_predict_proba` (real split patches) | `rf_n_jobs = 4` | `48.80 ms` / `20.49` | `1.74 ms` / `575.86` |

*Note: At `batch = 1`, Random Forest latency is dominated by joblib dispatch overhead (`~48 ms/call` with `rf_n_jobs = 4`), while feature extraction takes `0.59 ms` (RGB) and `1.26 ms` (MS). Exact raw benchmark JSON fields (including medians and standard deviations) live in `results/runs/<run_id>/test_metrics.json`.*

---

## Reproducibility & Git Provenance

*Note: Commit hashes listed below (and stored in `data/splits/splits_metadata.json` and `results/runs/*/{resolved_config,test_metrics}.json`) come from the pre-publish development history prior to squashing the repository into a single initial commit.*

- **Frozen splits (`data/splits/`):** Generated once from `configs/splits_v1.json` (`seed = 42`, commit recorded in `data/splits/splits_metadata.json`).
  - `stratified_random_v1.csv`: `18,900` train / `4,050` val / `4,050` test. Because EuroSAT patches cluster tightly in space, `50.07%` of `val` and `51.14%` of `test` lie `<1 km` from a training patch.
  - `spatial_utm25km_v1.csv`: two-stage `StratifiedGroupKFold` over `1,807` native UTM 25 km grid blocks (`1,244` train / `281` val / `282` test; `0` shared blocks): `19,012` train / `3,994` val / `3,994` test. Residual boundary proximity (`test → train`): `3` patches (`0.08%`) `<640 m` (`min 339.25 m`), median `9,392.27 m`.
- **Training commits & environments:**
  - Initial 12 runs (Windows 11, Python `3.14.4`, `torch 2.15.0+cpu`, `scikit-learn 1.8.0`, `rasterio 1.5.2`): baseline checkpoints trained at commit `054a3df` (`git_dirty: true`); CNN checkpoints (Stratified `seeds 42–44` and Spatial `seed 42`) trained at `eb06317` (`git_dirty: true` for 7/8; only `cnn_rgb_stratified_seed42` records `git_dirty: false`).
  - Additional 4 Spatial 25 km CNN runs (`cnn_rgb_spatial_seed43`, `cnn_ms_spatial_seed43`, `cnn_rgb_spatial_seed44`, `cnn_ms_spatial_seed44`): trained in WSL 2 (`Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.39`, Python `3.12.3`, `torch 2.16.0+cpu`, `scikit-learn 1.10.0`, `rasterio 1.5.2`) at commit `e1eb314` (`git_dirty: true`, uncommitted local README/block-analysis edits).
- **Held-out test evaluation commits:**
  - Initial 12 `test_metrics.json` files record `eval_git_dirty: true` on `eval_git_commit: f8ab229` (evaluation ran before committing `evaluate.py` and the test artifacts together in `4a0f092`).
  - Spatial 25 km CNN `seeds 43–44` `test_metrics.json` files record `eval_git_dirty: true` on `eval_git_commit: e1eb314`.
- **Architectural & engineering decisions:** Logged chronologically in [`docs/decisions.md`](decisions.md).
- **Spatial block error & bootstrap analysis:** Reproduced from the saved prediction CSVs via `python -m earthvision.block_analysis --output results/spatial_block_analysis.json --overwrite` (plus `--rgb-predictions` / `--ms-predictions` for seeds `43` and `44`, saved in [`results/spatial_block_analysis_seed43.json`](../results/spatial_block_analysis_seed43.json) and [`results/spatial_block_analysis_seed44.json`](../results/spatial_block_analysis_seed44.json)).
