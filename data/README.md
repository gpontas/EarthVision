# Data

Raw data is **never committed**. Everything under `data/` is gitignored except this file and
`data/splits/`. This page says where each dataset comes from, its licence, how to download
it and where to put it.

Status: ✅ in use · 🟡 stretch goal, not downloaded yet · ⛔ considered and not used

| Dataset | Role | Status |
|---|---|---|
| EuroSAT (multispectral) | Core: image-level land-cover classification, RGB vs multispectral | ✅ |
| CloudSEN12+ | Stretch: pixel-level cloud and cloud-shadow segmentation | 🟡 |
| DeepGlobe Land Cover | Considered for segmentation | ⛔ |
| reBEN / BigEarthNet v2.0 | Future work | ⛔ |

Facts marked *(record)* come from the provider's page, checked on 2026-12-16. Facts marked
*(verify)* must be confirmed against the downloaded files during data exploration. When
you confirm them, record the result here.

---

## 1. EuroSAT, multispectral version: core ✅

| | |
|---|---|
| Source | Zenodo record 7711810: https://zenodo.org/records/7711810 |
| Version | v2, published 2018-07-22 *(record)* |
| Licence | MIT, as listed on the Zenodo record *(record)* |
| Upstream data terms | Copernicus Sentinel data. See "Attribution" below. |
| File used | `EuroSAT_MS.zip`, 2.1 GB, MD5 `091174add3c8e680a49244acf185b9f0` *(record)* |
| File not used | `EuroSAT_RGB.zip`, 94.7 MB, MD5 `f46e308c4d50d4bf32fedad2d3d62f3b` *(record)* |
| Downloaded on | 2026-12-16 (MD5 verified: `091174add3c8e680a49244acf185b9f0`) |
| Project page | https://github.com/phelber/EuroSAT. The old DFKI download links on it are marked deprecated, so use Zenodo. |

**Contents** *(record)*: 27,000 labelled, geo-referenced Sentinel-2 patches in 10
land-use/land-cover classes, with all 13 spectral bands in their original value range.

**To check on download** *(verify)*, and record the results here:
- [x] Folder layout after unzipping, and the file naming pattern (`data/raw/EuroSAT_MS/<ClassName>/<ClassName>_<id>.tif`)
- [x] Number of files per class (total confirmed: 27,000 `.tif` files across 10 classes)
- [x] Band count and **band order** in each GeoTIFF: 13 bands in order `B01, B02, B03, B04, B05, B06, B07, B08, B09, B10, B11, B12, B8A` (1-based indices 1–13; `B8A` at band 13, `B10` Cirrus at band 10; RGB = bands 4, 3, 2)
- [x] Dtype and value range per band (`uint16`, 0 non-finite files, `nodata=None`; see table below)
- [x] Patch size in pixels (`64 x 64` across all 27,000 files)
- [x] Whether each file has a CRS and a geotransform (`27,000 / 27,000` have non-null UTM CRS across 10 zones `EPSG:32627`–`EPSG:32636` and non-identity affine transforms)
- [x] Any exact duplicate images (`27,000` unique SHA-256 array hashes; 0 exact duplicates)

**Why the RGB version isn't used:** the EuroSAT authors say their RGB JPEGs were made by
scaling and clipping the values to 8-bit. If the RGB model used those JPEGs, the
comparison would mix the effect of the spectral bands with differences in preprocessing
and JPEG compression. So the RGB model reads bands B04, B03 and B02 (red, green, blue)
from the same multispectral files, with the same preprocessing as the multispectral model.

### Download

```bash
mkdir -p data/raw && cd data/raw
curl -L -o EuroSAT_MS.zip "https://zenodo.org/records/7711810/files/EuroSAT_MS.zip?download=1"
echo "091174add3c8e680a49244acf185b9f0  EuroSAT_MS.zip" | md5sum -c -   # macOS: md5 -r EuroSAT_MS.zip
unzip -q EuroSAT_MS.zip
```

Location after unzipping: `data/raw/EuroSAT_MS/` (27,011 zip entries including the root and 10 class directories; 27,000 `.tif` files).

### Verified dataset facts (2026-12-16)

All 27,000 `.tif` files were read and verified with `rasterio`:

- **Layout & naming:** `data/raw/EuroSAT_MS/<ClassName>/<ClassName>_<id>.tif` (e.g., `AnnualCrop_1.tif`).
- **Class counts (27,000 total):**
  - `AnnualCrop`: 3,000 · `Forest`: 3,000 · `HerbaceousVegetation`: 3,000 · `Residential`: 3,000 · `SeaLake`: 3,000
  - `Highway`: 2,500 · `Industrial`: 2,500 · `PermanentCrop`: 2,500 · `River`: 2,500
  - `Pasture`: 2,000
- **Format & geometry:** 13 bands per file (`GTiff`), `64 x 64` pixels, `uint16` across all bands, `nodata=None`, 0 files with non-finite values.
- **Band metadata & verified order:** `src.descriptions` is `(None, ..., None)`, dataset tags contain only `{'AREA_OR_POINT': 'Area'}`, and per-band tags are `{}` across all 27,000 files. Cross-checking against upstream TorchGeo `EuroSAT.all_band_names` and a deterministic 1,000-patch spectral check (100 patches/class) confirms the 1-based band order `['B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B09', 'B10', 'B11', 'B12', 'B8A']` (`B8A` at band 13, `B10` Cirrus at band 10; RGB = bands 4, 3, 2): `corr(Band 8, Band 13) = 0.9979`, `corr(Band 7, Band 13) = 0.9972` vs `corr(Band 8, Band 9) = 0.7804`; `corr(Band 11, Band 12) = 0.9461`; `corr(Band 2, Band 3) = 0.9369`; `corr(Band 3, Band 4) = 0.9592`; `Band 10` mean `12.10` (`corr(Band 10, Band 8) = 0.2607`); `SeaLake` decays monotonically across bands (`1212` → `42` at `B11`/`B12` vs `250` at `B8A`) and `Forest` shows red chlorophyll absorption (`418` at `B04`) followed by the red-edge jump (`723` → `2094` → `2710` → `2648`, and `3028` at `B8A`).
- **Georeferencing:** All 27,000 files have a non-null CRS and a non-identity affine geotransform (~10 m pixel spacing, e.g. `(10.0057, 9.9941)` m in `AnnualCrop_1.tif`). CRS distribution spans 10 WGS 84 UTM zones: `EPSG:32631` (6,318), `EPSG:32632` (5,620), `EPSG:32630` (4,975), `EPSG:32633` (4,391), `EPSG:32634` (2,284), `EPSG:32635` (1,905), `EPSG:32629` (988), `EPSG:32636` (424), `EPSG:32627` (50), `EPSG:32628` (45).
- **Spatial distribution & autocorrelation:** Patch centroids span WGS 84 latitude `[27.9671°, 65.2378°]` and longitude `[-20.9939°, 33.5290°]` with `0` exact centroid duplicates (rounded to 0.1 m). Within-CRS nearest-neighbor (NN) distances show tight spatial clustering (patch width = 640 m): percentiles `p00=7 m`, `p05=649 m`, `p10=650 m`, `p25=650 m`, `p50=789 m`, `p75=1,743 m`, `p90=3,354 m`, `p99=9,743 m`; `982` patches have NN `<640 m`, `15,934` (`59.0%`) `<1 km`, `25,696` (`95.2%`) `<5 km`, `26,745` (`99.1%`) `<10 km`, `26,979` `<25 km`; `21,689 / 27,000` (`80.3%`) share the same class as their nearest neighbor. Native UTM 25 km grid grouping `(crs, floor(cx/25000), floor(cy/25000))` produces `1,807` spatial blocks (median `7.0`, p90 `38.0`, max `257`).
- **Exact duplicates:** SHA-256 hashing of raw `(13, 64, 64)` array bytes yielded 27,000 unique hashes (0 exact duplicate groups).

**Per-band global statistics (1-based band index, across all 27,000 patches):**

| Band index | Sentinel-2 band | Min | Max | Mean | Std |
|---:|:---|---:|---:|---:|---:|
| 1 | B01 (Coastal aerosol) | 808 | 17720 | 1353.73 | 245.29 |
| 2 | B02 (Blue) | 0 | 28000 | 1117.20 | 333.44 |
| 3 | B03 (Green) | 0 | 28000 | 1041.88 | 395.22 |
| 4 | B04 (Red) | 0 | 28000 | 946.55 | 594.48 |
| 5 | B05 (Red edge 1) | 174 | 24008 | 1199.19 | 567.01 |
| 6 | B06 (Red edge 2) | 153 | 27791 | 2003.01 | 861.02 |
| 7 | B07 (Red edge 3) | 128 | 28001 | 2374.01 | 1086.97 |
| 8 | B08 (NIR) | 0 | 28003 | 2301.22 | 1118.32 |
| 9 | B09 (Water vapour) | 40 | 15384 | 732.18 | 403.84 |
| 10 | B10 (Cirrus) | 1 | 183 | 12.10 | 4.73 |
| 11 | B11 (SWIR 1) | 5 | 24704 | 1820.70 | 1002.59 |
| 12 | B12 (SWIR 2) | 1 | 22210 | 1118.20 | 760.62 |
| 13 | B8A (Narrow NIR) | 91 | 28000 | 2599.78 | 1231.68 |

### Citation
- P. Helber, B. Bischke, A. Dengel, D. Borth. *EuroSAT: A Novel Dataset and Deep Learning
  Benchmark for Land Use and Land Cover Classification.* IEEE Journal of Selected Topics
  in Applied Earth Observations and Remote Sensing, 2019.
- P. Helber, B. Bischke, A. Dengel. *Introducing EuroSAT: A Novel Dataset and Deep
  Learning Benchmark for Land Use and Land Cover Classification.* IGARSS 2018, pp. 204–207.

---

## 2. CloudSEN12+: stretch goal 🟡

Sentinel-2 patches from around the world with expert pixel-level labels for clear sky,
thick cloud, thin cloud and cloud shadow. It was chosen over DeepGlobe because it uses
Sentinel-2 multispectral imagery and targets atmospheric/meteorological cloud masking
rather than high-resolution RGB.

| | |
|---|---|
| Website | https://cloudsen12.github.io/ |
| Hosting | Hugging Face, `tacofoundation/cloudsen12` |
| Licence | **Depends on the release.** The CloudSEN12+ v1.1.0 dataset card lists CC0-1.0. Older CloudSEN12 releases (`csaybar/CloudSEN12-*`) are CC BY-NC 4.0. Record the exact release and licence you download. |
| Size | The full original dataset is about 1 TB. Use a small, documented subset. |
| Tooling | The official loader is `tacoreader` (optional; not in the core dependencies). |
| Downloaded on | not downloaded |

### Citation
- CloudSEN12, a global dataset for semantic understanding of cloud and cloud shadow in
  Sentinel-2. *Scientific Data* 9, 782 (2022). doi:10.1038/s41597-022-01878-2
- CloudSEN12+: The largest dataset of expert-labeled pixels for cloud and cloud shadow
  detection in Sentinel-2. *Data in Brief* (2024). doi:10.1016/j.dib.2024.110852

---

## 3. Considered and not used ⛔

**DeepGlobe Land Cover Classification.** The imagery is 50 cm RGB from DigitalGlobe, not
Sentinel-2, so there is nothing multispectral to compare. Only the 803 training images
have masks.

**reBEN / BigEarthNet v2.0** (https://zenodo.org/records/10891137, CDLA-Permissive-1.0).
It has 549,488 Sentinel-1/Sentinel-2 patch pairs. Each patch has several land-cover
labels and a pixel-level reference map derived from CORINE Land Cover 2018, and the
dataset comes with a geography-based split. It is a natural next step for scaling up, but the Sentinel-2
archive alone is 63.3 GB, which is out of scope for this lightweight benchmark.
Citation: K. N. Clasen et al., *reBEN: Refined BigEarthNet Dataset for Remote Sensing
Image Analysis*, arXiv:2407.03653.

---

## Attribution (Copernicus Sentinel data)

EuroSAT and CloudSEN12+ are built from Copernicus Sentinel-2 data. When figures or data
derived from them are published (README images, plots), add this notice, which the
Copernicus Sentinel data licence requires for modified data:

> Contains modified Copernicus Sentinel data [2015–2017]

Per the [Copernicus Sentinel Data Legal Notice](https://sentinel.esa.int/documents/247904/690755/Sentinel_Data_Legal_Notice),
`[Year]` denotes the satellite acquisition year(s). EuroSAT compiles Sentinel-2A/2B
observations from 2015–2017 (per-patch acquisition dates are not stored in the GeoTIFF
headers).

---

## Splits (`data/splits/`, committed)

The splits were generated once from `configs/splits_v1.json`, saved here, and are reused by every experiment:

- **Script & command:** `python -m earthvision.splits --config configs/splits_v1.json` (metadata in `data/splits/splits_metadata.json`)
- **Seed:** `42` (paths sorted lexicographically by POSIX `rel_path` before splitting)
- **Strategies:**
  - **Primary (`data/splits/stratified_random_v1.csv`):** Two-stage stratified random 70% / 15% / 15% split (`18,900` train / `4,050` val / `4,050` test; exact per-class 70/15/15 counts). Because EuroSAT patches cluster tightly in space, `50.07%` of `val` (`2,028`, `105` `<640 m`) and `51.14%` of `test` (`2,071`, `124` `<640 m`) lie within `<1 km` of a training patch.
  - **Spatial robustness (`data/splits/spatial_utm25km_v1.csv`):** Two-stage `StratifiedGroupKFold` over native UTM 25 km grid blocks (`1,807` blocks total: `1,244` train / `281` val / `282` test with `0` shared blocks; `n_outer_splits=20` with folds `0..13` train, followed by `n_splits=2` on the holdout blocks). Total counts: `19,012` train / `3,994` val / `3,994` test; residual cross-block edge proximity: `val → train` has `3` (`0.08%`) `<640 m` (`min 523.86 m`), `109` (`2.73%`) `<1 km`, median `8,167.21 m`; `test → train` has `3` (`0.08%`) `<640 m` (`min 339.25 m`), `80` (`2.00%`) `<1 km`, median `9,392.27 m`.
- **CSV columns:** `sample_id,rel_path,label,label_idx,split,crs,centroid_x,centroid_y,spatial_group` (centroids formatted to `0.01 m`; proximity stats in `splits_metadata.json` are computed from full-precision GeoTIFF bounds before CSV rounding)
- **Class counts per split:**

| Class | Stratified (train / val / test) | Spatial 25 km (train / val / test) |
|---|---|---|
| `AnnualCrop` | 2,100 / 450 / 450 | 2,138 / 431 / 431 |
| `Forest` | 2,100 / 450 / 450 | 2,100 / 450 / 450 |
| `HerbaceousVegetation` | 2,100 / 450 / 450 | 2,100 / 450 / 450 |
| `Highway` | 1,750 / 375 / 375 | 1,750 / 375 / 375 |
| `Industrial` | 1,750 / 375 / 375 | 1,750 / 375 / 375 |
| `Pasture` | 1,400 / 300 / 300 | 1,406 / 297 / 297 |
| `PermanentCrop` | 1,750 / 375 / 375 | 1,787 / 356 / 357 |
| `Residential` | 2,100 / 450 / 450 | 2,100 / 450 / 450 |
| `River` | 1,750 / 375 / 375 | 1,750 / 375 / 375 |
| `SeaLake` | 2,100 / 450 / 450 | 2,131 / 435 / 434 |
