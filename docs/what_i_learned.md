# What I Learned

*Draft outline — edit in your own voice before publishing.*

## 1. What I expected at the start

I expected all 13 Sentinel-2 bands to beat RGB on land-cover classification, and on the first stratified random split that looked straightforward: the CNN hit **98.5%** accuracy with 13 bands vs **97.2%** with RGB (**+1.3 pp**). At first glance, the problem looked almost solved.

## 2. Why the spatial split mattered

Checking patch coordinates changed that picture immediately. Because EuroSAT patches cluster tightly across Europe, **51.1%** of test patches in the random split sat within **1 km** of a training patch. Switching to disjoint **25 km UTM blocks** made the task noticeably harder: RGB dropped to **94.2%**, 13-band MS dropped to **97.1%**, and the gap more than doubled to **+2.9 pp**.

## 3. Finding the single problem block

The confusion matrix showed a striking pattern on unseen blocks: across all three seeds, the RGB CNN mislabeled **55–63** `PermanentCrop` patches as `River`, while the 13-band CNN made **zero** of those mistakes.

I initially assumed this was a broad, Europe-wide weakness of RGB. Grouping errors by `spatial_group` proved otherwise: **53–56** of those `PermanentCrop → River` mistakes came from **one single 25 km block** (`EPSG:32633_26_181`, 112 patches). Dropping that single block shrank the accuracy gain from **1.8–3.9 pp** to **0.5–2.4 pp** — and on `seed = 43`, the 95% whole-block bootstrap interval crossed zero (**−0.5 to 5.0 pp**).

## 4. What the band ablation changed

To avoid guessing whether NIR was the reason, I ran two extra 3-seed experiments on the same spatial split:

- **Adding just NIR (`B08`):** `PermanentCrop → River` errors in `EPSG:32633_26_181` dropped from **53–56** straight to **0** on every seed, and `River` F1 jumped from **87.7%** to **97.9%**. On its own, though, `RGB + NIR` was unstable across seeds (**95.0% ± 2.0%** accuracy; `seed = 43` peaked at epoch `8` and early-stopped at epoch `15` at **92.9%**, trailing RGB by **1.7 pp**).
- **Dropping the 60 m atmospheric bands (`B01, B09, B10`):** The 10-band model reached **97.2% ± 0.2%** accuracy vs **97.1% ± 0.7%** for all 13 bands (paired **+0.1 ± 0.6 pp**), with all three seeds' 95% block-bootstrap intervals strictly above zero vs RGB (**[1.6, 5.6]**, **[1.1, 4.1]**, and **[1.0, 6.6] pp**). Even so, the 13-band model made fewer errors inside block `181` (**2–3** vs **4–27** for 10 bands) and led on `PermanentCrop` and `AnnualCrop`.

## 5. What I would do differently next

- **Inspect error clustering early:** Checking where errors live in space caught a story that aggregate accuracy hid completely.
- **Evaluate across regions and seasons:** Unseen 25 km blocks in EuroSAT still sit next to training blocks across Europe rather than on another continent or season.
- **Use multiple seeds even for baselines:** Single-seed runs hide variance — running three seeds on `RGB + NIR` was the difference between thinking it worked cleanly and seeing the early-stopping instability.
- **Keep modules small from day one:** Splitting a 1,873-line `evaluate.py` into focused files later cost more effort than designing small modules up front.
