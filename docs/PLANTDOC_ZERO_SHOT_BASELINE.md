# PlantDoc External Zero-Shot Field Baseline (Frozen v1 Weights)

- **Dataset:** PlantDoc-Dataset (pratikkayal/PlantDoc-Dataset, CC BY 4.0)
- **Model SHA-256:** `767168af74424835c1f78eed1c3dea570fced86a04cfe7e9176099598b880358` (`models/best_crop_model.pt`, frozen zero-shot — zero retraining performed)
- **Missing Target Classes (0 samples in PlantDoc train & test):** `Apple___Black_rot, Corn_(maize)___healthy, Potato___healthy`

---

## 1. Audited Inventory (`data/external_plantdoc/`)

- **`train/`:** `28` folders, `2337` total images (`798` across 8 mapped overlapping folders)
- **`test/`:** `27` folders, `236` total images (`71` across 8 mapped overlapping folders)

| PlantDoc Folder | Mapped Model Target Class | Train Count | Test Count |
|---|---|---:|---:|
| `Apple Scab Leaf` | `Apple___Apple_scab` | 84 | 10 |
| `Apple rust leaf` | `Apple___Cedar_apple_rust` | 78 | 10 |
| `Apple leaf` | `Apple___healthy` | 82 | 9 |
| `Corn Gray leaf spot` | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | 64 | 4 |
| `Corn leaf blight` | `Corn_(maize)___Northern_Leaf_Blight` | 179 | 12 |
| `Corn rust leaf` | `Corn_(maize)___Common_rust_` | 106 | 10 |
| `Potato leaf early blight` | `Potato___Early_blight` | 108 | 8 |
| `Potato leaf late blight` | `Potato___Late_blight` | 97 | 8 |

---

## 2. Aggregate Zero-Shot Metrics (`n = 71` Overlapping `test/` Images)

| Evaluation View | Samples Evaluated | Top-1 Accuracy | Top-2 Accuracy | Macro-F1 (8 Overlapping Classes) | Potato Late Blight Recall / FNR |
|---|---:|---:|---:|---:|---:|
| **Raw Frozen CNN (`best_crop_model.pt`)** | 71 | 0.3944 | 0.5634 | **0.3762** | 0.7500 / 0.2500 |
| **Quality + OOD + Crop-Gated Accepted** | 28 (39.44% coverage) | 0.5357 | 0.7143 | **0.4042** | 1.0 / 0.0 |

### Gating Breakdown on Real-World PlantDoc Overlapping Images (`n = 71`)

- **Quality Gate Rejections (`too_small` / `blurry` / exposure):** `8 / 71` (`11.27%`)
- **OOD Detector False Rejections on Overlapping Field Crops:** `31 / 71` (`43.66%`)
- **Crop-Consistency Mismatches Caught (`selected_crop != predicted_crop`):** `13 / 71` (`18.31%`)
- **Late Blight Asymmetric Escalation Alert Capture on `Potato___Late_blight`:** `75.00%`

---

## 3. Per-Class Zero-Shot Performance (Raw CNN vs. 11 Target Classes)

| Target Class | Support | Precision | Recall | F1-Score | Notes |
|---|---:|---:|---:|---:|---|
| `Apple___Apple_scab` | 10 | 0.6667 | 0.2000 | 0.3077 | Overlapping field test |
| `Apple___Black_rot` | 0 | — | — | — | MISSING_FROM_PLANTDOC |
| `Apple___Cedar_apple_rust` | 10 | 0.5000 | 0.3000 | 0.3750 | Overlapping field test |
| `Apple___healthy` | 9 | 1.0000 | 0.4444 | 0.6154 | Overlapping field test |
| `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | 4 | 0.1667 | 0.5000 | 0.2500 | Overlapping field test |
| `Corn_(maize)___Common_rust_` | 10 | 0.0000 | 0.0000 | 0.0000 | Overlapping field test |
| `Corn_(maize)___Northern_Leaf_Blight` | 12 | 0.4286 | 0.5000 | 0.4615 | Overlapping field test |
| `Corn_(maize)___healthy` | 0 | — | — | — | MISSING_FROM_PLANTDOC |
| `Potato___Early_blight` | 8 | 0.2941 | 0.6250 | 0.4000 | Overlapping field test |
| `Potato___Late_blight` | 8 | 0.5000 | 0.7500 | 0.6000 | Overlapping field test |
| `Potato___healthy` | 0 | — | — | — | MISSING_FROM_PLANTDOC |

---

## 4. Upstream PlantDoc Dataset Noise & Labeling Anomalies Found

Inspecting `data/external_plantdoc/test/` filenames directly revealed substantive upstream label noise prior to any training (left unmodified here for an honest baseline):

- `Apple leaf/4120978-single-green-leaf-of-apple-tree.jpg` (800x594): quality=['overexposed'], flags=[]
- `Apple leaf/apple-leaf-14319997.jpg` (1300x1174): quality=['overexposed'], flags=[]
- `Apple leaf/apple-leaf-9834637.jpg` (1300x957): quality=['overexposed'], flags=[]
- `Apple leaf/apple-leaf-closeup-37636177.jpg` (1300x957): quality=['overexposed'], flags=[]
- `Apple leaf/apple-leaf-isolated-white-background-56631026.jpg` (800x692): quality=['overexposed'], flags=[]
- `Apple leaf/Apple-Leaf-Wallpaper-17.jpg` (3840x2160): quality=[], flags=['wallpaper_stock_image']
- `Apple rust leaf/4-apple-rust2_19011_matt-bertone.jpg` (600x400): quality=['overexposed'], flags=[]
- `Apple Scab Leaf/apples_apple-scab_02_thm.jpg` (115x85): quality=['too_small'], flags=[]
- `Corn leaf blight/0796.20graylssymt.jpg` (432x350): quality=[], flags=['filename_indicates_gray_leaf_spot_mislabeled_under_corn_blight']
- `Corn leaf blight/2013Corn_GrayLeafSpot_0815_0003.JPG.jpg` (1600x1200): quality=[], flags=['filename_indicates_gray_leaf_spot_mislabeled_under_corn_blight']
- `Corn leaf blight/corn-disease-update-fig-3-gray-leaf-spot.jpg` (1500x1125): quality=[], flags=['filename_indicates_gray_leaf_spot_mislabeled_under_corn_blight']
- `Corn leaf blight/corn-gray-leaf-spot-f4.jpg` (672x832): quality=[], flags=['filename_indicates_gray_leaf_spot_mislabeled_under_corn_blight']
- `Corn leaf blight/Corn-SCLB-2017-1.jpg` (3456x5184): quality=[], flags=['filename_indicates_southern_corn_leaf_blight_not_northern_blight']
- `Corn rust leaf/0796.47southrust.jpg` (432x252): quality=[], flags=['filename_indicates_southern_corn_rust']
- `Corn rust leaf/0796.52srusttelia.jpg` (432x309): quality=[], flags=['filename_indicates_southern_corn_rust']
- `Corn rust leaf/12-19striprustJIM.jpg` (185x500): quality=[], flags=['filename_indicates_stripe_rust_or_non_common_rust']
- `Potato leaf early blight/early-blight-or-target-spot-alternaria-solani-lesions-on-a-tomato-AXK6AY.jpg` (1300x1069): quality=[], flags=['filename_indicates_tomato_not_potato']
- `Potato leaf early blight/potato-blight-phytophthora-infestans-close-up-of-upper-surface-of-BMMRXC.jpg` (1300x956): quality=['overexposed'], flags=['filename_indicates_phytophthora_late_blight_mislabeled_under_early_blight']
