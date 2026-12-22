# External Real-World Vision Baseline Report (`social_field_images`)

**Date:** 2026-12-22  
**Branch:** `feat/phase4-real-kp-data-and-field-baseline`  
**Model Checkpoint SHA-256:** `767168af74424835c1f78eed1c3dea570fced86a04cfe7e9176099598b880358` (`models/best_crop_model.pt`, unchanged)  
**Evaluation Artifacts:** `evaluation/social_field_cohorts.csv`, `evaluation/social_field_probe_results.csv`, `evaluation/social_field_probe_summary.json`, `evaluation/social_field_probe_summary.md`

> **Strict Scope & Geographic Limitation:** This evaluation is strictly an **external, non-Pakistan real-world baseline** (`region_scope: non_pakistan_external`). None of the manifested images were collected in Khyber Pakhtunkhwa (KP) fields, and no verified KP in-domain Apple, Maize, or Potato field ground-truth images are present in this dataset (`in_domain_field` count = `0`). Accordingly, real-world KP field classification accuracy and in-domain false-rejection rate cannot be computed from this sample (`in_domain_false_rejection_rate = null`).

---

## 1. Dataset Composition & Cohort Assignment (`n = 21`)

All 21 JPEG files in `social_field_images/` were kept completely untouched on disk and mapped externally via filename-keyed `evaluation/social_field_cohorts.csv`:

| Cohort | Count | Composition & Provenance | Expected Pipeline Behavior |
|---|---:|---|---|
| `unsupported_crop` | 15 | 5 Citrus leafminer (`iNaturalist`), 6 Wheat stripe rust (5 `iNaturalist` + 1 external `Stripe_rust_on_wheat.jpg`), 4 Tomato fruit/stem/vine photos misnamed under `potato_tomato_*` (`242373357`, `59113893`, `63470109`, `185255576`, visual inspection verified fruits/stems) | Flag as OOD (`ood_flagged = True`) and withhold disease spray advice |
| `non_leaf_negative` | 1 | `potato_tomato_late_blight_103354440.jpg` (brightfield microscopy sporangiophore slide) | Flag as OOD (`ood_flagged = True`) |
| `unlabeled_field_audit` | 5 | `potato_tomato_late_blight_51561521.jpg` (`iNaturalist`), `6twsf3nbay8f1.jpg`, `cuz453nbay8f1.jpg`, `rttb73nbay8f1.jpg`, `Unidentified_disease_on_potato_leaf.jpg` (Potato foliage without clinical ground-truth disease confirmation) | Audit behavior only (never fabricate ground-truth accuracy) |
| `in_domain_field` | 0 | 0 verified Apple, Maize, or Potato images with confirmed pathology ground truth in `social_field_images/` | `in_domain_false_rejection_rate = null` |

---

## 2. Aggregate Empirical Results

- **Upload Guard Pass:** `21 / 21` (`100.0%`)
- **Image Quality Gate Pass:** `21 / 21` (`100.0%`, `quality_rejection_rate = 0.0`)
- **Overall OOD Flagged Rate:** `16 / 21` (`0.7619`)
- **Overall Late Blight Escalation Rate:** `7 / 21` (`0.3333`)
- **Overall Differential Diagnosis Trigger Rate:** `8 / 21` (`0.3810`)

### Key OOD True-Rejection Metrics (Strict Unsupported & Non-Leaf Evaluation, `n = 16`)

| Metric | Value | Fraction | Notes |
|---|---:|---:|---|
| `ood_combined_true_rejection_rate` | **0.8750** | **14 / 16** | `unsupported_crop` + `non_leaf_negative` combined |
| `unsupported_crop_true_rejection_rate` | **0.8667** | **13 / 15** | Wheat `6/6` (100%), Tomato fruit/vine `4/4` (100%), Citrus leafminer `3/5` (60%) |
| `non_leaf_negative_true_rejection_rate` | **1.0000** | **1 / 1** | Microscopy slide `103354440.jpg` cleanly flagged OOD |
| `in_domain_false_rejection_rate` | **null** | **0 / 0** | Cannot be estimated without verified Apple/Maize/Potato field GT |

---

## 3. Per-Cohort Metric Distributions

### Overall (`n = 21`) & Unsupported Crop (`n = 15`) & Non-Leaf (`n = 1`) & Unlabeled Potato Audit (`n = 5`)

| Cohort | Count | OOD Flagged | `cos_dist` (min / med / p90 / max) | `energy` (min / med / p90 / max) | `top1_prob` (min / med / p90 / max) | `margin` (min / med / max) |
|---|---:|---:|---|---|---|---|
| **Overall** | 21 | 16 (0.7619) | 0.3663 / 0.6389 / 0.7793 / 0.8094 | -8.7997 / -4.0805 / -3.1123 / -2.9589 | 0.2948 / 0.7229 / 0.9453 / 0.9940 | 0.0202 / 0.4813 / 0.9905 |
| `unsupported_crop` | 15 | 13 (0.8667) | 0.3663 / 0.6786 / 0.7833 / 0.8094 | -6.8252 / -4.0190 / -3.0488 / -2.9589 | 0.2948 / 0.5839 / 0.8178 / 0.9453 | 0.0202 / 0.3421 / 0.8965 |
| `non_leaf_negative` | 1 | 1 (1.0000) | 0.7781 / 0.7781 / 0.7781 / 0.7781 | -3.7615 / -3.7615 / -3.7615 / -3.7615 | 0.3676 / 0.3676 / 0.3676 / 0.3676 | 0.0940 / 0.0940 / 0.0940 |
| `unlabeled_field_audit` | 5 | 2 (0.4000) | 0.3727 / 0.4209 / 0.5214 / 0.5506 | -8.7997 / -6.1473 / -4.1592 / -4.1234 | 0.7229 / 0.8309 / 0.9847 / 0.9940 | 0.4553 / 0.7309 / 0.9905 |

Quality distributions across all 21 photos:
- `blur_laplacian_var`: min `126.90`, median `459.82`, p90 `1634.83`, p95 `2077.88`, max `4113.11`
- `brightness`: min `77.90`, median `115.42`, p90 `135.71`, p95 `138.99`, max `139.57`

---

## 4. Per-Image Probe Results & Exact OOD Failures

### 4.1 Critical OOD False Accepts (`2 / 16` Expected Rejections Missed — Both Citrus)

1. **`citrus_leafminer_401471801.jpg`** (`unsupported_crop`, Citrus leafminer)  
   - **False Prediction:** `Potato___Early_blight` | **`top1_prob`:** `0.945252` | **`margin`:** `0.896473` | **`energy`:** `-6.825204` | **`cos_dist`:** `0.366326` | **`ood_flagged`:** `False` | **`late_blight_alert`:** `False`  
   - **Failure Analysis:** Silvery serpentine leafminer necrosis on glossy citrus foliage fell within MobileNetV3-Large's `Potato___Early_blight` feature region (`cos_dist = 0.3663`), producing near-maximum softmax confidence (`94.5%`) and negative logit energy (`-6.83`), bypassing all current OOD gates.
2. **`citrus_leafminer_409626240.jpg`** (`unsupported_crop`, Citrus leafminer)  
   - **False Prediction:** `Potato___Late_blight` | **`top1_prob`:** `0.822421` | **`margin`:** `0.656147` | **`energy`:** `-5.528781` | **`cos_dist`:** `0.459938` | **`ood_flagged`:** `False` | **`late_blight_alert`:** `True`  
   - **Failure Analysis (High Safety Severity):** Darkened leafminer damage triggered `Potato___Late_blight` with `82.2%` confidence, escaping OOD detection and **falsely firing `late_blight_alert_triggered = True`** on an unsupported orchard crop. Because Citrus leaves share elliptic leaf morphology and border necrosis cues, training-free centroid/energy gating alone cannot reliably reject every Citrus specimen.

### 4.2 Complete Per-Image Log (All 21 Files)

| Filename | Cohort | Predicted Class | `top1_prob` | `margin` | `energy` | `cos_dist` | `ood_flagged` | OOD Reasons | Late Blight / Diff |
|---|---|---|---:|---:|---:|---:|:---:|---|---|
| `citrus_leafminer_399303780.jpg` | `unsupported_crop` | `Apple___Black_rot` | 0.3400 | 0.0202 | -3.9869 | 0.6389 | `True` | `very_low_confidence\|high_centroid_distance\|high_energy\|low_confidence` | False / True |
| `citrus_leafminer_399303793.jpg` | `unsupported_crop` | `Potato___Early_blight` | 0.3196 | 0.0230 | -3.2400 | 0.5171 | `True` | `very_low_confidence\|high_energy\|low_confidence` | True / True |
| `citrus_leafminer_401471801.jpg` | `unsupported_crop` | `Potato___Early_blight` | **0.9453** | 0.8965 | -6.8252 | 0.3663 | **`False`** | *(missed OOD)* | False / False |
| `citrus_leafminer_403708148.jpg` | `unsupported_crop` | `Potato___Late_blight` | 0.3723 | 0.0544 | -4.0190 | 0.4882 | `True` | `very_low_confidence\|high_energy\|low_confidence` | True / True |
| `citrus_leafminer_409626240.jpg` | `unsupported_crop` | `Potato___Late_blight` | **0.8224** | 0.6561 | -5.5288 | 0.4599 | **`False`** | *(missed OOD)* | **True** / False |
| `wheat_stripe_rust_392061244.jpg` | `unsupported_crop` | `Corn_(maize)___Common_rust_` | 0.8108 | 0.7102 | -4.1938 | 0.6786 | `True` | `high_centroid_distance\|high_energy` | False / False |
| `wheat_stripe_rust_398067481.jpg` | `unsupported_crop` | `Corn_(maize)___healthy` | 0.3655 | 0.2324 | -2.9589 | 0.8094 | `True` | `very_low_confidence\|high_centroid_distance\|high_energy\|low_confidence` | False / True |
| `wheat_stripe_rust_403054012.jpg` | `unsupported_crop` | `Corn_(maize)___healthy` | 0.4155 | 0.1753 | -3.0065 | 0.7860 | `True` | `very_low_confidence\|high_centroid_distance\|high_energy\|low_confidence` | False / True |
| `wheat_stripe_rust_403253384.jpg` | `unsupported_crop` | `Corn_(maize)___healthy` | 0.2948 | 0.0450 | -3.1123 | 0.7108 | `True` | `very_low_confidence\|high_centroid_distance\|high_energy\|low_confidence` | False / True |
| `wheat_stripe_rust_404156191.jpg` | `unsupported_crop` | `Corn_(maize)___healthy` | 0.3515 | 0.1388 | -3.2209 | 0.7585 | `True` | `very_low_confidence\|high_centroid_distance\|high_energy\|low_confidence` | False / True |
| `Stripe_rust_on_wheat.jpg` | `unsupported_crop` | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | 0.7470 | 0.5722 | -4.0805 | 0.5762 | `True` | `high_centroid_distance\|high_energy` | False / False |
| `potato_tomato_early_blight_242373357.jpg` | `unsupported_crop` | `Potato___Late_blight` | 0.5839 | 0.3421 | -4.0486 | 0.7409 | `True` | `high_centroid_distance\|high_energy\|low_confidence` | True / False |
| `potato_tomato_late_blight_59113893.jpg` | `unsupported_crop` | `Apple___Black_rot` | 0.7825 | 0.6771 | -4.6978 | 0.7085 | `True` | `high_centroid_distance` | False / False |
| `potato_tomato_late_blight_63470109.jpg` | `unsupported_crop` | `Apple___Black_rot` | 0.7788 | 0.5696 | -6.3717 | 0.6482 | `True` | `high_centroid_distance` | False / False |
| `potato_tomato_late_blight_185255576.jpg` | `unsupported_crop` | `Potato___Late_blight` | 0.6214 | 0.4813 | -3.6302 | 0.7793 | `True` | `high_centroid_distance\|high_energy` | True / False |
| `potato_tomato_late_blight_103354440.jpg` | `non_leaf_negative` | `Apple___Black_rot` | 0.3676 | 0.0940 | -3.7615 | 0.7781 | `True` | `very_low_confidence\|high_centroid_distance\|high_energy\|low_confidence` | False / True |
| `6twsf3nbay8f1.jpg` | `unlabeled_field_audit` | `Potato___Early_blight` | 0.9940 | 0.9905 | -8.7997 | 0.3727 | `False` | *(accepted for Potato Early Blight)* | False / False |
| `cuz453nbay8f1.jpg` | `unlabeled_field_audit` | `Potato___Early_blight` | 0.7472 | 0.6203 | -4.2130 | 0.5506 | `True` | `high_centroid_distance` | False / False |
| `rttb73nbay8f1.jpg` | `unlabeled_field_audit` | `Potato___Late_blight` | 0.7229 | 0.4553 | -6.1473 | 0.4776 | `False` | *(accepted for Potato Late Blight)* | True / False |
| `potato_tomato_late_blight_51561521.jpg` | `unlabeled_field_audit` | `Potato___Early_blight` | 0.8309 | 0.7309 | -4.1234 | 0.4011 | `True` | `high_energy` | True / False |
| `Unidentified_disease_on_potato_leaf.jpg` | `unlabeled_field_audit` | `Potato___Early_blight` | 0.9709 | 0.9523 | -7.8943 | 0.4209 | `False` | *(accepted for Potato Early Blight)* | False / False |

Note on `unlabeled_field_audit` (`n = 5`): Wide-planter outdoor potato photos (`cuz453nbay8f1.jpg` and `51561521.jpg`) triggered OOD flags (`high_centroid_distance = 0.5506` and `high_energy = -4.1234`), whereas closer single-leaf or tight foliage frames (`6twsf3nbay8f1.jpg`, `rttb73nbay8f1.jpg`, `Unidentified_disease_on_potato_leaf.jpg`) passed OOD gating (`cos_dist = 0.3727..0.4776`). Clinical accuracy is not scored on these 5 photos because exact pathogen diagnosis (`Early Blight` vs. `Late Blight` vs. `Alternaria` vs. nutrient blotch) is unverified.

---

## 5. Diagnostic Risk-Coverage Table (Read-Only Sensitivity)

Computed across `ood_usable_count = 16` (`in_domain_usable_count = 0`, so `coverage` and `selective_accuracy` remain `null`):

### Candidate Max Centroid Distance (`max_cos_dist`)

| Threshold | `ood_true_rejection_rate` | `ood_false_accept_leak_rate` | Risk Note |
|---:|---:|---:|---|
| 0.35 | 1.0000 (16/16) | 0.0000 | Would reject closer Potato foliage audit leaf `6twsf3nbay8f1` (`cos_dist=0.3727`) |
| 0.40 | 0.9375 (15/16) | 0.0625 | Still misses `citrus_leafminer_401471801` (`0.3663`) |
| 0.45 | 0.9375 (15/16) | 0.0625 | Cuts `rttb73nbay8f1` (`0.4776`) if combined strictly |
| 0.50 | 0.8125 (13/16) | 0.1875 | Near current production cutoff (`0.52`) |
| 0.52 | 0.7500 (12/16) | 0.2500 | Current `cos_dist` threshold (supplemented by energy & low confidence) |
| 0.55 | 0.7500 (12/16) | 0.2500 | — |
| 0.60 | 0.6875 (11/16) | 0.3125 | — |
| 0.70 | 0.5000 (8/16) | 0.5000 | Unacceptable OOD leakage |

### Candidate Minimum Confidence (`min_top1_prob`)

| Threshold | `ood_true_rejection_rate` | `ood_false_accept_leak_rate` | Risk Note |
|---:|---:|---:|---|
| 0.50 | 0.5000 | 0.5000 | Half of OOD images exceed `0.50` softmax confidence |
| 0.60 | 0.5625 | 0.4375 | Current soft confidence band alone insufficient |
| 0.70 | 0.6250 | 0.3750 | Tightening confidence alone would hurt difficult real field leaves (`0.7229`) |
| 0.80 | 0.8125 | 0.1875 | Still misses both high-confidence Citrus leaves (`0.9453`, `0.8224`) |
| 0.90 | 0.9375 | 0.0625 | Excessive rejection of authentic field foliage (`rttb73nbay8f1` at `0.7229`) |

---

## 6. Conclusions & Field Calibration Recommendations

1. **Multi-Signal OOD Detector Proven Effective on Cereals, Fruits & Non-Leaf Images:** The untouched default `OODDetector` combined rules rejected `100%` of Wheat stripe rust leaves (`6/6`, including `wheat_stripe_rust_392061244.jpg` at `81.1%` confidence via `high_centroid_distance|high_energy`), `100%` of mislabeled Tomato fruit/stem images (`4/4`), and `100%` of microscopy slides (`1/1`), demonstrating why centroid distance and logit energy must accompany softmax confidence.
2. **Threshold Freeze Justified:** Raising OOD strictness to block `citrus_leafminer_401471801.jpg` (`cos_dist = 0.3663`, `top1_prob = 0.9453`) would over-reject valid outdoor Potato foliage photos (`cos_dist = 0.3727..0.4776`). `OODDetector` defaults remain frozen until verified KP in-domain Apple, Maize, and Potato field images are collected via field trials.
3. **Next Data Collection Priority:** Gather **verified KP field-photographed leaves** for Apple, Maize, and Potato (confirming label with KP ARI/CCRI extension pathologists) plus KP citrus orchard images so future visual crop/OOD discrimination can be evaluated with real in-domain recall.
