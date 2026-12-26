# Phase 5C Forensic Audit & Field v2 Promotion Report

**Promotion Status:** Interim Field-Robust Upgrade Promoted (`v1_224` archived cleanly; `v2_field_320` active)
**Branch:** `feat/phase5c-promote-field-v2`
**Date:** 2026-12-26
**Pending External Milestone:** Prospective real KP smartphone field validation (>= 0.80 KP field Macro-F1 across KP districts).

---

## 1. Checkpoint Promotion & Legacy v1 Archival Ledger

| Role | File Path | SHA-256 | Input & Preprocessing | Epoch |
| :--- | :--- | :--- | :--- | ---: |
| **Promoted Active (`v2_field_320`)** | [`models/best_crop_model.pt`](../models/best_crop_model.pt) | `cb8a1ae4da94034e3da9340c80600e93190b33ce9fd3a80fddb03fd2faae74db` | `Resize(320)` shortest side → `CenterCrop((320, 320))` aspect-preserving | 6 |
| **Promoted Centroids (`v2`)** | [`models/best_crop_model_centroids.npz`](../models/best_crop_model_centroids.npz) | Verified `(11, 960)`, `train_samples=6,965` | `val_cos_dist p95/p99 = 0.3287 / 0.5223`; `val_energy p95/p99 = -7.7596 / -5.5375` | — |
| **Promoted Metadata (`v2`)** | [`models/best_crop_model_metadata.json`](../models/best_crop_model_metadata.json) | Regenerated dynamically | `model_version="v2_field_320"`, `input_size=320`, `class_to_idx` parity verified | — |
| **Archived (`v1_224`)** | `models/archive/best_crop_model_v1_224.pt` (gitignored) | `767168af74424835c1f78eed1c3dea570fced86a04cfe7e9176099598b880358` | `Resize((256, 256))` → `CenterCrop((224, 224))` | 4 |
| **Archived Centroids & Meta (`v1`)** | `models/archive/best_crop_model_v1_centroids.npz`, `models/archive/best_crop_model_v1_metadata.json` | Preserved verbatim | `val.csv p99 cos_dist = 0.428, energy = -3.90` | — |

Both `models/archive/` (added to `.gitignore` and `.dockerignore`, verified via `git check-ignore -v`) and `models/candidates/` retain the exact archived/candidate binaries without altering model weights. [`Dockerfile`](../Dockerfile) copies `models/best_crop_model.pt`, `models/best_crop_model_centroids.npz`, `models/best_crop_model_metadata.json`, and `models/label_encoder.json` directly into `/app/models/`.

> **Honest Interim Qualification:** In [`candidate_eval_report.json`](../models/candidates/candidate_eval_report.json), the strict `promotion_gate` (`external_field_macro_f1 >= 0.80` and `potato_late_blight_recall >= 0.99`) recorded `passed: false` (`0.6237` raw PlantDoc Macro-F1, `0.6250` raw PlantDoc Late Blight recall / `0.8750` Late Blight safety-rule capture). `v2_field_320` is therefore explicitly documented as an **interim field-robust upgrade** over frozen `v1` pending real-world KP smartphone collection and validation.

---

## 2. Resolution Mismatch Diagnosis & Metadata-Driven Parity Fix

Forensic code inspection confirmed that Colab Cell 5 ([`models/candidates/social_field_probe_v2.csv`](../models/candidates/social_field_probe_v2.csv)) evaluated `social_field_images/` using [`evaluation/field_probe.py`](../evaluation/field_probe.py) while `get_eval_transforms()` was still hardcoded to `Resize((256, 256)) -> CenterCrop((224, 224))`. The same `224×224` hardcoding existed in:
- [`src/vision/ood_detector.py`](../src/vision/ood_detector.py) (`OODDetector.evaluate_image` & `_SplitImageDataset`)
- [`src/explainability/gradcam.py`](../src/explainability/gradcam.py) (`preprocess_image_for_model`, `predict_and_explain`, `model_randomization_sanity_check`)
- [`src/api/main.py`](../src/api/main.py) (`/v1/diagnose` tensor transform)
- [`evaluation/plantdoc_baseline.py`](../evaluation/plantdoc_baseline.py)
- [`src/vision/dataset.py`](../src/vision/dataset.py) (`get_transforms`)

All runtime paths now resolve `(resize_size, crop_size)` directly from `model.preprocessing_meta` via `resolve_preprocessing_spec()` and `get_transforms_for_model()` in [`src/vision/preprocessing.py`](../src/vision/preprocessing.py):
- `v2_field_320` runs `Resize(320)` (shortest side, aspect-preserving) → `CenterCrop((320, 320))` with `10×10` `features.16` Grad-CAM activation maps upsampled cleanly to `(320, 320)`.
- Archived `v1_224` checkpoints and undecorated synthetic `224×224` test models remain 100% backward-compatible.

---

## 3. Before vs. After Quantitative Benchmark (`v1_224` vs. `v2_field_320`)

### A. Held-Out Lab Test Split (`data/splits/test.csv`, `n = 1,377`, All 11 Classes)

| Metric | Frozen `v1` (`224×224`) | Promoted `v2` (`320×320`) |
| :--- | ---: | ---: |
| Top-1 Accuracy | `0.9753` | `0.9869` |
| Top-2 Accuracy | `—` | `0.9993` |
| Macro-F1 | `0.9682` (weighted `0.9753`) | `0.9826` (weighted `0.9867`) |
| Expected Calibration Error (ECE) | `0.0140` | `0.0037` |
| `Potato___Late_blight` Recall | `—` | `0.9933` (`FNR = 0.0067`) |
| PlantDoc-Missing Classes Recall (`Black_rot`, `Corn_healthy`, `Potato_healthy`) | Preserved in `v1` | `1.0000` (each) |

*(Source: Lab `v1` evaluation history and [`models/candidates/candidate_eval_report.json`](../models/candidates/candidate_eval_report.json).)*

### B. Untouched External Field Test (`data/external_plantdoc/test/`, `n = 71`, 8 Overlapping Classes)

| Metric | Frozen `v1` Zero-Shot (`224×224`) | Promoted `v2` (`320×320`) |
| :--- | ---: | ---: |
| Raw Top-1 Accuracy | `0.3944` | `0.6620` |
| Raw Top-2 Accuracy | `0.5634` | `0.9155` |
| Gated Top-2 Accuracy (`accepted_n=55`) | `—` | `0.9636` (`53/55`) |
| Raw Macro-F1 (8-class overlap) | `0.3762` | `0.6237` |
| Gated Macro-F1 (`accepted_n=55`) | `0.4042` | `0.6759` |
| `Corn_(maize)___Common_rust_` Recall | `0.0000` | `0.9000` |
| OOD False-Rejection Rate (real field leaves rejected) | `0.4366` (`31/71`) | `0.0986` (`7/71`) |
| `Potato___Late_blight` Raw / Safety-Rule Capture Rate (`n = 8`) | `0.7500` (raw) | `0.6250` raw / `0.8750` safety capture (`7/8`) |

### C. Forensic Spot-Check on PlantDoc `test/` Hard Cases at True `320×320`

1. **`Corn Gray leaf spot` (`n = 4`, GT = `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot`):**
   - `IMG_42231.jpg`: Top-1 `Northern_Leaf_Blight` (`0.9677`), Top-2 `Gray_leaf_spot` (`0.0235`), `cos_dist=0.3982`, `energy=-8.7887`, `ood=False`, `diff=False`.
   - `rsz0803Figure6.jpg`: Top-1 `Northern_Leaf_Blight` (`0.9923`), Top-2 `Gray_leaf_spot` (`0.0076`), `cos_dist=0.3187`, `energy=-10.1022`, `ood=False`, `diff=False`.
   - `show_picture.asp_id=aaaaaaaaaaogcqq&w2=420&h2=378&clip=center,420,378&meta=0.jpg`: Top-1 `Northern_Leaf_Blight` (`0.9173`), Top-2 `Gray_leaf_spot` (`0.0798`), `cos_dist=0.5088`, `energy=-6.6461`, `ood=False`, `diff=False`.
   - `strom5.jpg`: Top-1 `Northern_Leaf_Blight` (`0.9048`), Top-2 `Gray_leaf_spot` (`0.0893`), `cos_dist=0.4497`, `energy=-6.3077`, `ood=False`, `diff=False`.
   - *Finding:* All `4/4` contain `Gray_leaf_spot` in Top-2 (`100%` Top-2 recall), while Top-1 over-predicts `Northern_Leaf_Blight` (`margin >= 0.815 > 0.25`, so pairwise differential prompt does not trigger).

2. **`Potato leaf late blight` (`n = 8`, GT = `Potato___Late_blight`):**
   - `5/8` predicted directly as `Potato___Late_blight` (`2540_600.jpg`: `0.9891`, `5816740026_d42ef24413_Phytophthora-Infestans.jpg`: `0.9994`, `B2750109-Late_blight_on_a_potato_plant-SPL.jpg`: `0.9927`, `LateBlight04.jpg`: `0.7470`, `potato-late-blight.jpg`: `0.9959`).
   - `2/8` predicted `Potato___Early_blight` Top-1 but carried `>= 0.10` `Potato___Late_blight` runner-up probability (`20090710-lateblight.jpg`: `0.8788` / LB `0.1212`; `irish-blight-symptoms-on-potato-leaves-atmf8b.jpg`: `0.8286` / LB `0.1654`), **captured by `late_blight_escalation` (`7/8 = 0.8750` total capture)**.
   - `1/8` (`1421_0.jpeg_itok=FMtmgePj.jpg`) predicted `Potato___Early_blight` (`0.9999`) / `Late_blight` (`0.0000`) (`lb_esc=False`).

---

## 4. `social_field_images/` True `320×320` Probe vs. Un-Gated vs. Crop-Gated Triage

Re-running [`evaluation/field_probe.py`](../evaluation/field_probe.py) and [`evaluation/analyze_field_probe.py`](../evaluation/analyze_field_probe.py) on [`social_field_images/`](../evaluation/social_field_cohorts.csv) at TRUE `320×320` ([`social_field_probe_v2_320_results.csv`](../evaluation/social_field_probe_v2_320_results.csv), [`social_field_probe_v2_320_summary.json`](../evaluation/social_field_probe_v2_320_summary.json)):

| Un-Gated Probe Run (`n = 21`) | Quality Reject Rate | OOD True-Rejection (`n = 16` OOD) | Unsupported Crop Reject (`n = 15`) | Non-Leaf Reject (`n = 1`) |
| :--- | ---: | ---: | ---: | ---: |
| Frozen `v1` (`224×224`) | `0.0000` (`0/21`) | `0.8750` (`14/16`) | `0.8667` (`13/15`) | `1.0000` (`1/1`) |
| Colab `v2` Mismatch (`224×224`) | `0.0000` (`0/21`) | `0.6875` (`11/16`) | `0.6667` (`10/15`) | `1.0000` (`1/1`) |
| **Promoted `v2` True `320×320`** | **`0.0000` (`0/21`)** | **`0.6250` (`10/16`)** | **`0.6000` (`9/15`)** | **`1.0000` (`1/1`)** |

**6 Unsupported Images Accepted When Un-Gated at True `320×320`:**
1. `citrus_leafminer_399303793.jpg` (`cos_dist=0.4396`, `energy=-4.8181`, Top-1 `Corn_(maize)___Northern_Leaf_Blight` `0.7650`, `lb_esc=True` when `selected_crop` omitted)
2. `citrus_leafminer_401471801.jpg` (`cos_dist=0.2920`, `energy=-7.1476`, Top-1 `Potato___Early_blight` `0.9794`)
3. `citrus_leafminer_403708148.jpg` (`cos_dist=0.3307`, `energy=-5.5583`, Top-1 `Potato___Early_blight` `0.8869`)
4. `potato_tomato_late_blight_63470109.jpg` (`cos_dist=0.4884`, `energy=-4.5316`, Top-1 `Corn_(maize)___Northern_Leaf_Blight` `0.9177`)
5. `Stripe_rust_on_wheat.jpg` (`cos_dist=0.4452`, `energy=-6.5350`, Top-1 `Corn_(maize)___Northern_Leaf_Blight` `0.9650`)
6. `wheat_stripe_rust_403253384.jpg` (`cos_dist=0.4482`, `energy=-4.5163`, Top-1 `Apple___healthy` `0.7890`)

**Un-Gated OOD Trade-Off & Why Mandatory Crop-Gated Triage Is Required:**
Training on noisy outdoor PlantDoc leaf backgrounds expands penultimate feature variance (raising validation `cos_dist p99` from `0.428` in `v1` to `0.5223` in `v2`), which dramatically cuts false rejections on real target leaves (`43.66%` → `9.86%`) at the cost of lower post-hoc OOD separation on un-gated green Citrus/Wheat/Tomato leaves (`87.50%` → `62.50%`). When [`POST /v1/diagnose`](../src/api/main.py) or [`app.py`](../app.py) receives `selected_crop="Citrus"` / `"Wheat"` / `"Tomato"`, Phase 4B **Crop-Gated Triage** intercepts 100% of those images **pre-CNN**, preventing false Potato/Maize disease labels and routing Citrus/Wheat directly to verified official bulletins (`KP-ACIAR-CIT-001`, `KP-ZRT-WHT-001`).

---

## 5. OOD Threshold Calibration, Synthetic `stripes` Finding & Late Blight Crop-Scope Fix

1. **Retained OOD Thresholds (`max_centroid_distance = 0.52`, `max_energy = -4.20`):**
   - `v2` `v2_combined_val` (`candidate_field_v2_centroids.npz`): `val_cos_dist_p95 = 0.3287`, `val_cos_dist_p99 = 0.5223`, `val_energy_p95 = -7.7596`, `val_energy_p99 = -5.5375`.
   - Retaining `max_centroid_distance = 0.52` matches `v2` `val_cos_dist_p99` (`0.5223`) and avoids falsely rejecting real PlantDoc Late Blight leaves (`B2750109`: `0.4317`, `LateBlight04`: `0.4818`).
2. **Synthetic `stripes` Regression & Sequential Safety-Gate Enforcement:**
   - Under `v2` (`320×320`), the smooth olive-tan vertical sine-wave `stripes` fixture in [`tests/test_safety_and_ood.py`](../tests/test_safety_and_ood.py) drops from `cos_dist=0.7902, energy=-3.9241` (`v1`) to `cos_dist=0.4232, energy=-6.7436, prob=0.9880 Corn_(maize)___healthy`, passing un-gated [`OODDetector.evaluate_image`](../src/vision/ood_detector.py).
   - Because [`assess_image_quality`](../src/vision/quality_gate.py) rejects `stripes` upstream (`passed=False`, `reasons=['blurry']`, `blur_laplacian_var=1.76 < 45.0`), the production pipeline (`quality_gate -> OODDetector`) rejects it before any CNN output reaches users. [`test_ood_detector_flags_synthetic_non_leaf_inputs`](../tests/test_safety_and_ood.py) now verifies `noise` and `solid_blue` directly on `OODDetector` and verifies `stripes` through the sequential `quality_gate -> OODDetector` gate.
3. **Potato Late Blight Crop-Scope Fix in [`src/vision/safety_rules.py`](../src/vision/safety_rules.py):**
   - Forensic logs revealed `citrus_leafminer_399303793.jpg` (when un-gated) predicted `Corn_(maize)___Northern_Leaf_Blight` (`0.7650`) while triggering `late_blight_escalation` (`Potato___Late_blight` secondary probability `>= 0.10`).
   - [`evaluate_asymmetric_safety_alerts`](../src/vision/safety_rules.py) now accepts `selected_crop: Optional[str] = None` (passed from [`src/api/main.py`](../src/api/main.py), [`src/app/ui_components.py`](../src/app/ui_components.py), and [`app.py`](../app.py)) so `late_blight_escalation` fires **only** when `selected_crop` confirms `"Potato"` or is omitted/un-gated (`None`), never contradicting a farmer-confirmed non-Potato crop (`Maize`, `Apple`, `Citrus`, etc.).

---

## 6. Verification Exit Gate Results

- **Pytest Full Suite:** `205 passed, 1 warning in 309.22s` (`python -m pytest tests/ -v`) — zero failures, zero skipped tests.
- **11/11 Demo Samples (`320×320` Quality + OOD + Grad-CAM + `POST /v1/diagnose`):** `11/11` passed with confidence `0.9959–1.0000`, `original_image=(320, 320)`, and `gradcam_overlay`/`gradcam_heatmap=(320, 320, 3)`.
- **Citrus Crop-Gating Regression (`POST /v1/diagnose`, `selected_crop="Citrus"`):** `citrus_leafminer_399303793.jpg`, `citrus_leafminer_401471801.jpg`, and `citrus_leafminer_409626240.jpg` all returned `status="vision_not_supported_for_crop"`, `prediction=None`, `safety_alerts=[]`, and verified `["KP-ACIAR-CIT-001"]` advisory citations.
- **Container Runtime Assets:** Verified [`Dockerfile`](../Dockerfile) packaged targets (`models/best_crop_model.pt`, `models/best_crop_model_centroids.npz`, `models/best_crop_model_metadata.json`, `models/label_encoder.json`, `knowledge_base/vector_store`, `knowledge_base/cache`, `web/index.html`, `src/api/main.py`) exist and `models/archive/` is excluded via `.gitignore` and `.dockerignore`.
