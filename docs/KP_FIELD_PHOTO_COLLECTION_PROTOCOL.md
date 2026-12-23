# KP Field Photo Collection Protocol (`data/kp_field_photos/`)

This protocol defines how real smartphone leaf photographs captured across Khyber Pakhtunkhwa districts (e.g., Peshawar, Charsadda, Nowshera, Mardan, Swabi, Swat, Mansehra, D.I. Khan) should be organized and documented before running `evaluation/field_probe.py` or `src/vision/train_field_v2.py`.

---

## 1. Folder Organization Rules

- Place captured smartphone photos under `data/kp_field_photos/` (gitignored via `.gitignore` — raw large photos are never committed to Git).
- Do **not** mix field images with `data/splits/test.csv` or `social_field_images/`.
- Copy [data/kp_field_manifest_template.csv](file:///c:/Users/DELL/Downloads/kp-smart-crop-doctor/data/kp_field_manifest_template.csv) to `data/kp_field_photos/manifest.csv` and log one row per captured photo.

---

## 2. Exact Manifest Schema

Every column matches `src/vision/train_field_v2.py` group-isolation requirements (`farm_id` / `session_id`) and `evaluation/field_probe.py` cohort audits:

| Column | Allowed / Expected Values | Purpose |
|---|---|---|
| `filename` | Exact image filename or relative path inside `data/kp_field_photos/` | Unique file lookup key |
| `crop` | Canonical crop (`Apple`, `Maize`, `Potato`, `Wheat`, `Sugarcane`, `Citrus`, `Tobacco`, `Tomato`, `Onion`, `Peach_Plum`) | Crop-gating & unsupported-crop audit |
| `disease_class` | Exact 11-class label if verified (e.g. `Potato___Late_blight`), or `knowledge_only_OOD` / `unverified` | Ground truth label (never fabricate) |
| `district` | KP district (`Peshawar`, `Mardan`, `Charsadda`, `Nowshera`, `Swabi`, `Swat`, `Haripur`, `DI_Khan`, etc.) | Geographic provenance tracking |
| `farm_id` | Unique farm/orchard ID (e.g. `PES_FARM_01`, `MRD_FARM_04`) | Primary leakage-isolation group key (`train_field_v2.py`) |
| `session_id` | Unique date+lighting capture session ID (e.g. `2026_12_AM_01`) | Secondary leakage-isolation group key |
| `lighting` | `diffused_daylight`, `direct_sun`, `morning_dew`, `overcast`, `shade` | Environmental robustness auditing |
| `verified_by` | Specialist name & affiliation (e.g. `Dr. A. Khan (ARI Tarnab)`) or `self_unverified` | Distinguishes verified ground truth from unverified field audits |
| `split_role` | `external_field_eval` (strict held-out), `train_candidate`, or `val_candidate` | Ensures zero accidental contamination of evaluation sets |

---

## 3. Smartphone Capture Checklist (KP Field Conditions)

1. **Single-Leaf Framing:** Hold phone 15–20 cm from **one symptomatic or healthy leaf** against natural crop foliage or a neutral sleeve — avoid whole-field wide canopy shots when testing single-leaf diagnosis.
2. **Avoid Flash Glare:** Shoot in open shade or diffused daylight with flash turned off.
3. **Include Same-Site Controls:** For every diseased plant session, capture at least 2 healthy control leaves from nearby healthy plants in the same `farm_id` + `lighting` condition so healthy false-positive rates are measured honestly.
4. **Never Auto-Label Uncertain Lesions:** If nutrient deficiency, abiotic sunburn, or insect damage mimics fungal blight without pathologist confirmation, mark `disease_class=unverified` and `verified_by=self_unverified`.
5. **Multi-View Isolation:** Multiple photos of the same plant/farm must share identical `farm_id` and `session_id` so `partition_field_v2_records()` keeps every photo from that farm together inside a single split.
