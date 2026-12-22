# Stage 1 Real-Data Intake & Compatibility Audit Report

**Date:** 2026-12-22  
**Branch / Baseline:** `feat/phase3-farmer-api-and-journal` (`1ebc921`, 153/153 passing)  
**Scope:** Strictly read-only inspection of `kp_real_data/` and `social_field_images/` plus pipeline readiness review. No weights, FAISS/BM25 indices, code, or raw assets were modified.

---

## Executive Summary

| Intake Folder | Files & Size | Key Audit Outcome | Blocking Stage 2 Decisions |
| :--- | :--- | :--- | :--- |
| **`kp_real_data/`** | **17 PDFs** (`0` non-PDFs), **191.27 MB** (`200,557,419` bytes) | **9 PDFs** have clean digital English text (`5` agronomic/soil guides + `1` AEZ book + `3` MNFSR statistical books); **2 PDFs** have severe font/glyph corruption (`worldveg_safer_tomato_production.pdf` has **113,693 `/gNN` tokens**; `pbs_7th_agri_census_2024_kp.pdf` has **NUL `\u0000` + reversed Urdu presentation forms**); **6 PDFs** are scanned or curved-vector CorelDRAW files (`0` to `92` extractable characters) with no OCR engine installed. | Provenance URLs/authorities, handling of scanned/glyph-broken PDFs (`worldveg`, `parc_potato_diseases`, CorelDRAW booklets), statistical vs. advisory inclusion, chemical dosage handling in KP Wheat/Maize guides, and non-10-crop scope (`Pulses`, `Rice`). |
| **`social_field_images/`** | **21 JPEGs + 1 CSV** (`social_field_manifest.csv`), **9.98 MB** (`10,462,233` bytes) | **21/21** pass `upload_guard` and **21/21** pass pixel-level `quality_gate`, stored in a **flat** folder (0 subfolders). **16** images appear in `social_field_manifest.csv`; **5** do not. Visual inspection shows **4 of 6 `potato_tomato_*` images are Tomato fruits/stems** (unsupported organ/crop), **1 is a brightfield microscope slide**, and only **1 (`51561521`)** is Potato foliage. Manifest observations are external non-Pakistan locations. | Host/disease ground truth for **4 unmanifested Potato photos** and **`potato_tomato_*`**, handling of `Stripe_rust_on_wheat.jpg` + microscope slide `103354440`, and strict eval-only confirmation. |
| **Repo & Git** | Both folders **untracked (`??`)** (`201.25 MB` combined) | Neither `kp_real_data/` nor `social_field_images/` is ignored in `.gitignore`. `src/rag/ingest.py` would silently index `/gNN` glyph garbage and CorelDRAW stubs unless patched before Stage 2. | Approval to add both folders (or keep external binaries ignored) in `.gitignore` and apply Stage 2 blockers cleanly. |

---

## 1. Inspection of `kp_real_data/`

- **Exact Path:** `c:\Users\DELL\Downloads\kp-smart-crop-doctor\kp_real_data`
- **File Type Breakdown:** **17 `.pdf` files** (`191.27 MB`). **0 CSV, Excel, JSON, TXT, or Markdown files.**
- **Installed PDF Extractors Checked:** `pypdf 6.19.0`, `pdfplumber 0.11.9` (`fitz`/`PyMuPDF` and `pytesseract` are not installed).

### 1.1 Complete Page-by-Page Audit Table (All 17 PDFs)

> Classification rule verified across every page via `pypdf` (`digital >= 100` non-whitespace chars, `sparse = 1–99` chars, `empty = 0` chars), spot-checked against `pdfplumber`:
> - `born-digital`: clean digital extraction across content pages.
> - `mixed`: born-digital text layer on content pages with occasional blank covers/plates (`empty` pages).
> - `scanned/empty`: `0` usable text pages (either `0` total chars or CorelDRAW curved outlines leaving only page numbers/titles).
> - `glyph-corrupted`: digital stream extracts corrupted `/gNN`, `(cid:...)`, `\u0000`, or reversed presentation forms.

| # | Filename | Size (MB) | Pages | `pypdf` Pages (`D / S / E`) | Non-WS Chars | Text-Layer Status | Language & Glyph Health | Present Provenance Cues | Missing `KPDocumentMetadata` Fields |
| :---: | :--- | ---: | ---: | :---: | ---: | :--- | :--- | :--- | :--- |
| 1 | `aciar_pakistan_citrus_handbook_v2.pdf` | 0.28 | 14 | `14 / 0 / 0` | 21,776 | **born-digital** | Clean English; minor bullet dingbats (`\uf082`, `\uf083`) | Author: `ACIAR` / Dr Andrew Krajewski; crop: `Citrus` (Kinnow/Sweet Orange); nutrition handbook | Exact `source_url_or_ref`, `publication_date` (PDF metadata dates `2015`/`2020`), KP `agro_zone`, `ACIAR` not yet in `SourceAuthority` enum |
| 2 | `kp_fall_armyworm_guide.pdf` | 4.16 | 5 | `0 / 5 / 0` | 29 | **scanned/empty** (CorelDRAW 9.337 curved outlines) | Only `"FALL ARMY WORM 1..5"`; `pdfplumber` matches (`25, 1, 1` chars) | PDF meta `/Title: Fall Army Worm Final.CDR`, `/Author: Naveed Sb`, `/CreationDate: 2024-08-07` | All body text requires OCR/transcription; official publisher/institution, `source_url_or_ref`, `crop` (`Maize` likely, unverified from prose), `agro_zone` |
| 3 | `kp_fruit_production_booklet.pdf` | 35.91 | 20 | `0 / 18 / 2` (`E`: 2, 20) | 85 | **scanned/empty** (CorelDRAW X7 curved outlines) | Only phone numbers & page numbers `1..17`; `pdfplumber` matches | PDF meta `/Title: Fruit Brochure.cdr`, `/Author: Aamir Ilyas`, `/CreationDate: 2016-12-13` | All body text requires OCR; institution, URL/ref, exact fruit crops inside (`Apple`/`Peach_Plum`/`Citrus`/others?), `agro_zone`, `language` (likely Urdu) |
| 4 | `kp_maize_production_technology.pdf` | 0.30 | 10 | `10 / 0 / 0` | 12,235 | **born-digital** | Clean English (`0` bad glyphs) | Authors: CCRI Pirsabak Nowshera (`M. Yasir Khan` et al.); Word meta `2025-03-11`; mentions Peshawar, Charsadda, Mardan, Swabi, Kohat, Hazara, Malakand, D.I. Khan; `Maize` (`2023`–`2024` stats) | Official `source_url_or_ref`, `safety_table` extraction review (contains explicit herbicide rate `200-300 ml/acre` & `Furadan` timing) |
| 5 | `kp_pulses_book.pdf` | 43.72 | 32 | `0 / 32 / 0` | 70 | **scanned/empty** (CorelDRAW 9.337 curved outlines) | Only garbled P1 `"K ahy wb hker n P uta hk"` & page numbers; `pdfplumber` raises `IndexError` | PDF meta `/Title: Pulses Book`, `/CreationDate: 2023-09-11` | All body text requires OCR; institutional authority, URL/ref, `language`; **Pulses not in `CanonicalCrop` enum** |
| 6 | `kp_rice_book_2025.pdf` | 11.69 | 24 | `0 / 24 / 0` | 92 | **scanned/empty** (CorelDRAW 9.337 + iLovePDF) | Only header email/URL + page numbers; `pdfplumber` raises `IndexError` after P1 | Cover text `Website: www.zarat.kp.gov.pk`; `/Title: Ricr Book Updated 2025`, `2025-10-22` | All body text requires OCR; exact authoring wing URL/ref; **Rice is currently blocked in `NON_DOMAIN_CROPS`** |
| 7 | `kp_wheat_production_technology.pdf` | 0.24 | 11 | `11 / 0 / 0` | 9,578 | **born-digital** | Clean English (`0` bad glyphs) | Mentions Tarnab, Pirsabak, Swabi, Bannu, D.I. Khan, KP varieties (`Tanda-2023`); Word `/Author: Sara Khan`, `2025-03-11`; `Wheat` | **No institutional publisher printed in text**, missing `source_url_or_ref`, exact herbicide/fungicide/storage dosage review (`2-3 tablets phosphine/ton`, `Tilth`/`Nativo`) |
| 8 | `mnfsr_agri_stats_pakistan_2024_25.pdf` | 25.09 | 289 | `285 / 3 / 1` (`E`: 1; `S`: 11, 14, 15) | 359,161 | **mixed** (cover P1 image-only; tabular English) | Clean ASCII/Latin tables (`0` `\ufffd` / `cid`); Foxit PDF `2026-07-16` | *Agricultural Statistics of Pakistan 2024-25*, MNFSR Economic Wing (`www.mnfsr.gov.pk`) | `MNFSR` not in `SourceAuthority`; exact document URL; `General` / multi-crop statistical tables (not disease advisory) |
| 9 | `mnfsr_district_crops_2024_25.pdf` | 3.91 | 161 | `155 / 6 / 0` (`S`: 1, 15–19) | 148,849 | **born-digital** (tabular English) | Clean English tables (`0` bad glyphs); iLovePDF `2026-04-06` | *Crops Area & Production (District Wise) 2024-25*, MNFSR Economic Wing; includes Charsadda, Nowshera, Bannu, D.I. Khan, etc. | `MNFSR` not in `SourceAuthority`; `source_url_or_ref` missing inside text; multi-crop tabular statistics |
| 10 | `mnfsr_fruit_veg_condiments_2023_24.pdf` | 2.27 | 106 | `106 / 0 / 0` | 119,998 | **born-digital** (tabular English) | Clean English tables (`0` bad glyphs); March 2025 (`www.mnfsr.gov.pk`) | *Fruit, Vegetables and Condiments Statistics of Pakistan 2023-24*, MNFSR Economic Wing | `MNFSR` not in `SourceAuthority`; exact report URL; market prices & national/provincial statistical tables |
| 11 | `parc_aez_pakistan_kp_2024.pdf` | 6.53 | 82 | `82 / 0 / 0` | 86,105 | **born-digital** (P1 letter + 81p report) | Clean English text + AEZ zone tables (`0` bad glyphs; P1 scanned/OCR'd cover letter has minor OCR typos) | PARC / MNFSR, *Agro-Ecological Zonation of Pakistan - 2024* (`2024` / Jan 2025 PARC cover memo), partial DOI string `https://doi.org/10.4060/` | Full resolved DOI/publication URL; `General` multi-commodity AEZ taxonomy (`agro_ecology` topic not in enum) |
| 12 | `parc_annual_report_2023_24.pdf` | 17.21 | 154 | `0 / 0 / 154` | 0 | **scanned/empty** | Image-only (`Adobe Illustrator 28.0` -> `iLovePDF`); `pdfplumber` P1–P3 = `0` chars | None extractable from pages (`Author: faisal`, `2025-03-21`) | All text (`0` chars), exact report title confirmation, `crop`, `topic`, `source_url_or_ref`, requires external OCR |
| 13 | `parc_kp_sugarcane_soil_trials.pdf` | 11.00 | 38 | `36 / 0 / 2` (`E`: 1, 38) | 73,917 | **mixed** (blank image covers P1, P38) | Clean English (`0` bad glyphs); Acrobat Pro DC `2022-07-19` | LRRI / NARC / PARC *PESC* 2nd season nutrient indexing & soil trials (`Sugarcane`); includes **Toru Mardan (KP)** + Sindh/Punjab/Balochistan | Official `source_url_or_ref`, publication year, multi-province scope filtering (non-KP districts mixed in same PDF) |
| 14 | `parc_potato_diseases_pakistan.pdf` | 19.15 | 183 | `0 / 0 / 183` | 0 | **scanned/empty** | Image-only scanned book (`CreationDate: 2014`, `iLovePDF 2023`); `pdfplumber` P1–P3 = `0` chars | None extractable from pages | All text (`0` chars), exact publication title/authors/year/URL/ref; requires external OCR |
| 15 | `pbs_7th_agri_census_2024_kp.pdf` | 7.01 | 2 | `2 / 0 / 0` | 454 | **glyph-corrupted** (Canva flashcard, bilingual) | English stats readable; Urdu labels corrupted with **`\u0000` NUL bytes + 32 reversed Presentation Forms** (`"ریﺎﻤﮬ\u0000ﺖﻤﺴﻗ..."`) | 7th Agricultural Census 2024 (KP flashcard, cultivated area 7.24M acre / livestock) | `PBS` not in `SourceAuthority`, official PBS URL/ref missing, Urdu NUL/reversal cleanup; infographic card vs. agronomic utility |
| 16 | `scri_mardan_2005_sugarcane.pdf` | 0.83 | 1 | `1 / 0 / 0` | 1,657 | **born-digital** | Clean English (`0` bad glyphs); title `SCRI Varieties.CDR` | Sugarcane variety `Mardan 2005 (CP 72/2086)`, released `2005`, NARC source material (`Sugarcane`) | Official institutional attribution inside body prose (`SCRI Mardan` inferred from filename/title), `source_url_or_ref` missing |
| 17 | `worldveg_safer_tomato_production.pdf` | 1.94 | 109 | `106 / 0 / 3` (`E`: 2, 12, 72) | 438,255 | **glyph-corrupted** (InDesign CS4 broken ToUnicode CMap) | **`113,693` `/gNN` glyph tokens** under `pypdf`; **`(cid:...)` tokens** under `pdfplumber` — body prose unreadable without re-encoding or OCR | Fragment P1/P3: `AVRDC – The World Vegetable Center`, PDF `2010-10-25` (`Tomato`) | Usable text layer extraction, official WorldVeg publication URL/ref, `WORLDVEG` not in `SourceAuthority`, `agro_zone` (likely `all_kp` / `General` adapted guide) |

### 1.2 Non-PDF Files in `kp_real_data/`
- **Count:** **0 non-PDF files** (no CSV, XLSX, JSON, TXT, or Markdown files exist in `kp_real_data/`).

---

## 2. Inspection of `social_field_images/`

- **Exact Path:** `c:\Users\DELL\Downloads\kp-smart-crop-doctor\social_field_images`
- **Directory Structure:** **Flat folder** (`0` subdirectories). Contains **21 JPEG files** + **1 manifest CSV** (`social_field_manifest.csv`, 3,420 bytes, **16 image rows**).
- **Manifest Coverage Gap:** `16` images are listed in `social_field_manifest.csv`; **`5` images are NOT listed** (`6twsf3nbay8f1.jpg`, `cuz453nbay8f1.jpg`, `rttb73nbay8f1.jpg`, `Stripe_rust_on_wheat.jpg`, `Unidentified_disease_on_potato_leaf.jpg`).
- **Geographic Distribution of Manifested Images:** Germany (`4`), UK / Northern Ireland (`5`), USA (`2`), Brazil (`2`), Spain (`1`), Czechia (`1`), Russia (`1`), Taiwan (`1`) — **0 images from Pakistan / Khyber Pakhtunkhwa**.

### 2.1 Security (`upload_guard`) & Quality (`quality_gate`) Summary
- **Upload Security Pass Rate (`validate_and_sanitize_upload`):** **21/21 (100%)** — all genuine JPEG binaries (`88.05 KB` to `1.36 MB`), no decompression bombs or disguised formats. One image (`Stripe_rust_on_wheat.jpg`) carries `Software: Adobe Photoshop CS Windows` (`2006:05:22`) EXIF metadata (stripped cleanly in memory).
- **Quality Gate Pass Rate (`assess_image_quality`):** **21/21 (100%)**:
  - Dimensions range from `640x480` (`Stripe_rust_on_wheat.jpg`) to `3024x4032` (`6twsf3nbay8f1.jpg`, `cuz453nbay8f1.jpg`, `rttb73nbay8f1.jpg`), including portrait `576x1024` (`potato_tomato_late_blight_63470109.jpg`).
  - Laplacian blur variance: `126.90` to `4,113.11` (all above `MIN_LAPLACIAN_VAR = 25.0`).
  - Mean brightness: `77.90` to `139.57` (all within `[38.0, 225.0]`).
  - **Key Finding:** `quality_gate` passes non-leaf photos (tomato fruits on a plate, microscope slide, tomato + ruler, whole field grass clump) because it checks pixel sharpness/exposure only; filtering those depends entirely on `ood_detector`.

### 2.2 Complete Image Inventory, Visual Verification & 11-Class Compatibility Table

Current trained vision model supports **11 leaf classes across 3 crops ONLY**: `Apple` (`Apple_scab`, `Black_rot`, `Cedar_apple_rust`, `healthy`), `Corn_(maize)` (`Gray_leaf_spot`, `Common_rust_`, `Northern_Leaf_Blight`, `healthy`), `Potato` (`Early_blight`, `Late_blight`, `healthy`).

| # | Filename | Size (KB) | Dimensions (Aspect) | In Manifest? | Visual Subject & Organ Observed | Guard / Quality (`blur` / `bright`) | Compatibility & Cohort Classification |
| :---: | :--- | ---: | :---: | :---: | :--- | :---: | :--- |
| 1 | `citrus_leafminer_399303780.jpg` | 402.2 | `1024x748` (`1.37`) | Yes (`citrus_leafminer`) | Outdoor citrus leaf w/ leafminer trails + finger | Pass (`620.6` / `99.9`) | `unsupported_crop` (Citrus = Knowledge-Only KP crop; **expected OOD reject**) |
| 2 | `citrus_leafminer_399303793.jpg` | 345.9 | `716x1024` (`0.70`) | Yes (`citrus_leafminer`) | Outdoor citrus leaf w/ leafminer trails + hand | Pass (`600.3` / `90.2`) | `unsupported_crop` (**expected OOD reject**) |
| 3 | `citrus_leafminer_401471801.jpg` | 546.3 | `1024x771` (`1.33`) | Yes (`citrus_leafminer`) | Dark citrus leaf w/ leafminer trails + thumb | Pass (`389.1` / `92.2`) | `unsupported_crop` (**expected OOD reject**) |
| 4 | `citrus_leafminer_403708148.jpg` | 285.2 | `768x1024` (`0.75`) | Yes (`citrus_leafminer`) | Sunlit citrus leaf held by hand | Pass (`521.2` / `113.3`) | `unsupported_crop` (**expected OOD reject**) |
| 5 | `citrus_leafminer_409626240.jpg` | 480.3 | `1024x769` (`1.33`) | Yes (`citrus_leafminer`) | Citrus leaf w/ leafminer trails held by fingers | Pass (`407.0` / `111.9`) | `unsupported_crop` (**expected OOD reject**) |
| 6 | `wheat_stripe_rust_392061244.jpg` | 319.5 | `1024x683` (`1.50`) | Yes (`wheat_stripe_rust`) | Close-up wheat leaf blade w/ yellow stripe rust | Pass (`134.5` / `118.1`) | `unsupported_crop` (Wheat = Knowledge-Only KP crop; **expected OOD reject**) |
| 7 | `wheat_stripe_rust_398067481.jpg` | 887.2 | `768x1024` (`0.75`) | Yes (`wheat_stripe_rust`) | Wide outdoor tuft/canopy of yellowing wheat grass | Pass (`4113.1` / `122.5`) | `unsupported_crop` (**expected OOD reject**) |
| 8 | `wheat_stripe_rust_403054012.jpg` | 471.2 | `768x1024` (`0.75`) | Yes (`wheat_stripe_rust`) | Close-up wheat leaf held vertically by fingers | Pass (`126.9` / `86.5`) | `unsupported_crop` (**expected OOD reject**) |
| 9 | `wheat_stripe_rust_403253384.jpg` | 573.3 | `768x1024` (`0.75`) | Yes (`wheat_stripe_rust`) | Wheat blade held by fingers (small slug on blade) | Pass (`457.3` / `118.6`) | `unsupported_crop` (**expected OOD reject**) |
| 10 | `wheat_stripe_rust_404156191.jpg` | 303.5 | `1024x683` (`1.50`) | Yes (`wheat_stripe_rust`) | Horizontal wheat blade w/ stripe rust pustules | Pass (`183.2` / `95.3`) | `unsupported_crop` (**expected OOD reject**) |
| 11 | `Stripe_rust_on_wheat.jpg` | 137.2 | `640x480` (`1.33`) | **No** (Photoshop EXIF 2006) | Outdoor wheat flag leaves w/ stripe rust pustules | Pass (`376.8` / `77.9`) | `NEEDS_USER_CLARIFICATION` (unmanifested; visually matches `unsupported_crop` Wheat) |
| 12 | `potato_tomato_early_blight_242373357.jpg` | 243.7 | `1024x768` (`1.33`) | Yes (`Alternaria solani`) | **8 Tomato fruits on floral plate** (not leaf) | Pass (`438.6` / `139.6`) | `NEEDS_USER_CLARIFICATION` — Visually **Tomato fruit** (`unsupported_crop` / `non_leaf_negative`), NOT Potato leaf |
| 13 | `potato_tomato_late_blight_59113893.jpg` | 479.0 | `1024x768` (`1.33`) | Yes (`Phytophthora infestans`) | **Tomato fruits + hairy tomato stems** on brick backdrop | Pass (`900.7` / `108.8`) | `NEEDS_USER_CLARIFICATION` — Visually **Tomato fruits/stem** (`unsupported_crop`), NOT Potato leaf |
| 14 | `potato_tomato_late_blight_63470109.jpg` | 356.9 | `576x1024` (`0.56`) | Yes (`Phytophthora infestans`) | **Tomato vine w/ green & orange fruits** | Pass (`1634.8` / `115.4`) | `NEEDS_USER_CLARIFICATION` — Visually **Tomato vine/fruit** (`unsupported_crop`), NOT Potato leaf |
| 15 | `potato_tomato_late_blight_185255576.jpg` | 414.6 | `1024x971` (`1.05`) | Yes (`Phytophthora infestans`) | **Single Tomato fruit beside plastic ruler** | Pass (`459.8` / `139.0`) | `NEEDS_USER_CLARIFICATION` — Visually **Tomato fruit + ruler** (`unsupported_crop` / `non_leaf_negative`) |
| 16 | `potato_tomato_late_blight_103354440.jpg` | 222.8 | `1024x683` (`1.50`) | Yes (`Phytophthora infestans`) | **Brightfield microscopy image** (sporangiophore) | Pass (`165.5` / `135.1`) | `NEEDS_USER_CLARIFICATION` — Visually **microscopy negative** (`non_leaf_negative`), NOT leaf |
| 17 | `potato_tomato_late_blight_51561521.jpg` | 187.2 | `1024x768` (`1.33`) | Yes (`Phytophthora infestans`) | **Potato foliage** over soil w/ small dark leaf spots | Pass (`703.6` / `112.6`) | `NEEDS_USER_CLARIFICATION` — Host looks Potato foliage, confirm if ground-truth `Potato___Late_blight` vs other spot |
| 18 | `6twsf3nbay8f1.jpg` | 1055.4 | `3024x4032` (`0.75`) | **No** | Close-up outdoor **potted potato foliage** w/ necrotic blotches & yellowing | Pass (`936.8` / `135.7`) | `NEEDS_USER_CLARIFICATION` — Unverified Potato condition (`in_domain_field` candidate only if labeled) |
| 19 | `cuz453nbay8f1.jpg` | 1391.2 | `3024x4032` (`0.75`) | **No** | Wider outdoor **potted potato plant canopy** in mulch tub | Pass (`2077.9` / `126.7`) | `NEEDS_USER_CLARIFICATION` — Same plant canopy, no confirmed label |
| 20 | `rttb73nbay8f1.jpg` | 1022.9 | `3024x4032` (`0.75`) | **No** | Macro outdoor **potato leaflet** w/ purple margin & target-like brown lesion | Pass (`549.4` / `125.1`) | `NEEDS_USER_CLARIFICATION` — Unverified Potato lesion (purple edges/target rings) |
| 21 | `Unidentified_disease_on_potato_leaf.jpg` | 88.1 | `800x559` (`1.43`) | **No** | Single outdoor **potato leaf** w/ dark/reddish necrotic spots | Pass (`351.2` / `119.6`) | `NEEDS_USER_CLARIFICATION` — Explicitly unlabeled (`Unidentified`) |

---

## 3. Repository & Pipeline Readiness Audit

### 3.1 Git Tracking & `.gitignore`
- `git check-ignore` returned exit code `1` for both `kp_real_data/` and `social_field_images/`, and `git status --short` lists both as untracked (`??`, totaling **201.25 MB**). Neither directory should be tracked in Git.

### 3.2 RAG Schema (`src/rag/schema.py`) & Ingestion (`src/rag/ingest.py`)
1. **Silent Corrupt-Text Ingestion Risk in `ingest.py` (`extract_pdf_text`, lines 94–122):**
   - `pdfplumber` fallback only runs `if not extracted_pages:`. Because `pypdf` extracts non-empty `/gNN` strings on `worldveg_safer_tomato_production.pdf` (438,255 chars), NUL-corrupted Urdu on `pbs_7th_agri_census_2024_kp.pdf` (454 chars), and lone page numbers/cover fragments on CorelDRAW PDFs (`kp_pulses_book.pdf` 70 chars > the 50-char guard), **un-patched `ingest.py` would silently index gibberish or page-number stubs into FAISS/BM25**.
2. **Enum Gaps in `src/rag/schema.py`:**
   - `SourceAuthority` lacks **`MNFSR`**, **`PBS`**, **`ACIAR`**, and **`WORLDVEG`** (present in `kp_real_data/`).
   - `CanonicalCrop` omits **Pulses** and **Rice** (note `Rice` is actively blocked in `src/rag/retriever.py` `NON_DOMAIN_CROPS`).
   - `KnowledgeTopic` lacks `variety_trial` / `agro_ecology` / `statistics` (present in `scri_mardan_2005_sugarcane.pdf`, `parc_aez_pakistan_kp_2024.pdf`, `mnfsr_*.pdf`).
3. **Missing `.meta.yaml` Provenance Sidecars & Statistical Table Dilution:**
   - All 17 PDFs reside in `kp_real_data/`, not `knowledge_base/raw_sources/`, with zero `.meta.yaml` sidecars.
   - `mnfsr_*` (556 combined pages) and multi-province tables in `parc_kp_sugarcane_soil_trials.pdf` could flood BM25 and vector space with provincial acreage tables if indexed alongside disease advisories without separation/filtering.
4. **Plain-Text PDF Splitting (`ingest.py:260`):**
   - `chunk_validated_document()` only detects Markdown headings (`^#{1,2}\s+`). Plain-text extracted PDFs fall back to `"General Overview"` unless structured section rules or Markdown conversions are used.

### 3.3 Retrieval Guardrails & Chemical Dosage Safety (`src/rag/retriever.py`, `src/config.py`)
1. **`E5_MIN_SIMILARITY_THRESHOLD = 0.83` (`src/config.py:66`):** Calibrated exclusively on concise curated Markdown chunks (`[Crop | Disease | Authority | Section]`). Raw multi-topic PDF chunks (longer nutrition/trial tables, `General` AEZ chunks) must be benchmarked against `evaluation/rag_benchmark_phase2.json` after Stage 2 indexing to confirm no P@1 regression or over-rejection.
2. **Explicit Pesticide/Herbicide Rates Inside Raw PDFs:** `kp_maize_production_technology.pdf` includes `"mesotrione + atrazine ... 200-300 ml per acre"` and `Furadan` timing; `kp_wheat_production_technology.pdf` includes `"2-3 tablets of phosphine per ton"` and `Tilth`/`Nativo`. Because Phase 0–3 mandates **not surfacing unverified/unchecked dosage rates verbatim** and isolating chemical data inside structured `safety_table` blocks with Extension verification notices, raw text ingestion requires explicit dosage/safety policy handling.

### 3.4 Vision Probe (`evaluation/field_probe.py`, `evaluation/analyze_field_probe.py`)
1. **Flat Directory Labeling Bug for `social_field_images/`:** `field_probe.py:82` sets `folder_label = image_path.parent.name if image_path.parent.resolve() != input_root.resolve() else "unlabeled"`. Since `social_field_images/` has **zero subfolders**, running `field_probe.py` today marks all 21 images `"unlabeled"`, causing `analyze_field_probe.py` to collapse every image into `"unlabeled"` instead of separating `in_domain_field`, `unsupported_crop`, and `non_leaf_negative`.
2. **Per-File Manifest Support Needed:** Adding a `--manifest` / per-filename `--label_map` override in `field_probe.py` / `analyze_field_probe.py` keeps `social_field_images/` completely intact on disk (`eval-only`) without reorganizing or moving raw image files.

---

## 4. Recommended Single Stage 2 Action Plan

Pending your answers below, execute one unified Stage 2 workflow:
1. **Git Hygiene & Read-Only Eval Protection:** Add `kp_real_data/` and `social_field_images/` to `.gitignore`; keep `social_field_images/` strictly **evaluation-only** (never copied into `data/` training or threshold fitting).
2. **Hardened PDF Ingestion Gate (`schema.py` + `ingest.py`):**
   - Extend `SourceAuthority` (`MNFSR`, `PBS`, `ACIAR`, `WORLDVEG`) and `KnowledgeTopic` (per confirmed scope) cleanly while keeping `CanonicalCrop` / `VISION_SUPPORTED_CROPS` restricted to `Apple`, `Maize`, `Potato` for Vision.
   - Add automated text-quality validation in `extract_pdf_text()` rejecting `/gNN` glyphs, `(cid:...)` floods, `\u0000` NUL streams, and `< 250`-char CorelDRAW stub extractions before indexing.
   - Curate only verified, text-clean KP agronomic PDFs approved below into structured `knowledge_base/raw_sources/` Markdown/PDF entries paired with strict `.meta.yaml` sidecars (filtering KP-relevant chapters/zones, moving chemical ingredients into `safety_table`, and avoiding noisy statistical yearbook pollution unless explicitly requested), then rebuild FAISS+BM25 and re-verify `evaluation/run_rag_benchmark.py`.
3. **Manifest-Driven External Field Probe (`field_probe.py` + `analyze_field_probe.py`):**
   - Support an external read-only evaluation manifest JSON/CSV keyed by `relative_path`/`filename` mapping each verified image in `social_field_images/` cleanly to `in_domain_field`, `unsupported_crop`, or `non_leaf_negative` (excluding or separating `ambiguous/unlabeled` images honestly), run the empirical field probe without altering `ood_detector.py` defaults or `models/best_crop_model.pt`, and report real external OOD rejection + in-domain accuracy.

---

## 5. Clarifying Questions Requiring Your Confirmation Before Stage 2 (STOP GATE)

Please confirm each item below before I write code, create sidecars, rebuild FAISS/BM25, or run field probing:

1. **Missing Institutional Provenance & URLs (`kp_real_data/`):**
   - Multiple clean digital guides (`kp_maize_production_technology.pdf`, `kp_wheat_production_technology.pdf`, `aciar_pakistan_citrus_handbook_v2.pdf`, `scri_mardan_2005_sugarcane.pdf`, `parc_kp_sugarcane_soil_trials.pdf`) lack official per-document publication URLs inside the files, and `kp_wheat_production_technology.pdf` lists only Word metadata (`Author: Sara Khan`) with no printed organization.
   - **Question:** For PDFs lacking an explicit printed institutional URL/DOI, should Stage 2 mark `verification_status: "needs_official_source_verification"` with `source_url_or_ref: "LOCAL_KP_ARCHIVE_NO_URL"` (preserving provenance honesty without fabricating URLs), OR will you supply official URLs/publishers (and confirm which institute authored `kp_wheat_production_technology.pdf`)?
2. **Scanned & Glyph-Corrupted PDFs (8 PDFs):**
   - `parc_potato_diseases_pakistan.pdf` (183p, 0 chars), `parc_annual_report_2023_24.pdf` (154p, 0 chars), and 4 CorelDRAW brochures (`kp_fall_armyworm_guide.pdf`, `kp_fruit_production_booklet.pdf`, `kp_pulses_book.pdf`, `kp_rice_book_2025.pdf`) have no readable body text layer, and no OCR engine (`pytesseract`/Tesseract) is installed. Additionally, `worldveg_safer_tomato_production.pdf` extracts only `/gNN` / `(cid:...)` glyph codes, and `pbs_7th_agri_census_2024_kp.pdf` has broken Urdu NUL bytes.
   - **Question:** Should Stage 2 **skip/defer all 8 unreadable/corrupted PDFs** cleanly in a quarantine manifest for now and ingest only the verified born-digital PDFs?
3. **Scope Filtering — Statistical Yearbooks, Non-KP Soil Trials & Out-of-Scope Crops:**
   - (a) Should the 3 national/district **MNFSR statistical books** (`mnfsr_*`, 556 pages of acreage/tonnage/price tables) be **excluded from the disease-advisory RAG index** (or stored as separate metadata) so numeric tables do not pollute farmer symptom/management retrieval?
   - (b) For `parc_kp_sugarcane_soil_trials.pdf`, should we extract/index **only the KP (Toru Mardan) and general agronomic methodology sections**, excluding Sindh/Punjab/Balochistan farm trial tables?
   - (c) If any `Pulses` or `Rice` content were later OCR'd, should `Pulses` and `Rice` remain out-of-scope (`NON_DOMAIN_CROPS`) for now while focusing Stage 2 cleanly on our 10 canonical KP crops?
4. **Raw Pesticide & Fumigant Dosages in Born-Digital Maize/Wheat PDFs:**
   - `kp_maize_production_technology.pdf` (`mesotrione + atrazine 200-300 ml/acre`, `Furadan`) and `kp_wheat_production_technology.pdf` (`2-3 tablets of phosphine/ton`, `Tilth`/`Nativo`) list specific chemical rates/brands inside raw prose.
   - **Question:** Should Stage 2 strip/redact raw dosage quantities when building RAG chunks (moving only active ingredients / IPM steps into structured `safety_table` metadata while directing farmers to KP Extension Officers), OR retain verbatim rates strictly with `Extension Verification Required` warnings?
5. **`social_field_images/` Ambiguous Ground-Truth Labels & Evaluation-Only Confirmation:**
   - (a) Please confirm `social_field_images/` is **strictly evaluation-only** (never used for training or threshold tuning).
   - (b) In `potato_tomato_*`: visual inspection confirmed `242373357.jpg`, `59113893.jpg`, `63470109.jpg`, and `185255576.jpg` depict **Tomato fruits/stems** (`Tomato` = unsupported crop/organ), `103354440.jpg` is a **microscope sporangiophore slide** (`non_leaf_negative`), and only `51561521.jpg` is Potato foliage. Should `242373357`, `59113893`, `63470109`, `185255576` be evaluated as `unsupported_crop` (expected OOD reject) and `103354440` as `non_leaf_negative` (expected OOD reject), and do you confirm `51561521.jpg` as `Potato___Late_blight`?
   - (c) How should the **5 unmanifested images** be treated in `field_probe` evaluation:
     - `6twsf3nbay8f1.jpg`, `cuz453nbay8f1.jpg`, `rttb73nbay8f1.jpg` (same potted potato plant — what ground-truth label or `unlabeled_potato`?)
     - `Unidentified_disease_on_potato_leaf.jpg` (keep in a separate `unlabeled_potato` bucket rather than scoring disease accuracy?)
     - `Stripe_rust_on_wheat.jpg` (include in `unsupported_crop` alongside the 5 manifested `wheat_stripe_rust_*` images, or exclude due to Photoshop 2006 EXIF?)
6. **Repository Hygiene:** May I add `kp_real_data/` and `social_field_images/` to `.gitignore` at the start of Stage 2?
