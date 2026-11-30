# Knowledge Base Source Provenance Audit (`docs/KB_SOURCE_AUDIT.md`)

**Audit Date:** 2026-11-30  
**Branch:** `feat/phase2-kp-hybrid-rag`  
**Scope:** All 11 curated Markdown bulletins under `knowledge_base/documents/` and `knowledge_base/metadata/provenance_catalog.json`.

---

## 1. Executive Summary

- **Total Audited Documents:** 11 (Apple: 4, Maize: 4, Potato: 3)
- **Official Source Verification Result:** **0 of 11 (`0%`) verified against live primary documents or DOIs** at this stage.
- **Flagged Findings:**
  1. **Stylized / Unverified URLs (`11 / 11`):** Every bulletin carries a stylized domain identifier (`agrikp.gov.pk/...`, `ccri.gov.pk/...`, `prc.gov.pk/...`) rather than an independently verified downloadable government PDF, institutional bulletin serial number, or DOI. All 11 files are explicitly re-tagged with `source_url_or_ref: "UNVERIFIED_LEGACY"`, `source_authority: "LEGACY_CURATED"`, and `verification_status: "needs_official_source_verification"`.
  2. **Missing Phase 2 Taxonomy Fields (`11 / 11`):** Legacy YAML frontmatter and `provenance_catalog.json` lacked `capability_tier`, `topic`, structured `agro_zone` enum tags (using only prose `region`), `season`, `source_authority`, `source_url_or_ref`, `verification_status`, and structured `safety_table`.
  3. **Chemical / Active Ingredient Audit:** None of the 11 documents prescribe commercial tank-mix dosage rates in `mL/L` or `g/acre`, and all instruct growers to consult local KP Agriculture Extension officers for registered brands and approved dilutions. However, Section 6 & 8 cite active ingredients (e.g., Mancozeb, Captan, Copper Hydroxide, Azoxystrobin, Metalaxyl, Cymoxanil) and illustrative PHI ranges (`7–14` or `14–30` days), as well as sanitary washes (`5%` urea leaf drop wash and `1%` Bordeaux in `KP-AGRI-APP-001`; `10%` bleach tool disinfection in `KP-AGRI-APP-004` / `KP-AGRI-POT-003`), in free-text form without structured `safety_table` sign-off from a KP extension officer.
  4. **Category 3 Knowledge-Only Crop Coverage (`7` KP Crops):** `Wheat`, `Sugarcane`, `Tobacco`, `Tomato`, `Onion`, `Peach_Plum`, and `Citrus` currently have **0 verified ingested documents** in `knowledge_base/`. Queries targeting those crops MUST abstain with `information_unavailable` until authentic bulletins are placed in `knowledge_base/raw_sources/` and indexed via `python -m src.rag.ingest --rebuild`.

---

## 2. Per-Document Audit Register

| `doc_id` | File | Crop | Stylized Legacy URL Flagged | Assigned Audit Tags |
| :--- | :--- | :--- | :--- | :--- |
| `KP-AGRI-APP-001` | `apple_apple_scab.md` | `Apple` | `https://agrikp.gov.pk/crop-protection/apple-scab-advisory` | `verification_status: needs_official_source_verification`, `source_url_or_ref: UNVERIFIED_LEGACY`, `capability_tier: vision_and_knowledge`, `topic: disease`, `season: perennial`, `agro_zone: [swat_malakand]` |
| `KP-AGRI-APP-002` | `apple_black_rot.md` | `Apple` | `https://agrikp.gov.pk/crop-protection/apple-black-rot-guide` | `verification_status: needs_official_source_verification`, `source_url_or_ref: UNVERIFIED_LEGACY`, `capability_tier: vision_and_knowledge`, `topic: disease`, `season: perennial`, `agro_zone: [swat_malakand]` |
| `KP-AGRI-APP-003` | `apple_cedar_apple_rust.md` | `Apple` | `https://agrikp.gov.pk/crop-protection/cedar-apple-rust-advisory` | `verification_status: needs_official_source_verification`, `source_url_or_ref: UNVERIFIED_LEGACY`, `capability_tier: vision_and_knowledge`, `topic: disease`, `season: perennial`, `agro_zone: [swat_malakand]` |
| `KP-AGRI-APP-004` | `apple_healthy_orchard_management.md` | `Apple` | `https://agrikp.gov.pk/horticulture/healthy-apple-management-kp` | `verification_status: needs_official_source_verification`, `source_url_or_ref: UNVERIFIED_LEGACY`, `capability_tier: vision_and_knowledge`, `topic: general_management`, `season: perennial`, `agro_zone: [swat_malakand]` |
| `KP-AGRI-MAI-001` | `maize_gray_leaf_spot.md` | `Maize` | `https://ccri.gov.pk/maize-pathology/gray-leaf-spot-advisory` | `verification_status: needs_official_source_verification`, `source_url_or_ref: UNVERIFIED_LEGACY`, `capability_tier: vision_and_knowledge`, `topic: disease`, `season: kharif`, `agro_zone: [peshawar_valley, mardan_swabi, swat_malakand]` |
| `KP-AGRI-MAI-002` | `maize_common_rust.md` | `Maize` | `https://ccri.gov.pk/maize-pathology/common-rust-advisory` | `verification_status: needs_official_source_verification`, `source_url_or_ref: UNVERIFIED_LEGACY`, `capability_tier: vision_and_knowledge`, `topic: disease`, `season: kharif`, `agro_zone: [peshawar_valley, mardan_swabi, swat_malakand]` |
| `KP-AGRI-MAI-003` | `maize_northern_leaf_blight.md` | `Maize` | `https://ccri.gov.pk/maize-pathology/northern-corn-leaf-blight-advisory` | `verification_status: needs_official_source_verification`, `source_url_or_ref: UNVERIFIED_LEGACY`, `capability_tier: vision_and_knowledge`, `topic: disease`, `season: kharif`, `agro_zone: [peshawar_valley, mardan_swabi, swat_malakand]` |
| `KP-AGRI-MAI-004` | `maize_healthy_agronomy_management.md` | `Maize` | `https://ccri.gov.pk/agronomy/healthy-maize-guide-kp` | `verification_status: needs_official_source_verification`, `source_url_or_ref: UNVERIFIED_LEGACY`, `capability_tier: vision_and_knowledge`, `topic: general_management`, `season: kharif`, `agro_zone: [peshawar_valley, mardan_swabi, swat_malakand, di_khan]` |
| `KP-AGRI-POT-001` | `potato_early_blight.md` | `Potato` | `https://prc.gov.pk/potato-pathology/early-blight-advisory` | `verification_status: needs_official_source_verification`, `source_url_or_ref: UNVERIFIED_LEGACY`, `capability_tier: vision_and_knowledge`, `topic: disease`, `season: all`, `agro_zone: [peshawar_valley, mardan_swabi, swat_malakand]` |
| `KP-AGRI-POT-002` | `potato_late_blight.md` | `Potato` | `https://prc.gov.pk/potato-pathology/late-blight-emergency-advisory` | `verification_status: needs_official_source_verification`, `source_url_or_ref: UNVERIFIED_LEGACY`, `capability_tier: vision_and_knowledge`, `topic: disease`, `season: all`, `agro_zone: [peshawar_valley, mardan_swabi, swat_malakand]` |
| `KP-AGRI-POT-003` | `potato_healthy_seed_tuber_management.md` | `Potato` | `https://prc.gov.pk/agronomy/healthy-potato-management-kp` | `verification_status: needs_official_source_verification`, `source_url_or_ref: UNVERIFIED_LEGACY`, `capability_tier: vision_and_knowledge`, `topic: general_management`, `season: all`, `agro_zone: [peshawar_valley, mardan_swabi, swat_malakand]` |

---

## 3. Remediation & Official Document Replacement Workflow

To upgrade any bulletin from `needs_official_source_verification` to `verified_official` or `agronomist_reviewed`:

1. Place primary downloaded bulletins (`.pdf` or `.md` with companion `.meta.yaml` / YAML frontmatter) inside `knowledge_base/raw_sources/`.
2. Populate strict `KPDocumentMetadata` fields (`doc_id`, `title`, `crop`, `capability_tier`, `topic`, `agro_zone`, `season`, `source_authority`, exact `source_url_or_ref` DOI/URL/bulletin code, `verification_status`, `language`).
3. Run the ingestion and index rebuild command:
   ```bash
   python -m src.rag.ingest --rebuild
   ```
   This validates metadata against `src/rag/schema.py`, extracts PDF/Markdown sections into 300–450 token overlapping chunks (`overlap=50`), rebuilds `faiss_index.bin` and `bm25_index.json`, and updates provenance metadata.
