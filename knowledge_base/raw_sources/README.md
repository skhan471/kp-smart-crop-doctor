# Official Agricultural Raw Sources (`knowledge_base/raw_sources/`)

Drop authentic, primary-source agricultural extension bulletins (`.pdf` or `.md`) here to expand or verify the KP Smart Crop Doctor knowledge base.

## Required Metadata Sidecar

For each `<filename>.pdf` (or `.md` without YAML frontmatter), provide `<filename>.meta.yaml` (or `<filename>.meta.json`) conforming strictly to `src/rag/schema.py` (`KPDocumentMetadata`):

```yaml
doc_id: "KP-ARI-WHEAT-001"
title: "Wheat Yellow Rust (Puccinia striiformis) Management Advisory for KP"
crop: "Wheat" # Apple | Maize | Potato | Wheat | Sugarcane | Tobacco | Tomato | Onion | Peach_Plum | Citrus | General
capability_tier: "knowledge_only" # 'vision_and_knowledge' ONLY for Apple, Maize, Potato
topic: "disease" # disease | pest | nutrient_deficiency | irrigation | fertilizer | sowing_calendar | soil_prep | ipm_safety | harvest_storage | general_management
agro_zone:
  - "peshawar_valley"
  - "mardan_swabi"
season: "rabi" # rabi | kharif | perennial | all
source_authority: "CCRI_PIRSABAK" # PARC_NARC | KP_AGRI_DEPT | ARI_TARNAB | ARI_MINGORA | CCRI_PIRSABAK | SCRI_MARDAN | PTB | FAO | CIMMYT | ICARDA | PEER_REVIEWED
source_url_or_ref: "https://..." # Verified URL, DOI, or official institutional bulletin serial number
verification_status: "verified_official" # verified_official | agronomist_reviewed | needs_official_source_verification
language: "en" # en | ur | ps
```

Then run:

```bash
python -m src.rag.ingest --rebuild
```
