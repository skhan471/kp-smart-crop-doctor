# Raw Source Quarantine Log (`knowledge_base/raw_sources/`)

This ledger records all files in `kp_real_data/` that were intentionally **quarantined (excluded from FAISS + BM25 ingestion)** during Stage 2 after page-by-page extraction and encoding verification ([REAL_DATA_INTAKE_AUDIT.md](../../docs/REAL_DATA_INTAKE_AUDIT.md)).

## 1. Unreadable Scanned, Curved-Vector & Glyph-Corrupted PDFs (8 Excluded)

No OCR engine (`pytesseract` / Tesseract) is installed in the workspace environment, and the hardened ingestion gate (`src/rag/ingest.py`) automatically rejects stubbed, NUL-byte, `/gNN`, and `(cid:...)` streams.

| Filename | Pages | Size (MB) | Quarantine Reason |
| :--- | ---: | ---: | :--- |
| `parc_potato_diseases_pakistan.pdf` | 183 | 19.15 | Pure image scan (`0` extractable chars in both `pypdf` and `pdfplumber`). |
| `parc_annual_report_2023_24.pdf` | 154 | 17.21 | Outlined Illustrator / image PDF (`0` extractable chars in both `pypdf` and `pdfplumber`). |
| `kp_fall_armyworm_guide.pdf` | 5 | 4.16 | CorelDRAW curved outlines (`29` total chars across 5 pages: header + page numbers only). |
| `kp_fruit_production_booklet.pdf` | 20 | 35.91 | CorelDRAW X7 curved outlines (`85` chars across 20 pages: phone + page numbers only). |
| `kp_pulses_book.pdf` | 32 | 43.72 | CorelDRAW curved outlines (`70` garbled chars; `pdfplumber IndexError`); Pulses out of scope (`NON_DOMAIN_CROPS`). |
| `kp_rice_book_2025.pdf` | 24 | 11.69 | CorelDRAW curved outlines (`92` header/page-number chars; `pdfplumber IndexError`); Rice out of scope (`NON_DOMAIN_CROPS`). |
| `worldveg_safer_tomato_production.pdf` | 109 | 1.94 | Broken ToUnicode font CMap (`113,693` `/gNN` tokens in `pypdf`; `99,801` `(cid:...)` tokens in `pdfplumber`). |
| `pbs_7th_agri_census_2024_kp.pdf` | 2 | 7.01 | Canva infographic poster with `\u0000` NUL bytes (`12`) and reversed Urdu presentation forms. |

## 2. National / District Statistical Compendiums (3 Excluded From Advisory Retrieval)

Although cleanly extractable in English, these three compendiums consist primarily of provincial/district acreage, tonnage, and wholesale price tables across dozens of crops and would inject heavy numerical table noise into clinical/agronomic extension retrieval.

| Filename | Pages | Size (MB) | Quarantine Reason |
| :--- | ---: | ---: | :--- |
| `mnfsr_agri_stats_pakistan_2024_25.pdf` | 289 | 25.09 | National crop/livestock statistical yearbook tables (no disease/agronomic advisory guidance). |
| `mnfsr_district_crops_2024_25.pdf` | 161 | 3.91 | District-wise statistical acreage & production tables across all Pakistan districts. |
| `mnfsr_fruit_veg_condiments_2023_24.pdf` | 106 | 2.27 | National horticulture acreage, export, and monthly wholesale market price tables. |
