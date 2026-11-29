# KP Smart Crop Doctor 🌿🔍

> **An Explainable, Knowledge-Grounded Agricultural Decision-Support Prototype for Khyber Pakhtunkhwa (KP)**  
> *AI/ML University Capstone Project — Controlled Lab Evaluation Build (Not Validated for Autonomous Field Use)*

---

## 📌 Executive Summary

Agriculture is vital to Khyber Pakhtunkhwa (KP), supporting livelihoods across regions such as Swat, Mardan, Charsadda, Swabi, Peshawar, D.I. Khan, and Hazara. **KP Smart Crop Doctor** is an academic decision-support prototype targeting **11 curated foliar classes across 3 core crops (Apple, Maize, and Potato)** while actively intercepting out-of-scope crop queries (such as Wheat, Cotton, Sugarcane, Citrus, and Tomato) with explicit abstention guardrails.

> ⚠️ **Important Scope & Clinical Safety Note:**  
> All reported classification metrics (`97.53%` test Top-1 accuracy, `0.0140` 10-bin ECE) were measured on a leaf-group-isolated PlantVillage subset (standardized laboratory captures) and **do not establish real-world field generalization** on smartphone photos in KP. This prototype supports—and never replaces—licensed KP Agriculture Extension officers.

### Core System Pillars
1. **Transfer Learning Vision Classifier (`MobileNetV3-Large`):** Edge-sized classifier outputting Top-1 and Top-2 predictions with confidence scoring and checkpoint-validated `class_to_idx` parity.
2. **Visual Explainability via Grad-CAM:** Forward/backward PyTorch hooks on `features.16` generating spatial saliency overlays, validated via Adebayo et al. parameter-randomization sanity checks.
3. **Deterministic Extractive RAG (`LocalExtractiveSynthesizer`):** Semantic FAISS (`IndexFlatIP`) retrieval over `all-MiniLM-L6-v2` embeddings of 11 curated institutional KP extension bulletins (`164` chunks). Advisories are assembled via **deterministic local sentence extraction** (no external OpenAI/Groq/HuggingFace LLM generation APIs are invoked at runtime), preserving verbatim citations and preventing unverified pesticide dosage invention.
4. **Bilingual English & Urdu Localization:** Right-to-Left (RTL) Urdu interface backed by a 33-term domain glossary (`agricultural_glossary_ur.json`), regex entity protection for Latin binomials and citation IDs, disk caching (`translation_cache.json`), and optional `deep-translator` online translation with offline fallback.
5. **Interactive Streamlit Dashboard:** Local, offline-capable presentation UI with interactive Grad-CAM alpha blending and guardrailed Q&A.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph Input["1. Input Layer"]
        A["Leaf Image (Supported Scope: Apple, Maize, Potato — 11 Classes)"]
        Q["Farmer Follow-Up Question (Optional)"]
        L["Language Selector (English / اردو)"]
    end

    subgraph Vision["2. Explainable Vision Pipeline"]
        A --> B["Unified Preprocessing (EXIF Transpose -> Resize 256 -> CenterCrop 224 -> ImageNet Norm)"]
        B --> C["MobileNetV3-Large Backbone (Benchmark: EfficientNet-B0)"]
        C --> D["Softmax Classifier & Checkpoint-Validated Label Mapping"]
        D --> E["Top-1 & Top-2 Predictions + Confidence Estimates"]
        C --> F["Grad-CAM Hook Engine (features.16)"]
        F --> G["Visual Saliency Heatmap & Alpha-Blended Leaf Overlay"]
    end

    subgraph RAG["3. Source-Grounded Extractive RAG Pipeline"]
        KB["Curated KP Bulletins (11 Docs / 164 Chunks; ARI Tarnab, CCRI Pirsabak, PRC Abbottabad)"]
        KB --> EMB["all-MiniLM-L6-v2 Embeddings (384-d Normalized)"]
        EMBED["Local FAISS Vector Store (IndexFlatIP)"]
        EMB --> EMBED
        
        E --> RET["Crop/Disease Query Dispatcher + Unsupported-Crop Guardrail"]
        Q --> RET
        RET --> SIM["FAISS Cosine Search (Top-k Chunks)"]
        EMBED --> SIM
        SIM --> CTX["Retrieved Passages & Provenance Metadata"]
        
        CTX --> SYN["LocalExtractiveSynthesizer (Deterministic Extraction, No External LLM)"]
        SYN --> ADV["Structured Agronomic Advisory + Verbatim Citations (or Abstention)"]
    end

    subgraph Multilingual["4. Multilingual & Localization Layer"]
        L --> TRANS["AgriculturalTranslator (33-Term Glossary + Cache + Optional deep-translator)"]
        ADV --> TRANS
        TRANS --> OUT_UR["Urdu Output (RTL CSS + Nastaliq Typography + Protected Citations)"]
        ADV --> OUT_EN["English Output (LTR)"]
    end

    subgraph UI["5. Streamlit Interactive Dashboard"]
        G --> DASH["Interactive Grad-CAM Inspection & Opacity Slider"]
        E --> DASH["Top-2 Probability Bars"]
        OUT_UR --> DASH["Tabbed Bilingual Advisory & Guardrailed Q&A"]
        OUT_EN --> DASH
    end
```

---

## 📂 Repository Directory Layout

```
kp-smart-crop-doctor/
├── data/
│   ├── raw/                        # Original dataset folders (git-ignored)
│   ├── processed/                  # Staging folder (git-ignored)
│   └── splits/                     # Leak-free leaf-group manifests (train.csv, val.csv, test.csv, split_summary.json)
├── docs/
│   ├── ANTIGRAVITY_AUDIT_VERIFICATION.md  # Evidence-backed Stage 1 audit verification matrix
│   ├── DEFENSE_PACK.md             # 19-section academic capstone viva pack
│   ├── DEVELOPMENT_PLAN.md         # 8-Milestone engineering roadmap
│   └── RESULTS_SUMMARY.md          # Complete tabulated experimental metrics
├── evaluation/
│   ├── figures/                    # Confusion matrices, curves, Grad-CAM grids
│   ├── metrics.py                  # Classification metrics & 10-bin ECE
│   ├── evaluate_end_to_end.py      # 17-case end-to-end & ablation benchmark script
│   └── *_report.json               # Saved benchmark JSON reports
├── knowledge_base/
│   ├── cache/translation_cache.json       # Disk-backed deterministic translation cache
│   ├── documents/                  # 11 curated KP extension bulletins (.md with YAML metadata)
│   ├── metadata/                   # provenance_catalog.json & agricultural_glossary_ur.json
│   └── vector_store/               # FAISS binary index & chunks_metadata.json
├── models/
│   ├── best_crop_model.pt          # Trained MobileNetV3-Large checkpoint (git-ignored)
│   ├── best_crop_model_metadata.json # SHA-256 + class_to_idx + preprocessing parity metadata
│   ├── label_encoder.json          # Alphabetical 11-class index map
│   └── checkpoints/                # Training checkpoints (git-ignored)
├── src/
│   ├── config.py                   # Centralized paths, hyperparameters, seeds, thresholds
│   ├── utils.py                    # Reproducibility seed management, device selection, logging
│   ├── app/
│   │   ├── demo_samples.py         # Curated 11-class demo sample selector
│   │   └── ui_components.py        # Streamlit cards, Grad-CAM viewer, RTL styling, Q&A UI
│   ├── data/
│   │   ├── download.py             # Target class synchronization helper
│   │   ├── profiling.py            # Dataset profiling, SHA-256, dHash duplicate check
│   │   ├── split.py                # Leaf-group-isolated stratified splitter
│   │   └── run_pipeline.py         # End-to-end data profiling & split runner
│   ├── explainability/
│   │   ├── gradcam.py              # GradCAM hooks, overlay generator, predict_and_explain
│   │   └── evaluate_gradcam.py     # 11-class Grad-CAM & Adebayo sanity check suite
│   ├── rag/
│   │   ├── document_loader.py      # YAML frontmatter & markdown parser
│   │   ├── chunker.py              # Section-aware passage chunker
│   │   ├── embedder.py             # all-MiniLM-L6-v2 wrapper
│   │   ├── vector_store.py         # FAISS IndexFlatIP persistence & search
│   │   ├── build_index.py          # Knowledge base indexing CLI
│   │   ├── retriever.py            # Semantic retrieval, metadata filter & scope guardrails
│   │   ├── glossary.py             # 33-term EN/UR agronomic glossary manager
│   │   ├── translator.py           # Entity-protected translator with cache & RTL helper
│   │   ├── generator.py            # GroundedAdvisoryGenerator + LocalExtractiveSynthesizer
│   │   ├── evaluate_retrieval.py   # Retrieval benchmark (33 domain + 4 OOD queries)
│   │   └── evaluate_advisory.py    # Grounded bilingual advisory benchmark (15 cases)
│   └── vision/
│       ├── preprocessing.py        # Unified canonical preprocessing (Resize 256 -> CenterCrop 224)
│       ├── dataset.py              # CropDataset, balanced class weights & transforms
│       ├── model.py                # Backbone builders + validated checkpoint loader
│       ├── train.py                # Cached-feature classifier trainer with Val Macro-F1 selection
│       ├── train_comparison.py     # MobileNetV3-Large vs EfficientNet-B0 comparative runner
│       └── evaluate_comparison.py  # Latency benchmark & comparison plots
├── tests/                          # Pytest unit, integration & Streamlit smoke suites
├── .env.example                    # Environment configuration template
├── .gitignore                      # Ignores local secrets, raw datasets & large binaries
├── app.py                          # Streamlit web application entrypoint
├── requirements.txt                # Project dependencies
└── README.md                       # Project documentation
```

---

## 🚀 Getting Started

### 1. Prerequisites
- **Operating System:** Windows 10/11, Ubuntu 20.04+, or macOS
- **Python:** 3.10 – 3.14
- **Hardware:** Standard CPU supported (`184.22 ms` mean end-to-end workflow on CPU)

### 2. Installation
```bash
git clone https://github.com/skhan471/kp-smart-crop-doctor.git
cd kp-smart-crop-doctor

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Environment Configuration
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Key parameters:
- `DEVICE`: `auto`, `cuda`, or `cpu`
- `VISION_MODEL_BACKBONE`: `mobilenet_v3_large` (selected) or `efficientnet_b0` (baseline)
- `NUM_CLASSES`: `11`
- `CONFIDENCE_THRESHOLD`: `0.60`
- `LLM_PROVIDER`: `local_extractive` (deterministic extractive synthesis from FAISS passages; no external LLM APIs invoked)
- `OFFLINE_TRANSLATION`: Set `1` to force offline cache/glossary translation without GoogleTranslator web calls

### 4. Verification & Launching UI
Run the complete automated test suite:
```bash
pytest tests/ -v
```
Launch the local Streamlit dashboard:
```bash
streamlit run app.py
```

---

## 🎯 Capstone Development Milestones

The project spans 8 completed milestones (see [docs/DEVELOPMENT_PLAN.md](docs/DEVELOPMENT_PLAN.md)):

| Milestone | Focus | Key Deliverables | Status |
|:---:|:---|:---|:---:|
| **M1** | Scaffolding & Architecture | Directory structure, configs, seeds, tests, requirements | **Completed** |
| **M2** | Dataset Curation (KP Crops) | 11-class subset (Apple, Maize, Potato), leak-free leaf-group splits | **Completed** |
| **M3** | Transfer Learning Vision Model | MobileNetV3-Large (`97.53%` test acc) vs EfficientNet-B0 (`95.06%`) | **Completed** |
| **M4** | Explainable AI (Grad-CAM) | Activation hooks on `features.16`, Adebayo sanity check (`r=0.0000`) | **Completed** |
| **M5** | Agricultural Knowledge Base & RAG | 11 curated KP bulletins, FAISS `IndexFlatIP`, Hit@3 `100%` | **Completed** |
| **M6** | Multilingual Advisory Generation | Deterministic extractive synthesis, 33-term glossary, RTL Urdu | **Completed** |
| **M7** | Interactive Streamlit App | Bilingual web dashboard, opacity slider, follow-up Q&A | **Completed** |
| **M8** | Evaluation & Defense Pack | [Results Summary](docs/RESULTS_SUMMARY.md), [Defense Pack](docs/DEFENSE_PACK.md) | **Completed** |

---

## 🔬 Reproducibility & Limitations

- **Deterministic Seeding:** Randomness seeded with `src.utils.set_seed(42)`.
- **Data Isolation:** Train (`6,422`), Validation (`1,376`), and Test (`1,377`) splits have zero overlapping `leaf_id` or `sha256` entries.
- **Controlled Imagery Limitation:** Model metrics come exclusively from uniform background laboratory foliage images; no prospective field evaluation on rural KP smartphone photos has been conducted yet.
- **Grounded Generation:** Advisories use local extractive synthesis with verbatim institutional citations; unverified chemical dosages are never generated.

---

## 👥 Authors & Academic Context

* **Project:** KP Smart Crop Doctor
* **Course:** Final Year AI/ML Capstone Project
* **Institution:** Department of Computer Science / Artificial Intelligence
* **Target Geographic Region:** Khyber Pakhtunkhwa, Pakistan
