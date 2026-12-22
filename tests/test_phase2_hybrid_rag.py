"""Phase 2 verification tests: Strict schema, KB source audit, multilingual hybrid RAG,
BM25+FAISS RRF pre-filtering, PDF ingestion, and capability-tier enforcement.
"""

import json
from pathlib import Path
import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from src import config
from src.rag.schema import (
    AgroZone,
    CapabilityTier,
    CanonicalCrop,
    CropSeason,
    DocumentLanguage,
    KPDocumentMetadata,
    KnowledgeTopic,
    SafetyTableBlock,
    SourceAuthority,
    VerificationStatus,
    normalize_legacy_doc_metadata,
)
from src.rag.bm25 import BM25Index, tokenize_agricultural_text
from src.rag.embedder import AgriculturalEmbedder, uses_e5_prefixes
from src.rag.ingest import (
    chunk_text_by_tokens,
    count_tokens_approx,
    rebuild_hybrid_index,
)
from src.rag.vector_store import FAISSVectorStore
from src.rag.retriever import (
    AgriculturalRetriever,
    detect_out_of_scope_crop,
    infer_crop_from_query,
    normalize_crop_name,
)
from src.rag.generator import GroundedAdvisoryGenerator
from src.rag.translator import AgriculturalTranslator


def _build_valid_pdf_bytes(text: str) -> bytes:
    """Construct a valid single-page PDF with exact xref byte offsets."""
    safe_txt = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_body = f"BT /F1 12 Tf 72 720 Td ({safe_txt}) Tj ET".encode("latin-1")

    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /Resources << /Font << /F1 "
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> "
            b"/MediaBox [0 0 612 792] /Contents 4 0 R >> endobj\n"
        ),
        b"4 0 obj << /Length " + str(len(stream_body)).encode() + b" >>\nstream\n" + stream_body + b"\nendstream\nendobj\n",
    ]
    header = b"%PDF-1.4\n"
    buf = bytearray(header)
    offsets = []
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        buf.extend(f"{off:010d} 00000 n \n".encode())
    buf.extend(
        f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    )
    return bytes(buf)


@pytest.fixture(scope="module")
def active_retriever():
    return AgriculturalRetriever(min_similarity_threshold=0.45)


# =============================================================================
# 1. Strict KP Schema & Legacy Source Audit Validation
# =============================================================================


def test_schema_validation_rejects_invalid_and_dishonest_metadata():
    """KPDocumentMetadata rejects missing fields, invalid agro_zone, and tier/verification lies."""
    valid_payload = {
        "doc_id": "KP-PARC-WHEAT-001",
        "title": "Wheat Yellow Rust (Pirsabak-2013) Management Bulletin",
        "crop": "Wheat",
        "capability_tier": "knowledge_only",
        "topic": "disease",
        "agro_zone": ["peshawar_valley", "mardan_swabi"],
        "season": "rabi",
        "source_authority": "CCRI_PIRSABAK",
        "source_url_or_ref": "PARC-CCRI-2024-WR-01",
        "verification_status": "verified_official",
        "language": "en",
        "safety_table": {
            "ipm_steps_first": ["Plant resistant cultivar Pirsabak-2013", "Scout weekly after rain"],
            "active_ingredient": "Propiconazole (verify registration locally)",
            "frac_irac_group": "FRAC 3",
            "phi_days": 30,
            "ppe_required": ["gloves", "eye protection"],
        },
    }
    meta = KPDocumentMetadata(**valid_payload)
    assert meta.crop == CanonicalCrop.WHEAT
    assert meta.capability_tier == CapabilityTier.KNOWLEDGE_ONLY

    # Reject invalid agro_zone
    bad_zone = dict(valid_payload, agro_zone=["invalid_district_xyz"])
    with pytest.raises(ValidationError):
        KPDocumentMetadata(**bad_zone)

    # Reject missing crop / source_authority
    no_crop = dict(valid_payload)
    del no_crop["crop"]
    with pytest.raises(ValidationError):
        KPDocumentMetadata(**no_crop)

    no_auth = dict(valid_payload)
    del no_auth["source_authority"]
    with pytest.raises(ValidationError):
        KPDocumentMetadata(**no_auth)

    # Reject falsely assigning vision_and_knowledge to Category 3 crop (Wheat)
    fake_vision = dict(valid_payload, capability_tier="vision_and_knowledge")
    with pytest.raises(ValidationError):
        KPDocumentMetadata(**fake_vision)

    # Reject claiming verified_official on UNVERIFIED_LEGACY or LEGACY_CURATED
    fake_verified = dict(
        valid_payload,
        source_authority="LEGACY_CURATED",
        source_url_or_ref="UNVERIFIED_LEGACY",
        verification_status="verified_official",
    )
    with pytest.raises(ValidationError):
        KPDocumentMetadata(**fake_verified)


def test_all_11_legacy_bulletins_flagged_unverified_and_audited():
    """All 11 legacy Markdown bulletins and docs/KB_SOURCE_AUDIT.md must flag unverified URLs."""
    audit_report = config.PROJECT_ROOT / "docs" / "KB_SOURCE_AUDIT.md"
    assert audit_report.exists()
    audit_txt = audit_report.read_text(encoding="utf-8")
    assert "needs_official_source_verification" in audit_txt
    assert "UNVERIFIED_LEGACY" in audit_txt

    md_files = sorted(config.KB_DOCUMENTS_DIR.glob("*.md"))
    assert len(md_files) == 11
    for p in md_files:
        txt = p.read_text(encoding="utf-8")
        meta_raw = yaml.safe_load(txt.split("---", 2)[1])
        assert meta_raw.get("verification_status") == "needs_official_source_verification"
        assert meta_raw.get("source_url_or_ref") == "UNVERIFIED_LEGACY"
        normalized = normalize_legacy_doc_metadata(meta_raw)
        assert normalized.verification_status == VerificationStatus.NEEDS_OFFICIAL_SOURCE_VERIFICATION
        assert normalized.source_url_or_ref == "UNVERIFIED_LEGACY"


# =============================================================================
# 2. Multilingual Aliases & Zero Cross-Crop Leakage
# =============================================================================


@pytest.mark.parametrize(
    "alias,expected_crop",
    [
        # Apple (EN, UR, Roman UR, Pashto)
        ("apple", "Apple"),
        ("سیب", "Apple"),
        ("saib", "Apple"),
        ("مڼه", "Apple"),
        # Maize
        ("Corn_(maize)", "Maize"),
        ("مکئی", "Maize"),
        ("makai", "Maize"),
        ("جوار", "Maize"),
        # Potato
        ("potato", "Potato"),
        ("آلو", "Potato"),
        ("aaloo", "Potato"),
        ("پټاټې", "Potato"),
        # Category 3 crops across 4 scripts/languages
        ("wheat", "Wheat"),
        ("گندم", "Wheat"),
        ("gandum", "Wheat"),
        ("غنم", "Wheat"),
        ("sugarcane", "Sugarcane"),
        ("کماد", "Sugarcane"),
        ("ganna", "Sugarcane"),
        ("tobacco", "Tobacco"),
        ("تمباکو", "Tobacco"),
        ("tomato", "Tomato"),
        ("ٹماٹر", "Tomato"),
        ("tamatar", "Tomato"),
        ("onion", "Onion"),
        ("پیاز", "Onion"),
        ("piyaz", "Onion"),
        ("پیاځ", "Onion"),
        ("آلو بخارا", "Peach_Plum"),
        ("aloo bukhara", "Peach_Plum"),
        ("شفتالو", "Peach_Plum"),
        ("مالٹا", "Citrus"),
        ("کینو", "Citrus"),
    ],
)
def test_10_crop_multilingual_canonical_aliases(alias, expected_crop):
    assert normalize_crop_name(alias) == expected_crop


@pytest.mark.parametrize(
    "query,expected_crop",
    [
        ("What causes foliar leaf spots and blight?", "Maize"),
        ("مکئی کے پتوں پر دھبے اور کنٹرول", "Maize"),
        ("makai ke patton par dhabbe ka ilaj", "Maize"),
        ("جوار ناروغی او دھبے علاج", "Maize"),
        ("پټاټې پچھیتی جھلساؤ علامات او پھپھوند کش", "Potato"),
        ("aaloo ka pacheti jhulsa aur mancozeb spray", "Potato"),
        ("مڼه د پپڑی روگ علامات او حفاظتی پھپھوند کش", "Apple"),
        ("seb ke patton par papri rog ki alamat", "Apple"),
    ],
)
def test_zero_cross_crop_leakage_multilingual_queries(active_retriever, query, expected_crop):
    """Verify 0% cross-crop leakage across English, Urdu script, Roman Urdu, and Pashto."""
    explicit_filter = expected_crop if infer_crop_from_query(query) is None else None
    resp = active_retriever.retrieve(query, top_k=5, filter_crop=explicit_filter)
    assert resp.status == "success"
    assert len(resp.chunks) > 0
    for chunk in resp.chunks:
        assert normalize_crop_name(chunk.crop) == expected_crop


# =============================================================================
# 3. E5 Prefixing, Token Chunking, PDF Ingestion & Hybrid BM25+Dense RRF
# =============================================================================


def test_e5_prefix_helper_and_formatting():
    """Verify E5 prefix detection cleanly applies 'query:' / 'passage:' formatting."""
    assert uses_e5_prefixes("intfloat/multilingual-e5-small") is True
    assert uses_e5_prefixes("sentence-transformers/all-MiniLM-L6-v2") is False

    # Lightweight prefix formatting verification without requiring remote E5 download
    embedder = AgriculturalEmbedder.__new__(AgriculturalEmbedder)
    embedder.apply_e5_prefixes = True
    assert embedder.format_query("Wheat stripe rust") == "query: Wheat stripe rust"
    assert embedder.format_passage("Use Pirsabak-2013 seed") == "passage: Use Pirsabak-2013 seed"


def test_pdf_ingestion_token_chunking_and_hybrid_bm25_rrf(tmp_path):
    """Ingest a real synthetic Wheat PDF + sidecar into a temporary hybrid store and query Category 3."""
    raw_dir = tmp_path / "raw_sources"
    docs_dir = tmp_path / "empty_legacy"
    store_dir = tmp_path / "vector_store"
    raw_dir.mkdir()
    docs_dir.mkdir()

    # Build a >=650 word Wheat bulletin inside a valid PDF so token chunker produces overlapping ~300-420 token chunks
    paragraph_a = (
        "## 1. Resistant Wheat Cultivars and Stripe Rust Prevention\n"
        "Cereal Crops Research Institute Pirsabak recommends planting resistant wheat cultivar "
        "Pirsabak-2013 and Khaista-2017 across Mardan and Swabi districts during November rabi sowing. "
    ) + ("Balanced nitrogen and potassium fertility strengthens foliar immunity against Puccinia striiformis. " * 22)
    paragraph_b = (
        "\n## 2. IPM Scouting and Fungicide Safety\n"
        "Field scouting must precede chemical sprays. Active ingredient Azoxystrobin + Tebuconazole "
        "should only be used with verified label dilution from KP Agriculture Extension. "
    ) + ("Destroy volunteer wheat bridges before autumn monsoon seeding to lower rust inoculum. " * 20)
    full_text = paragraph_a + paragraph_b

    # Test token-based chunker range independently first
    token_chunks = chunk_text_by_tokens(full_text, min_tokens=300, max_tokens=420, overlap_tokens=50)
    assert len(token_chunks) >= 2
    assert 200 <= count_tokens_approx(token_chunks[0]) <= 450

    pdf_path = raw_dir / "ccri_wheat_rust.pdf"
    pdf_path.write_bytes(_build_valid_pdf_bytes(full_text.replace("\n", " ")))

    meta_yaml = raw_dir / "ccri_wheat_rust.meta.yaml"
    meta_yaml.write_text(
        yaml.safe_dump(
            {
                "doc_id": "KP-CCRI-WHT-001",
                "title": "Wheat Yellow Rust Pirsabak-2013 Extension Advisory",
                "crop": "Wheat",
                "capability_tier": "knowledge_only",
                "topic": "disease",
                "agro_zone": ["mardan_swabi", "peshawar_valley"],
                "season": "rabi",
                "source_authority": "CCRI_PIRSABAK",
                "source_url_or_ref": "CCRI-PIRSABAK-BULLETIN-2024-01",
                "verification_status": "verified_official",
                "language": "en",
            }
        ),
        encoding="utf-8",
    )

    store = rebuild_hybrid_index(
        documents_dir=docs_dir,
        raw_sources_dir=raw_dir,
        vector_store_dir=store_dir,
        embedding_model_name=getattr(
            config,
            "FALLBACK_EMBEDDING_MODEL_NAME",
            "sentence-transformers/all-MiniLM-L6-v2",
        ),
        preserve_legacy_char_chunks=False,
    )

    assert (store_dir / "faiss_index.bin").exists()
    assert (store_dir / "bm25_index.json").exists()
    assert (store_dir / "index_manifest.json").exists()

    reloaded = FAISSVectorStore.load(
        index_file=store_dir / "faiss_index.bin",
        metadata_file=store_dir / "chunks_metadata.json",
    )
    assert reloaded.bm25 is not None

    temp_retriever = AgriculturalRetriever(vector_store=reloaded, min_similarity_threshold=0.35)
    # Matching agro_zone & exact cultivar token via hybrid BM25+Dense succeeds as Category 3 knowledge_only
    resp_ok = temp_retriever.retrieve(
        "Should farmers sow Pirsabak-2013 cultivar for wheat rust?",
        top_k=3,
        filter_agro_zone="mardan_swabi",
    )
    assert resp_ok.status == "success"
    assert resp_ok.capability_tier == "knowledge_only"
    assert resp_ok.chunks[0].verification_status == "verified_official"
    assert resp_ok.chunks[0].bm25_score > 0.0

    # Non-matching agro_zone (di_khan) is strictly excluded by pre-filter
    resp_wrong_zone = temp_retriever.retrieve(
        "Wheat Pirsabak-2013 advisory",
        top_k=3,
        filter_agro_zone="di_khan",
    )
    assert resp_wrong_zone.status == "information_unavailable"


def test_bm25_exact_token_promotion_inside_prefiltered_subset():
    """Verify BM25+RRF promotes exact cultivar/active-ingredient tokens over generic dense ties."""
    store = FAISSVectorStore(dimension=4)
    # Deliberately make vector[0] slightly higher cosine than vector[1], while passage[1] holds rare cultivar token
    vectors = np.array(
        [
            [0.95, 0.31, 0.0, 0.0],  # Maize generic chunk
            [0.85, 0.52, 0.0, 0.0],  # Maize chunk mentioning exact cultivar Azam-White-KP
            [1.00, 0.00, 0.0, 0.0],  # Potato chunk (must be excluded by Maize pre-filter)
        ],
        dtype=np.float32,
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    metadata = [
        {"chunk_id": "m0", "crop": "Maize", "text": "Maize leaf disease general prevention."},
        {"chunk_id": "m1", "crop": "Maize", "text": "Plant resistant cultivar Azam-White-KP in Swabi."},
        {"chunk_id": "p2", "crop": "Potato", "text": "Potato cultivar Azam-White-KP distractor."},
    ]
    store.add_embeddings(vectors, metadata)

    q_vec = np.array([0.96, 0.28, 0.0, 0.0], dtype=np.float32)
    maize_ids = [0, 1]
    hits = store.hybrid_search(
        query_vector=q_vec,
        query_text="Azam-White-KP",
        top_k=2,
        allowed_indices=maize_ids,
    )
    assert len(hits) == 2
    assert hits[0][0]["chunk_id"] == "m1"
    assert hits[0][3] > 0.0  # Exact BM25 score on Azam-White-KP
    assert hits[1][3] == 0.0
    assert all(m["crop"] == "Maize" for m, _, _, _ in hits)


# =============================================================================
# 4. Capability Tier Honesty, Citations & Benchmark Integrity
# =============================================================================


def test_capability_tier_honesty_and_unverified_citation_disclosure(active_retriever):
    """Uningested Category 3 crops abstain honestly; legacy citations clearly mark UNVERIFIED_LEGACY."""
    gen = GroundedAdvisoryGenerator(
        retriever=active_retriever,
        translator=AgriculturalTranslator(enable_online=False),
    )
    # Uningested Tomato must abstain cleanly rather than hallucinating
    adv_tomato = gen.generate_advisory(
        query="ٹماٹر کے ارلی بلائٹ کی علامات اور علاج",
        language="ur",
    )
    assert adv_tomato.status == "information_unavailable"
    assert adv_tomato.evidence_chunks_count == 0

    # In-domain legacy doc discloses unverified legacy status explicitly
    adv_pot = gen.generate_advisory(
        query="What symptoms indicate potato late blight in Swat?",
        crop="Potato",
        disease_class="Potato___Late_blight",
        language="en",
    )
    assert adv_pot.status == "grounded"
    assert adv_pot.capability_tier == "vision_and_knowledge"
    assert any("UNVERIFIED_LEGACY" in c for c in adv_pot.source_citations)
    assert any("needs_official_source_verification" in b for b in adv_pot.verification_badges)


def test_phase2_benchmark_report_metrics_meet_targets():
    """Confirm 100+ query bilingual RAG benchmark report exists and meets safety thresholds."""
    report_path = config.EVALUATION_DIR / "rag_benchmark_phase2_report.json"
    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["total_queries"] >= 100
    assert report["abstention_trap_queries"] >= 30
    assert report["metrics"]["cross_crop_leakage_rate"] == 0.0
    assert report["metrics"]["ood_false_accept_rate"] < 0.05


def test_kb_check_status_report():
    """Verify --check-status helper reports active embedder, chunk count, and verification tallies."""
    from src.rag.ingest import get_kb_status_report

    status = get_kb_status_report()
    assert status["index_exists"] is True
    assert status["chunk_count"] > 0
    assert status["chunk_count"] == status["bm25_chunk_count"]
    assert status["document_count"] >= 17
    assert set(status["ingested_crops"]) >= {"Apple", "Maize", "Potato"}
    assert "needs_official_source_verification" in status["verification_totals"]


@pytest.mark.parametrize(
    "noise_query",
    [
        "asdfgh qwerty zxcvbn random gibberish xyz",
        "Software engineering microservices Kubernetes deployment YAML",
        "What is the best cricket batting stance in Peshawar?",
        "How to repair a 2022 tractor diesel fuel injector pump?",
        "کتنی خوبصورت شام ہے آج موسم بہت اچھا ہے",
    ],
)
def test_off_topic_noise_rejected_under_active_embedder(active_retriever, noise_query):
    """Calibrated model-aware threshold must reject gibberish & off-topic non-ag queries."""
    resp = active_retriever.retrieve(noise_query, top_k=3)
    assert resp.status == "information_unavailable"
    assert len(resp.chunks) == 0
