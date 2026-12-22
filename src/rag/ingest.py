"""Ingest curated Markdown & official PDFs into Phase 2 FAISS + BM25 hybrid index.

Supports:
1. Auditing and normalizing legacy Markdown bulletins under knowledge_base/documents/
   with explicit `needs_official_source_verification` tagging.
2. Ingesting verified official Markdown or PDF documents (via pypdf / pdfplumber)
   from knowledge_base/raw_sources/ paired with sidecar `<stem>.meta.yaml` or `.meta.json`.
3. Strict Pydantic metadata validation (`KPDocumentMetadata`).
4. Section-aware token chunking (target 300-450 tokens, 50-token overlap) for Phase 2
   documents, while preserving baseline 164-chunk index parity when rebuilding with
   `--preserve-legacy-chunks` (until external PDFs are added).
5. CLI entrypoint: `python -m src.rag.ingest --rebuild`
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.utils import get_logger
from src.rag.schema import CanonicalCrop, KPDocumentMetadata, normalize_legacy_doc_metadata
from src.rag.document_loader import AgriculturalDocument, clean_text, parse_markdown_with_frontmatter
from src.rag.chunker import infer_section_category, chunk_document
from src.rag.embedder import AgriculturalEmbedder
from src.rag.vector_store import FAISSVectorStore

logger = get_logger(__name__)

RAW_SOURCES_DIR: Path = config.KNOWLEDGE_BASE_DIR / "raw_sources"


def count_tokens_approx(text: str) -> int:
    """Estimate word/subword token count deterministically (~1.3 tokens per whitespace word)."""
    words = text.split()
    return max(0, int(round(len(words) * 1.25))) if words else 0


def chunk_text_by_tokens(
    text: str,
    min_tokens: int = 300,
    max_tokens: int = 420,
    overlap_tokens: int = 50,
) -> List[str]:
    """Split section prose into overlapping 300-450 token passages respecting paragraph/sentence bounds."""
    cleaned = clean_text(text)
    if not cleaned:
        return []

    # Map token budgets cleanly to word counts (approx 1.25 tokens/word -> ~240-336 words/chunk, ~40 words overlap)
    max_words = max(40, int(max_tokens / 1.25))
    min_words = max(20, int(min_tokens / 1.25))
    overlap_words = max(10, min(int(overlap_tokens / 1.25), max_words // 3))

    words = cleaned.split()
    if len(words) <= max_words:
        return [cleaned] if len(words) >= 6 else []

    passages: List[str] = []
    start = 0
    n_words = len(words)
    step = max(1, max_words - overlap_words)

    while start < n_words:
        end = min(start + max_words, n_words)
        # Try to snap end forward/backward slightly near sentence punctuation within tolerance
        if end < n_words:
            search_lo = max(start + min_words, end - 35)
            snapped = None
            for idx in range(end, search_lo - 1, -1):
                if words[idx - 1].endswith((".", "!", "?", "۔")):
                    snapped = idx
                    break
            if snapped is not None:
                end = snapped

        passage_text = " ".join(words[start:end]).strip()
        if passage_text:
            passages.append(passage_text)
        if end >= n_words:
            break
        start = max(start + 1, end - overlap_words)

    return passages


_GLYPH_G_RE = re.compile(r"/g\d+")
_CID_GLYPH_RE = re.compile(r"\(cid:\d+\)")
_READABLE_CHAR_RE = re.compile(r"[A-Za-z0-9\u0600-\u06FF]")
_DINGBAT_BULLET_RE = re.compile(r"[\uf082\uf083\uf0d8\uf071\uf076\uf0fc\uf0a7\u27a2]+")

# Plain-text structural heading patterns for born-digital government PDFs lacking Markdown '#'
_PLAIN_HEADING_RE = re.compile(
    r"^(?!.*\.{4,}\s*\d+\s*$)(?:"
    r"[IVX]{1,5}\.\s+[A-Z][^\n]{3,90}|"
    r"\d+(?:\.\d+){1,3}\.?\s+[A-Z][^\n]{3,90}|"
    r"\d+\.\s+(?:Introduction|Principles|Refining|Nutrition|Timing|Irrigation|Methods)[^\n]{0,80}|"
    r"(?:Land Preparation|Sowing Time|Seed Rate|Sowing method|Fertilizer Requirements|"
    r"Irrigation/water requirements|Diseases of wheat|Weed Control in Wheat Crops|"
    r"Harvesting and Post-Harvest Management of Wheat|Threshing|Recommended Wheat Varieties|"
    r"Local Recommendations|Agronomic Characteristics|Reaction to Diseases/Pests|"
    r"Quality and Yield|PROJECT BRIEF / BACKGROUND|Objectives/Major Activities|"
    r"METHODOLOGY OF NUTRIENT INDEXING SURVEY|Executive Summary|Way forward)\b[^\n]{0,80}"
    r")\s*$",
    re.MULTILINE,
)

# Lethal fumigant / WHO Class Ib chemical clauses to redact completely
_HAZARDOUS_CHEMICAL_CLAUSE_RE = re.compile(
    r"[^.!?\n•]*(?:\bfuradan\b|\bcarbofuran\b|\bphosphine\b|\baluminium phosphide\b|\baluminum phosphide\b)[^.!?\n]*[.!?]?",
    re.IGNORECASE,
)

# Executable pesticide/herbicide/insecticide/fungicide application rates
_CHEMICAL_DOSAGE_CONTEXT_RE = re.compile(
    r"(?:\b(?:apply|applying|spray|spraying|fumigate|treat(?:ing)?|herbicide|fungicide|insecticide|pesticide|"
    r"primextra|metolachlor|atrazine|mesotrione|gengwei|nicosulfuron|milagro|halosulfuron|orcus|wdg|"
    r"confidor|imidacloprid|spinetoram|emamectin|chlorantraniliprole|tilth|nativo|weed\s+control|granules?|sc|wp)\b)",
    re.IGNORECASE,
)
_FERTILIZER_OR_SEED_RE = re.compile(
    r"(?:\b(?:seed\s*rate|seeds?\s+per\s+acre|of\s+seed|dap|urea|mop|sop|fym|farmyard\s+manure|compost|"
    r"superphosphate|ammonium|potassium|nitrate|solubor|zinc\s+sulphate|manganese\s+sulphate)\b)",
    re.IGNORECASE,
)
_EXECUTABLE_RATE_RE = re.compile(
    r"\b(?:at\s+(?:a\s+)?|using\s+)?(?:rate\s+of\s+)?"
    r"\d+(?:\.\d+)?(?:\s*[-–—to]+\s*\d+(?:\.\d+)?)?\s*"
    r"(?:ml|milliliters?|millilitres?|cc|grams?|gm?|g|kg|kilograms?|tablets?|tabs?)\s*"
    r"(?:of\s+[a-z0-9\-]+\s*)?"
    r"(?:/|per)\s*(?:acre|ha|hectare|l|liter|litre|tank|kg|kilogram|ton|tonne)s?\b",
    re.IGNORECASE,
)


class PDFExtractionQualityError(ValueError):
    """Raised when extracted PDF text is empty, stubbed, NUL-corrupted, or glyph-garbled."""


def normalize_pdf_text(text: str) -> str:
    """Clean PDF extraction noise, PUA bullet dingbats, and invisible control spacing."""
    if not text:
        return ""
    cleaned = text.replace("\xa0", " ").replace("\u200b", "").replace("\ufeff", "")
    cleaned = _DINGBAT_BULLET_RE.sub(" - ", cleaned)
    cleaned = "\n".join(line.strip() for line in cleaned.splitlines())
    return clean_text(cleaned)


def validate_extracted_pdf_pages(page_texts: List[str], source_name: str = "document.pdf") -> None:
    """Reject scanned/stub PDFs, NUL streams, and broken /gNN or (cid:NN) font encodings."""
    if not page_texts:
        raise PDFExtractionQualityError(f"Rejected '{source_name}': PDF contains 0 extractable pages.")

    combined = "\n".join(page_texts)
    if "\x00" in combined:
        nul_count = combined.count("\x00")
        raise PDFExtractionQualityError(
            f"Rejected '{source_name}': contains {nul_count} NUL (\\u0000) byte(s) in extracted text."
        )

    g_tokens = _GLYPH_G_RE.findall(combined)
    if len(g_tokens) >= 3:
        raise PDFExtractionQualityError(
            f"Rejected '{source_name}': corrupted ToUnicode glyph encoding detected ({len(g_tokens)} '/gNN' tokens)."
        )

    cid_tokens = _CID_GLYPH_RE.findall(combined)
    if len(cid_tokens) >= 3:
        raise PDFExtractionQualityError(
            f"Rejected '{source_name}': corrupted CID font encoding detected ({len(cid_tokens)} '(cid:...)' tokens)."
        )

    repl_count = combined.count("\ufffd")
    if repl_count >= 5:
        raise PDFExtractionQualityError(
            f"Rejected '{source_name}': excessive Unicode replacement characters ({repl_count} '\\ufffd')."
        )

    per_page_readable = [len(_READABLE_CHAR_RE.findall(pg)) for pg in page_texts]
    total_readable = sum(per_page_readable)
    avg_readable = total_readable / max(1, len(page_texts))
    substantial_pages = sum(1 for c in per_page_readable if c >= 50)

    if substantial_pages == 0 or avg_readable < 50.0:
        raise PDFExtractionQualityError(
            f"Rejected '{source_name}': insufficient readable text layer "
            f"({total_readable} readable chars across {len(page_texts)} pages, avg={avg_readable:.1f}/page < 50)."
        )


def sanitize_chemical_dosages(text: str) -> str:
    """Redact WHO Class Ib/lethal fumigant dosing and strip executable pesticide dilution rates.

    Preserves cultural practices, seed rates, sowing calendars, varieties, irrigation,
    and NPK/organic fertilizer rates while routing chemical control to KP Extension confirmation.
    """
    if not text:
        return text

    # Unwrap mid-sentence PDF wraps only when continuation is lowercase/digit or split dosage phrase
    # so headings (Title Case / numbered / Markdown '#') keep their exact line boundaries.
    unwrapped = re.sub(
        r"([a-z0-9,(\–\-])[ \t]*\n[ \t]*(?=(?:[a-z]|Gold\s+80\s+WDG|\d+\s*(?:ml|g|kg|grams|tablets)|phosphine|carbofuran|furadan))",
        r"\1 ",
        text,
    )
    unwrapped = re.sub(r"\n{3,}", "\n\n", unwrapped)

    sanitized_lines: List[str] = []
    for line in unwrapped.splitlines():
        work = line
        # 1. Strip clause mentions of WHO Class Ib Carbofuran/Furadan or lethal Phosphine fumigant
        if _HAZARDOUS_CHEMICAL_CLAUSE_RE.search(work):
            def _redact_hazardous(match: re.Match) -> str:
                seg = match.group(0).strip()
                low = seg.lower()
                if "thinning" in low and ("8" in low or "cm" in low or "tall" in low):
                    return (
                        "Perform thinning after early-whorl pest scouting when plants are 8-12 cm tall "
                        "[restricted chemical timing redacted — consult KP Agriculture Extension]."
                    )
                if "phosphine" in low or "phosphide" in low:
                    return (
                        "[REDACTED: Lethal storage fumigant dosing removed — consult a certified "
                        "KP Agriculture Extension Officer for approved stored-grain pest control.]"
                    )
                return (
                    "[REDACTED: WHO Class Ib hazardous chemical dosing removed — "
                    "consult a certified KP Agriculture Extension Officer for safer registered IPM alternatives.]"
                )

            work = _HAZARDOUS_CHEMICAL_CLAUSE_RE.sub(_redact_hazardous, work)

        # 2. Strip executable pesticide/herbicide/insecticide application rates on chemical lines
        if _EXECUTABLE_RATE_RE.search(work) and (
            _CHEMICAL_DOSAGE_CONTEXT_RE.search(work) or not _FERTILIZER_OR_SEED_RE.search(work)
        ):
            def _redact_rate(m: re.Match) -> str:
                span_txt = m.group(0).lower()
                # Preserve pure agronomic units (seed rate, manure tons, NPK kg/acre or kg/ha) when non-pesticide
                if ("ton" in span_txt or "kg" in span_txt) and not _CHEMICAL_DOSAGE_CONTEXT_RE.search(work):
                    return m.group(0)
                return "[dosage withheld — verify registered label rate with KP Agriculture Extension]"

            work = _EXECUTABLE_RATE_RE.sub(_redact_rate, work)

        sanitized_lines.append(work)

    return "\n".join(sanitized_lines)


def _extract_pages_pypdf(pdf_path: Path) -> List[str]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages: List[str] = []
    for page in reader.pages:
        raw = page.extract_text() or ""
        pages.append(normalize_pdf_text(raw))
    return pages


def _extract_pages_pdfplumber(pdf_path: Path) -> List[str]:
    import pdfplumber

    pages: List[str] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            raw = page.extract_text() or ""
            pages.append(normalize_pdf_text(raw))
    return pages


def extract_pdf_text(pdf_path: Path) -> str:
    """Extract & strictly quality-validate text from an official agricultural PDF."""
    pypdf_err: Optional[Exception] = None
    try:
        pages = _extract_pages_pypdf(pdf_path)
        validate_extracted_pdf_pages(pages, source_name=pdf_path.name)
        non_empty = [p.strip() for p in pages if len(_READABLE_CHAR_RE.findall(p)) >= 50]
        return clean_text("\n\n".join(non_empty))
    except Exception as e:
        pypdf_err = e
        logger.warning(f"pypdf quality/extraction failed on {pdf_path.name}: {e}; trying pdfplumber fallback.")

    try:
        pages = _extract_pages_pdfplumber(pdf_path)
        validate_extracted_pdf_pages(pages, source_name=pdf_path.name)
        non_empty = [p.strip() for p in pages if len(_READABLE_CHAR_RE.findall(p)) >= 50]
        return clean_text("\n\n".join(non_empty))
    except Exception as plumber_err:
        if isinstance(plumber_err, PDFExtractionQualityError):
            raise plumber_err
        if isinstance(pypdf_err, PDFExtractionQualityError):
            raise PDFExtractionQualityError(
                f"{pypdf_err} (pdfplumber fallback also failed: {plumber_err})"
            ) from plumber_err
        raise RuntimeError(
            f"Unable to extract validated text from PDF {pdf_path.name}: pypdf={pypdf_err}; pdfplumber={plumber_err}"
        ) from plumber_err


def _load_sidecar_metadata(file_path: Path) -> Dict[str, Any]:
    """Load mandatory metadata sidecar (<stem>.meta.yaml / .yml / .json or <name>.meta.yaml)."""
    candidates = [
        file_path.with_suffix(".meta.yaml"),
        file_path.with_suffix(".meta.yml"),
        file_path.with_suffix(".meta.json"),
        file_path.parent / f"{file_path.name}.meta.yaml",
        file_path.parent / f"{file_path.name}.meta.json",
    ]
    for cand in candidates:
        if cand.exists():
            raw = cand.read_text(encoding="utf-8")
            if cand.suffix == ".json":
                return json.loads(raw)
            return yaml.safe_load(raw) or {}
    raise FileNotFoundError(
        f"Missing provenance sidecar metadata for '{file_path.name}'. "
        f"Provide '{file_path.stem}.meta.yaml' matching src/rag/schema.py KPDocumentMetadata."
    )


def parse_raw_source_file(file_path: Path) -> Tuple[AgriculturalDocument, KPDocumentMetadata]:
    """Parse and strictly validate a raw Phase 2 Markdown or PDF bulletin."""
    suffix = file_path.suffix.lower()
    if suffix == ".md":
        txt = file_path.read_text(encoding="utf-8")
        if txt.startswith("---"):
            parts = txt.split("---", 2)
            raw_meta = yaml.safe_load(parts[1]) or {}
            content = clean_text(parts[2] if len(parts) >= 3 else "")
        else:
            raw_meta = _load_sidecar_metadata(file_path)
            content = clean_text(txt)
    elif suffix == ".pdf":
        raw_meta = _load_sidecar_metadata(file_path)
        content = extract_pdf_text(file_path)
    else:
        raise ValueError(f"Unsupported raw source format '{suffix}' for {file_path.name}")

    if len(content) < 50:
        raise ValueError(f"Extracted content from {file_path.name} is too short ({len(content)} chars).")

    # Enforce deterministic chemical-safety dosage & banned-fumigant redaction on official sources
    content = sanitize_chemical_dosages(content)

    validated = KPDocumentMetadata(**raw_meta)
    doc = AgriculturalDocument(
        doc_id=validated.doc_id,
        title=validated.title,
        content=content,
        crop=validated.crop.value,
        disease=validated.disease or validated.topic.value.replace("_", " ").title(),
        disease_class=validated.disease_class or f"{validated.crop.value}___{validated.topic.value}",
        organization=validated.organization or validated.source_authority.value,
        author=validated.author or validated.source_authority.value,
        publication_date=validated.publication_date,
        source_url=validated.source_url_or_ref,
        region=", ".join(z.value for z in validated.agro_zone),
        license="Verified Agricultural Publication",
        language=validated.language.value,
        file_path=file_path,
        raw_metadata=validated.model_dump(mode="json"),
    )
    return doc, validated


def build_phase2_chunk_metadata(
    chunk_id: str,
    doc: AgriculturalDocument,
    validated_meta: KPDocumentMetadata,
    section_title: str,
    category: str,
    text: str,
    chunk_index: int,
) -> Dict[str, Any]:
    """Construct complete chunk metadata dictionary combining legacy & Phase 2 schema fields."""
    meta_dict = validated_meta.model_dump(mode="json")
    return {
        "chunk_id": chunk_id,
        "doc_id": doc.doc_id,
        "text": text,
        "section_title": section_title,
        "category": category,
        "crop": validated_meta.crop.value,
        "disease": doc.disease,
        "disease_class": doc.disease_class,
        "title": doc.title,
        "organization": doc.organization,
        "author": doc.author,
        "source_url": doc.source_url,
        "source_url_or_ref": validated_meta.source_url_or_ref,
        "publication_date": doc.publication_date,
        "license": doc.license,
        "region": doc.region,
        "capability_tier": validated_meta.capability_tier.value,
        "topic": validated_meta.topic.value,
        "agro_zone": [z.value for z in validated_meta.agro_zone],
        "season": validated_meta.season.value,
        "source_authority": validated_meta.source_authority.value,
        "verification_status": validated_meta.verification_status.value,
        "language": validated_meta.language.value,
        "safety_table": meta_dict.get("safety_table"),
        "chunk_index": chunk_index,
        "char_count": len(text),
        "word_count": len(text.split()),
        "approx_tokens": count_tokens_approx(text),
    }


def chunk_validated_document(
    doc: AgriculturalDocument,
    validated_meta: KPDocumentMetadata,
    min_tokens: int = 300,
    max_tokens: int = 420,
    overlap_tokens: int = 50,
    legacy_char_chunk_size: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Segment validated document into section-aware chunks with full schema metadata."""
    if legacy_char_chunk_size is not None:
        legacy_chunks = chunk_document(
            doc,
            chunk_size=legacy_char_chunk_size,
            chunk_overlap=config.CHUNK_OVERLAP,
        )
        return [
            build_phase2_chunk_metadata(
                chunk_id=c.chunk_id,
                doc=doc,
                validated_meta=validated_meta,
                section_title=c.section_title,
                category=c.category,
                text=c.text,
                chunk_index=c.chunk_index,
            )
            for c in legacy_chunks
        ]

    raw_content = doc.content
    section_pattern = re.compile(r"^#{1,2}\s+(.+)$", re.MULTILINE)
    matches = list(section_pattern.finditer(raw_content))
    if not matches:
        # Fallback to structural heading boundaries in born-digital plain-text PDFs
        plain_matches = [m for m in _PLAIN_HEADING_RE.finditer(raw_content) if len(m.group(0).strip()) >= 4]
        matches = plain_matches

    sections: List[Tuple[str, str]] = []
    if not matches:
        sections.append(("General Overview", raw_content))
    else:
        if matches[0].start() > 0:
            intro = raw_content[: matches[0].start()].strip()
            if intro:
                sections.append(("Introduction", intro))
        for i, match in enumerate(matches):
            sec_title = match.group(1).strip() if match.lastindex else match.group(0).strip()
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(raw_content)
            sec_body = raw_content[start:end].strip()
            if sec_body:
                sections.append((sec_title, sec_body))

    out_chunks: List[Dict[str, Any]] = []
    c_idx = 0
    for sec_title, sec_body in sections:
        category = infer_section_category(sec_title)
        passages = chunk_text_by_tokens(
            sec_body,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )
        for passage in passages:
            chunk_id = f"{doc.doc_id}-T{c_idx:03d}"
            ctx_text = (
                f"[{validated_meta.crop.value} | {doc.disease} | "
                f"Authority: {validated_meta.source_authority.value} | Section: {sec_title}]\n{passage}"
            )
            out_chunks.append(
                build_phase2_chunk_metadata(
                    chunk_id=chunk_id,
                    doc=doc,
                    validated_meta=validated_meta,
                    section_title=sec_title,
                    category=category,
                    text=ctx_text,
                    chunk_index=c_idx,
                )
            )
            c_idx += 1

    if not out_chunks and raw_content.strip():
        chunk_id = f"{doc.doc_id}-T000"
        ctx_text = (
            f"[{validated_meta.crop.value} | {doc.disease} | "
            f"Authority: {validated_meta.source_authority.value}]\n{raw_content.strip()}"
        )
        out_chunks.append(
            build_phase2_chunk_metadata(
                chunk_id=chunk_id,
                doc=doc,
                validated_meta=validated_meta,
                section_title="General Overview",
                category="general_guidance",
                text=ctx_text,
                chunk_index=0,
            )
        )

    return out_chunks


def rebuild_hybrid_index(
    documents_dir: Path = config.KB_DOCUMENTS_DIR,
    raw_sources_dir: Path = RAW_SOURCES_DIR,
    vector_store_dir: Path = config.KB_VECTOR_STORE_DIR,
    embedding_model_name: Optional[str] = None,
    preserve_legacy_char_chunks: bool = True,
    min_tokens: int = 300,
    max_tokens: int = 420,
    overlap_tokens: int = 50,
) -> FAISSVectorStore:
    """Ingest validated docs from documents_dir and raw_sources_dir into FAISS + BM25."""
    all_chunk_dicts: List[Dict[str, Any]] = []
    seen_doc_ids: set[str] = set()

    # 1. Load raw official sources first (PDFs & verified Markdown override legacy docs with same doc_id)
    if raw_sources_dir.exists():
        raw_files = sorted(
            [
                p
                for p in raw_sources_dir.iterdir()
                if (
                    p.is_file()
                    and p.suffix.lower() in {".pdf", ".md"}
                    and not p.name.startswith(".")
                    and p.name.lower() not in {"readme.md", "quarantine_log.md"}
                )
            ]
        )
        for rf in raw_files:
            doc, vmeta = parse_raw_source_file(rf)
            if vmeta.doc_id in seen_doc_ids:
                raise ValueError(f"Duplicate doc_id detected in raw_sources: '{vmeta.doc_id}'")
            seen_doc_ids.add(vmeta.doc_id)
            chunks = chunk_validated_document(
                doc,
                vmeta,
                min_tokens=min_tokens,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
            )
            all_chunk_dicts.extend(chunks)
            logger.info(f"Ingested verified source [{vmeta.doc_id}] ({rf.name}) -> {len(chunks)} chunks")

    # 2. Load curated Markdown documents from documents_dir
    if documents_dir.exists():
        for mf in sorted(documents_dir.glob("*.md")):
            if mf.name.startswith("."):
                continue
            doc = parse_markdown_with_frontmatter(mf)
            vmeta = normalize_legacy_doc_metadata(doc.raw_metadata or doc.to_dict())
            if vmeta.doc_id in seen_doc_ids:
                logger.info(f"Skipping legacy document [{vmeta.doc_id}] overridden by raw_sources.")
                continue
            seen_doc_ids.add(vmeta.doc_id)
            char_size = config.CHUNK_SIZE if preserve_legacy_char_chunks else None
            chunks = chunk_validated_document(
                doc,
                vmeta,
                min_tokens=min_tokens,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
                legacy_char_chunk_size=char_size,
            )
            all_chunk_dicts.extend(chunks)

    if not all_chunk_dicts:
        raise RuntimeError("No documents ingested; cannot build empty vector store.")

    embedder = AgriculturalEmbedder(model_name=embedding_model_name or config.EMBEDDING_MODEL_NAME)
    passage_texts = [c["text"] for c in all_chunk_dicts]
    embeddings = embedder.embed_texts(passage_texts, batch_size=32, show_progress=True)

    store = FAISSVectorStore(dimension=embedder.dimension, embedding_model_name=embedder.model_name)
    store.add_embeddings(embeddings, all_chunk_dicts)
    store.save(
        index_file=vector_store_dir / "faiss_index.bin",
        metadata_file=vector_store_dir / "chunks_metadata.json",
    )
    return store


def get_kb_status_report(
    vector_store_dir: Path = config.KB_VECTOR_STORE_DIR,
) -> Dict[str, Any]:
    """Inspect active index embedding model, chunk counts, and per-crop verification counts."""
    idx_path = vector_store_dir / "faiss_index.bin"
    meta_path = vector_store_dir / "chunks_metadata.json"
    manifest_path = vector_store_dir / "index_manifest.json"

    if not idx_path.exists() or not meta_path.exists():
        return {
            "index_exists": False,
            "active_embedding_model": config.EMBEDDING_MODEL_NAME,
            "chunk_count": 0,
            "document_count": 0,
            "per_crop_verification": {},
            "ingested_crops": [],
            "missing_kp_crops": [c.value for c in CanonicalCrop if c != CanonicalCrop.GENERAL],
        }

    store = FAISSVectorStore.load(index_file=idx_path, metadata_file=meta_path)
    manifest: Dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Deduplicate by doc_id per crop
    docs_by_crop: Dict[str, Dict[str, str]] = {}
    for ch in store.chunks_metadata:
        crop = str(ch.get("crop", "General"))
        if crop.lower() in {"corn", "corn_(maize)"}:
            crop = "Maize"
        doc_id = str(ch.get("doc_id", ch.get("chunk_id", "DOC")))
        ver = str(ch.get("verification_status", "needs_official_source_verification"))
        docs_by_crop.setdefault(crop, {})[doc_id] = ver

    per_crop_summary: Dict[str, Dict[str, int]] = {}
    all_doc_statuses: Dict[str, int] = {
        "verified_official": 0,
        "agronomist_reviewed": 0,
        "needs_official_source_verification": 0,
    }
    for crop, doc_map in sorted(docs_by_crop.items()):
        counts = {
            "total_docs": len(doc_map),
            "verified_official": 0,
            "agronomist_reviewed": 0,
            "needs_official_source_verification": 0,
        }
        for ver in doc_map.values():
            if ver in counts:
                counts[ver] += 1
                all_doc_statuses[ver] += 1
            else:
                counts["needs_official_source_verification"] += 1
                all_doc_statuses["needs_official_source_verification"] += 1
        per_crop_summary[crop] = counts

    kp_crops = [c.value for c in CanonicalCrop if c != CanonicalCrop.GENERAL]
    ingested_kp = [c for c in kp_crops if c in docs_by_crop]
    missing_kp = [c for c in kp_crops if c not in docs_by_crop]

    return {
        "index_exists": True,
        "active_embedding_model": manifest.get("embedding_model_name", store.embedding_model_name),
        "configured_primary_model": config.EMBEDDING_MODEL_NAME,
        "chunk_count": store.index.ntotal,
        "bm25_chunk_count": store.bm25.num_docs if store.bm25 is not None else 0,
        "document_count": sum(len(v) for v in docs_by_crop.values()),
        "verification_totals": all_doc_statuses,
        "per_crop_verification": per_crop_summary,
        "ingested_crops": ingested_kp,
        "missing_kp_crops": missing_kp,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate & rebuild KP hybrid FAISS + BM25 knowledge index.")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild persistent FAISS and BM25 indices.")
    parser.add_argument(
        "--check-status",
        action="store_true",
        help="Print active embedding model, chunk count, and verification status per KP crop.",
    )
    parser.add_argument(
        "--token-chunk-all",
        action="store_true",
        help="Re-chunk even legacy Markdown bulletins with 300-420 token splitter instead of preserving 164 legacy chunks.",
    )
    parser.add_argument("--model", type=str, default=None, help="Override embedding model name.")
    args = parser.parse_args()

    if args.check_status:
        report = get_kb_status_report()
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    if not args.rebuild:
        parser.print_help()
        return

    store = rebuild_hybrid_index(
        embedding_model_name=args.model,
        preserve_legacy_char_chunks=not args.token_chunk_all,
    )
    print(f"Rebuilt hybrid index: {store.index.ntotal} chunks, model={store.embedding_model_name}")


if __name__ == "__main__":
    main()
