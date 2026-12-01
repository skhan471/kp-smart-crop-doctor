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


def extract_pdf_text(pdf_path: Path) -> str:
    """Extract readable text from an official agricultural PDF using pypdf with pdfplumber fallback."""
    extracted_pages: List[str] = []
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        for page in reader.pages:
            txt = page.extract_text() or ""
            if txt.strip():
                extracted_pages.append(txt.strip())
    except Exception as e:
        logger.warning(f"pypdf failed on {pdf_path.name} ({e}); falling back to pdfplumber.")
        extracted_pages = []

    if not extracted_pages:
        try:
            import pdfplumber

            with pdfplumber.open(str(pdf_path)) as pdf:
                for page in pdf.pages:
                    txt = page.extract_text() or ""
                    if txt.strip():
                        extracted_pages.append(txt.strip())
        except Exception as e:
            raise RuntimeError(f"Unable to extract text from PDF {pdf_path.name}: {e}") from e

    combined = "\n\n".join(extracted_pages)
    return clean_text(combined)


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

    sections: List[Tuple[str, str]] = []
    if not matches:
        sections.append(("General Overview", raw_content))
    else:
        if matches[0].start() > 0:
            intro = raw_content[: matches[0].start()].strip()
            if intro:
                sections.append(("Introduction", intro))
        for i, match in enumerate(matches):
            sec_title = match.group(1).strip()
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
                if p.is_file() and p.suffix.lower() in {".pdf", ".md"} and not p.name.startswith(".") and p.name.lower() != "readme.md"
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
