"""Agricultural knowledge retriever module for source-grounded RAG.

Provides semantic top-k retrieval, metadata filtering by crop or disease class,
explicit source citation formatting, and guardrails for unsupported or out-of-scope queries.
"""

import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import numpy as np

from src import config
from src.utils import get_logger
from src.rag.embedder import AgriculturalEmbedder
from src.rag.vector_store import FAISSVectorStore

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    """Represents a single retrieved chunk with similarity score and citation string."""

    chunk_id: str
    doc_id: str
    title: str
    crop: str
    disease: str
    disease_class: str
    section_title: str
    category: str
    text: str
    organization: str
    author: str
    source_url: str
    publication_date: Optional[str]
    similarity_score: float
    citation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "crop": self.crop,
            "disease": self.disease,
            "disease_class": self.disease_class,
            "section_title": self.section_title,
            "category": self.category,
            "text": self.text,
            "organization": self.organization,
            "source_url": self.source_url,
            "similarity_score": round(self.similarity_score, 4),
            "citation": self.citation,
        }


@dataclass
class RetrievalResponse:
    """Represents the complete retrieval output, including status and citations."""

    query: str
    chunks: List[RetrievedChunk] = field(default_factory=list)
    status: str = "success"  # "success" or "information_unavailable"
    message: Optional[str] = None
    applied_crop_filter: Optional[str] = None
    applied_disease_filter: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "status": self.status,
            "message": self.message,
            "applied_crop_filter": self.applied_crop_filter,
            "applied_disease_filter": self.applied_disease_filter,
            "chunks_retrieved": len(self.chunks),
            "chunks": [c.to_dict() for c in self.chunks],
        }


def format_citation(meta: Dict[str, Any]) -> str:
    """Format an authoritative and traceable citation string for a retrieved passage."""
    doc_id = meta.get("doc_id", "DOC")
    title = meta.get("title", "Advisory")
    org = meta.get("organization", "KP Agriculture Extension")
    pub_date = meta.get("publication_date", "N/A")
    url = meta.get("source_url", "https://agrikp.gov.pk")
    return f"[{doc_id}] {title}. {org} ({pub_date}). Available at: {url}"


SUPPORTED_CROPS = {"apple", "maize", "corn", "potato"}
SUPPORTED_CROPS_UR = {"سیب", "مکئی", "آلو"}

CROP_CANONICAL_ALIASES: Dict[str, str] = {
    "apple": "Apple",
    "apples": "Apple",
    "سیب": "Apple",
    "maize": "Maize",
    "corn": "Maize",
    "corn_(maize)": "Maize",
    "corn (maize)": "Maize",
    "مکئی": "Maize",
    "potato": "Potato",
    "potatoes": "Potato",
    "آلو": "Potato",
}

COLOR_CONTEXT_WORDS = {
    "spot", "spots", "lesion", "lesions", "pustule", "pustules",
    "rust", "aecia", "color", "colour", "yellow", "bright", "reddish",
}

UNSUPPORTED_CROPS = {
    "wheat", "cotton", "sugarcane", "tobacco", "citrus", "orange",
    "lemon", "mango", "banana", "peach", "plum", "apricot",
    "tomato", "rice", "grape", "chilli", "pepper", "onion", "garlic"
}

UNSUPPORTED_CROPS_UR = {
    "گندم": "Wheat",
    "کپاس": "Cotton",
    "کماد": "Sugarcane",
    "گنا": "Sugarcane",
    "تمباکو": "Tobacco",
    "ترشاوہ": "Citrus",
    "سٹرس": "Citrus",
    "مالٹا": "Citrus",
    "لیموں": "Citrus",
    "آم": "Mango",
    "کیلا": "Banana",
    "آڑو": "Peach",
    "خوبانی": "Apricot",
    "ٹماٹر": "Tomato",
    "چاول": "Rice",
    "دھان": "Rice",
    "انگور": "Grape",
    "مرچ": "Chilli",
    "پیاز": "Onion",
    "لہسن": "Garlic",
}


def normalize_crop_name(crop_name: Optional[str]) -> Optional[str]:
    """Normalize crop aliases (e.g. 'Corn_(maize)', 'corn', 'مکئی') to canonical KB crop labels."""
    if not crop_name or not str(crop_name).strip():
        return None
    cleaned = str(crop_name).strip().lower()
    if cleaned in CROP_CANONICAL_ALIASES:
        return CROP_CANONICAL_ALIASES[cleaned]

    tokens = re.findall(r"[a-zA-Z]+", cleaned)
    matched_canonical = {CROP_CANONICAL_ALIASES[t] for t in tokens if t in CROP_CANONICAL_ALIASES}
    if len(matched_canonical) == 1:
        return next(iter(matched_canonical))

    return str(crop_name).strip()


def infer_crop_from_query(query: str) -> Optional[str]:
    """Infer a unique canonical supported crop from an English or Urdu query string.

    Returns the canonical crop name ('Apple', 'Maize', 'Potato') only if exactly one
    supported crop is explicitly named in the query; returns None otherwise.
    """
    if not query or not query.strip():
        return None

    matched: set[str] = set()
    words = re.findall(r"\b[a-zA-Z]+\b", query.lower())
    for word in words:
        if word in CROP_CANONICAL_ALIASES:
            matched.add(CROP_CANONICAL_ALIASES[word])

    for ur_term, canonical in (("سیب", "Apple"), ("مکئی", "Maize"), ("آلو", "Potato")):
        if ur_term in query:
            matched.add(canonical)

    if len(matched) == 1:
        return next(iter(matched))
    return None


def detect_out_of_scope_crop(query: str) -> Optional[str]:
    """Detect if a query explicitly targets an unsupported agricultural crop.

    Supports both English and Urdu crop designations. Flags unsupported crops
    even in mixed-crop questions, while disambiguating visual color descriptors
    such as 'yellow-orange spots' on apple leaves.

    Args:
        query: User query string in English or Urdu.

    Returns:
        Name of unsupported crop if detected, otherwise None.
    """
    words = re.findall(r"\b[a-zA-Z]+\b", query.lower())
    has_supported_en = any(c in words for c in CROP_CANONICAL_ALIASES if c.isascii())
    has_supported_ur = any(c in query for c in SUPPORTED_CROPS_UR)

    # 1. Check English crop words (always reject unambiguous unsupported crops)
    for word in words:
        if word in UNSUPPORTED_CROPS:
            if (
                word == "orange"
                and (has_supported_en or has_supported_ur)
                and any(cw in words for cw in COLOR_CONTEXT_WORDS)
            ):
                continue
            return word.capitalize()

    # 2. Check Urdu crop words
    for ur_crop, en_crop in UNSUPPORTED_CROPS_UR.items():
        if ur_crop in query:
            return en_crop

    return None



class AgriculturalRetriever:
    """Knowledge retriever performing semantic vector search with provenance tracking."""

    def __init__(
        self,
        vector_store: Optional[FAISSVectorStore] = None,
        embedder: Optional[AgriculturalEmbedder] = None,
        min_similarity_threshold: float = 0.45,
    ):
        """Initialize retriever. Loads vector store and embedder if not supplied.

        Args:
            vector_store: Instantiated FAISSVectorStore.
            embedder: Instantiated AgriculturalEmbedder.
            min_similarity_threshold: Minimum cosine similarity score required for relevant results.
        """
        self.embedder = embedder or AgriculturalEmbedder()
        self.vector_store = vector_store or FAISSVectorStore.load()
        self.min_similarity_threshold = min_similarity_threshold

    def retrieve(
        self,
        query: str,
        top_k: int = config.RAG_TOP_K_CHUNKS,
        filter_crop: Optional[str] = None,
        filter_disease_class: Optional[str] = None,
    ) -> RetrievalResponse:
        """Retrieve the top-k most relevant agricultural passages for a given query.

        Args:
            query: User or diagnostic query string.
            top_k: Number of passages to retrieve (default: 3).
            filter_crop: Optional crop constraint ('Apple', 'Corn_(maize)', 'Potato').
            filter_disease_class: Optional disease class constraint.

        Returns:
            RetrievalResponse with retrieved chunks, citations, and status.
        """
        if not query or not query.strip():
            return RetrievalResponse(
                query=query,
                status="information_unavailable",
                message="Query string is empty.",
            )

        # 0. Check out-of-scope crop guardrail
        unsupported_crop = detect_out_of_scope_crop(query)
        if unsupported_crop:
            logger.info(
                f"Query '{query}' asks about unsupported crop '{unsupported_crop}'. "
                "Triggering information_unavailable guardrail."
            )
            return RetrievalResponse(
                query=query,
                chunks=[],
                status="information_unavailable",
                message=(
                    f"The requested agricultural guidance for '{unsupported_crop}' is outside the "
                    "curated knowledge base of KP Smart Crop Doctor (which supports Apple, Maize, and Potato). "
                    "To prevent unsupported field practices, please consult your local KP Agriculture "
                    "Extension Officer or certified agronomist."
                ),
                applied_crop_filter=filter_crop,
                applied_disease_filter=filter_disease_class,
            )

        # Resolve canonical crop constraint: explicit filter takes precedence,
        # otherwise infer a unique supported crop mentioned in the query.
        effective_crop = normalize_crop_name(filter_crop) or infer_crop_from_query(query)

        # 1. Embed query
        query_vec = self.embedder.embed_query(query)

        # 2. Hard metadata pre-filtering BEFORE FAISS top-k ranking
        allowed_indices: Optional[List[int]] = None
        if effective_crop or filter_disease_class:
            allowed_indices = []
            for idx, meta in enumerate(self.vector_store.chunks_metadata):
                if effective_crop:
                    if normalize_crop_name(meta.get("crop")) != effective_crop:
                        continue
                if filter_disease_class:
                    if meta.get("disease_class") != filter_disease_class:
                        continue
                allowed_indices.append(idx)

        filtered_results = self.vector_store.search(
            query_vec,
            top_k=top_k,
            allowed_indices=allowed_indices,
        )

        # 3. Check confidence threshold guardrail
        if not filtered_results or filtered_results[0][1] < self.min_similarity_threshold:
            logger.warning(
                f"Query '{query}' produced low top similarity "
                f"({filtered_results[0][1] if filtered_results else 0.0:.3f} < {self.min_similarity_threshold}). "
                "Triggering information_unavailable guardrail."
            )
            return RetrievalResponse(
                query=query,
                chunks=[],
                status="information_unavailable",
                message=(
                    "The requested agricultural guidance or specific treatment/dosage recommendation "
                    "is not verified in the curated KP agricultural extension knowledge base. "
                    "To prevent hazardous crop management, please consult your local KP Agriculture Extension "
                    "Officer or certified agronomist."
                ),
                applied_crop_filter=effective_crop,
                applied_disease_filter=filter_disease_class,
            )

        # 4. Format retrieved chunks with citations
        retrieved_chunks = []
        for meta, score in filtered_results:
            citation_str = format_citation(meta)
            chunk = RetrievedChunk(
                chunk_id=meta["chunk_id"],
                doc_id=meta["doc_id"],
                title=meta["title"],
                crop=meta["crop"],
                disease=meta["disease"],
                disease_class=meta["disease_class"],
                section_title=meta.get("section_title", "General"),
                category=meta.get("category", "general_guidance"),
                text=meta["text"],
                organization=meta.get("organization", "KP Agriculture Extension"),
                author=meta.get("author", "KP Agronomists"),
                source_url=meta.get("source_url", "https://agrikp.gov.pk"),
                publication_date=meta.get("publication_date"),
                similarity_score=score,
                citation=citation_str,
            )
            retrieved_chunks.append(chunk)

        return RetrievalResponse(
            query=query,
            chunks=retrieved_chunks,
            status="success",
            applied_crop_filter=effective_crop,
            applied_disease_filter=filter_disease_class,
        )
