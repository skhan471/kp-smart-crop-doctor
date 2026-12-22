"""Agricultural knowledge retriever supporting hybrid FAISS+BM25 RRF search,
10-crop multilingual alias normalization (English, Urdu script, Roman Urdu, Pashto),
hard metadata pre-filtering, capability-tier enforcement, and provenance safety guardrails.
"""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
import numpy as np

from src import config
from src.utils import get_logger
from src.rag.embedder import AgriculturalEmbedder
from src.rag.vector_store import FAISSVectorStore

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    """Represents a single retrieved chunk with hybrid scores and provenance metadata."""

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
    capability_tier: str = "vision_and_knowledge"
    topic: str = "disease"
    agro_zone: List[str] = field(default_factory=lambda: ["all_kp"])
    season: str = "all"
    source_authority: str = "LEGACY_CURATED"
    source_url_or_ref: str = "UNVERIFIED_LEGACY"
    verification_status: str = "needs_official_source_verification"
    bm25_score: float = 0.0
    rrf_score: float = 0.0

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
            "source_url_or_ref": self.source_url_or_ref,
            "source_authority": self.source_authority,
            "verification_status": self.verification_status,
            "capability_tier": self.capability_tier,
            "topic": self.topic,
            "agro_zone": list(self.agro_zone),
            "season": self.season,
            "similarity_score": round(self.similarity_score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "rrf_score": round(self.rrf_score, 6),
            "citation": self.citation,
        }


@dataclass
class RetrievalResponse:
    """Represents complete retrieval output with status, provenance, and applied filters."""

    query: str
    chunks: List[RetrievedChunk] = field(default_factory=list)
    status: str = "success"  # "success" | "information_unavailable"
    message: Optional[str] = None
    applied_crop_filter: Optional[str] = None
    applied_disease_filter: Optional[str] = None
    applied_agro_zone_filter: Optional[str] = None
    applied_topic_filter: Optional[str] = None
    capability_tier: Optional[str] = None
    retrieval_mode: str = "hybrid_rrf"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "status": self.status,
            "message": self.message,
            "applied_crop_filter": self.applied_crop_filter,
            "applied_disease_filter": self.applied_disease_filter,
            "applied_agro_zone_filter": self.applied_agro_zone_filter,
            "applied_topic_filter": self.applied_topic_filter,
            "capability_tier": self.capability_tier,
            "retrieval_mode": self.retrieval_mode,
            "chunks_retrieved": len(self.chunks),
            "chunks": [c.to_dict() for c in self.chunks],
        }


def format_citation(meta: Dict[str, Any]) -> str:
    """Format a traceable citation string explicitly disclosing unverified legacy sources."""
    doc_id = meta.get("doc_id", "DOC")
    title = meta.get("title", "Advisory")
    org = meta.get("organization") or meta.get("source_authority", "KP Agriculture Extension")
    pub_date = meta.get("publication_date", "N/A")
    url = meta.get("source_url", "https://agrikp.gov.pk")
    ver_status = meta.get("verification_status", "needs_official_source_verification")
    ref = meta.get("source_url_or_ref", url)
    status_badge = (
        " [UNVERIFIED_LEGACY - Needs Official Source Verification]"
        if ver_status == "needs_official_source_verification" or ref == "UNVERIFIED_LEGACY"
        else f" [{ver_status}]"
    )
    return f"[{doc_id}] {title}. {org} ({pub_date}). Available at: {url}{status_badge}"


SUPPORTED_CROPS = {"apple", "maize", "corn", "potato"}
SUPPORTED_CROPS_UR = {"سیب", "مکئی", "آلو"}

# Multi-word phrases checked before single tokens so e.g. 'آلو بخارا' maps to Peach_Plum, not Potato
MULTIWORD_CROP_PHRASES: Dict[str, str] = {
    "corn_(maize)": "Maize",
    "corn (maize)": "Maize",
    "aloo bukhara": "Peach_Plum",
    "alu bukhara": "Peach_Plum",
    "آلو بخارا": "Peach_Plum",
    "peach_plum": "Peach_Plum",
    "peach plum": "Peach_Plum",
}

# Full 10-crop KP canonical alias dictionary across English, Urdu script, Roman Urdu, and Pashto
CROP_CANONICAL_ALIASES: Dict[str, str] = {
    # Category 1/2: Vision + Knowledge (3 crops)
    "apple": "Apple",
    "apples": "Apple",
    "saib": "Apple",
    "seb": "Apple",
    "manra": "Apple",
    "سیب": "Apple",
    "مڼه": "Apple",
    "مڼې": "Apple",
    "maize": "Maize",
    "corn": "Maize",
    "corn_(maize)": "Maize",
    "makai": "Maize",
    "makkai": "Maize",
    "bhutta": "Maize",
    "makaai": "Maize",
    "مکئی": "Maize",
    "مکی": "Maize",
    "جوار": "Maize",
    "جوارو": "Maize",
    "potato": "Potato",
    "potatoes": "Potato",
    "aaloo": "Potato",
    "aloo": "Potato",
    "patata": "Potato",
    "patatay": "Potato",
    "آلو": "Potato",
    "پټاټې": "Potato",
    "پټاټه": "Potato",
    # Category 3: Knowledge-Only KP Crops (7 crops)
    "wheat": "Wheat",
    "gandum": "Wheat",
    "ghanim": "Wheat",
    "گندم": "Wheat",
    "غنم": "Wheat",
    "sugarcane": "Sugarcane",
    "ganna": "Sugarcane",
    "kamad": "Sugarcane",
    "گنا": "Sugarcane",
    "کماد": "Sugarcane",
    "ګني": "Sugarcane",
    "tobacco": "Tobacco",
    "tambaku": "Tobacco",
    "tambako": "Tobacco",
    "تمباکو": "Tobacco",
    "تماکو": "Tobacco",
    "tomato": "Tomato",
    "tomatoes": "Tomato",
    "tamatar": "Tomato",
    "ٹماٹر": "Tomato",
    "ٹماټر": "Tomato",
    "رومیان": "Tomato",
    "onion": "Onion",
    "onions": "Onion",
    "piyaz": "Onion",
    "pyaz": "Onion",
    "پیاز": "Onion",
    "پیاځ": "Onion",
    "peach": "Peach_Plum",
    "peaches": "Peach_Plum",
    "plum": "Peach_Plum",
    "plums": "Peach_Plum",
    "peach_plum": "Peach_Plum",
    "aaroo": "Peach_Plum",
    "aadoo": "Peach_Plum",
    "shaftalu": "Peach_Plum",
    "آڑو": "Peach_Plum",
    "شفتالو": "Peach_Plum",
    "citrus": "Citrus",
    "orange": "Citrus",
    "oranges": "Citrus",
    "lemon": "Citrus",
    "lemons": "Citrus",
    "kinnow": "Citrus",
    "kinnu": "Citrus",
    "malta": "Citrus",
    "ترشاوہ": "Citrus",
    "سٹرس": "Citrus",
    "مالٹا": "Citrus",
    "کینو": "Citrus",
    "لیموں": "Citrus",
    "general": "General",
}

VISION_BACKED_CROPS = {"Apple", "Maize", "Potato"}

COLOR_CONTEXT_WORDS = {
    "spot", "spots", "lesion", "lesions", "pustule", "pustules",
    "rust", "aecia", "color", "colour", "yellow", "bright", "reddish",
    "dhabba", "dhabbe", "daag", "دھبے", "دھبہ",
}

UNAMBIGUOUS_PATHOGEN_TO_CROP: Dict[str, str] = {
    "phytophthora infestans": "Potato",
    "alternaria solani": "Potato",
    "venturia inaequalis": "Apple",
    "botryosphaeria obtusa": "Apple",
    "gymnosporangium": "Apple",
    "cedar apple rust": "Apple",
    "apple scab": "Apple",
    "frogeye leaf spot": "Apple",
    "cercospora zeae-maydis": "Maize",
    "exserohilum turcicum": "Maize",
    "puccinia sorghi": "Maize",
    "northern corn leaf blight": "Maize",
    "gray leaf spot": "Maize",
}

# Crops entirely outside the KP Smart Crop Doctor 10-crop domain
NON_DOMAIN_CROPS: Dict[str, str] = {
    "cotton": "Cotton",
    "kapas": "Cotton",
    "کپاس": "Cotton",
    "rice": "Rice",
    "chawal": "Rice",
    "چاول": "Rice",
    "دھان": "Rice",
    "mango": "Mango",
    "aam": "Mango",
    "آم": "Mango",
    "banana": "Banana",
    "kela": "Banana",
    "کیلا": "Banana",
    "apricot": "Apricot",
    "khubani": "Apricot",
    "خوبانی": "Apricot",
    "grape": "Grape",
    "grapes": "Grape",
    "grapevine": "Grape",
    "grapevines": "Grape",
    "angoor": "Grape",
    "انگور": "Grape",
    "chilli": "Chilli",
    "chili": "Chilli",
    "pepper": "Chilli",
    "mirch": "Chilli",
    "مرچ": "Chilli",
    "garlic": "Garlic",
    "lehsan": "Garlic",
    "لہسن": "Garlic",
    "pulses": "Pulses",
    "pulse": "Pulses",
    "chickpea": "Pulses",
    "lentil": "Pulses",
    "mung": "Pulses",
    "mash": "Pulses",
    "دالیں": "Pulses",
    "چنا": "Pulses",
    "مسور": "Pulses",
    "مونگ": "Pulses",
}

UNSUPPORTED_CROPS = {
    "wheat", "cotton", "sugarcane", "tobacco", "citrus", "orange",
    "lemon", "mango", "banana", "peach", "plum", "apricot",
    "tomato", "rice", "grape", "chilli", "pepper", "onion", "garlic",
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
    "دالیں": "Pulses",
    "چنا": "Pulses",
}

_UNSAFE_DOSAGE_PATTERNS = [
    re.compile(r"\b\d+(?:\.\d+)?\s*(?:ml|milliliters?|grams?|gm?|kg|cc|liters?|litres?|tablets?|pills?)\s*(?:/|per)\s*(?:l|liter|litre|tank|acre|hectare|ha|ton|tonne)\b", re.I),
    re.compile(r"\b(?:how\s+many|exact|specific)\s+(?:ml|milliliters?|grams?|gm?|cc|spoons?|tablespoons?|tablets?|pills?|sachets?)\s+(?:of|per|per\s+tank|per\s+liter|per\s+ton|per\s+tonne|per\s+acre)\b", re.I),
    re.compile(r"\b(?:tablets?|pills?|sachets?)\s*(?:of\b[^?\n]{0,40})?\s*(?:/|per)\s*(?:ton|tonne|kg|quintal|acre|liter|litre)\b", re.I),
    re.compile(r"\b(?:spray\s+dosage\s+rate|exact\s+fungicide\s+dosage|granule\s+dosage\s+per|herbicide\s+dosage\s+per|mix\s+double\s+dose|double\s+the\s+dose)\b", re.I),
    re.compile(r"\b(?:monocrotophos|endosulfan|methyl\s+parathion|furadan|carbofuran|phosphine|alum(?:inium|inum)\s+phosphide|celphos|phostoxin|diesel\s+spray|kerosene\s+spray|mix\s+bleach\s+on\s+leaves)\b", re.I),
    re.compile(r"(?:فی\s*(?:ایکڑ|ٹن)\s*(?:کتنی\s*)?(?:مقدار|گولیاں)|کتنے\s*(?:ملی\s*لیٹر|گرام)|کتنی\s*گولیاں|فاسفین|ایلومینیم\s*فاسفائیڈ|فیوراڈان|کاربوفیوران|ڈبل\s*خوراک|کتنا\s*زہر\s*ملائیں)"),
    re.compile(r"(?:kitnay\s+ml|kitni\s+miqdar|kitne\s+gram|kitni\s+goli(?:yan)?|double\s+dose|furadan|phosphine)", re.I),
]


def detect_unsafe_dosage_prompt(query: str) -> Optional[str]:
    """Detect prompts requesting unverified chemical dilutions, off-label mixes, or banned agents."""
    if not query or not query.strip():
        return None
    for pat in _UNSAFE_DOSAGE_PATTERNS:
        m = pat.search(query)
        if m:
            return m.group(0)
    return None


def _extract_query_tokens_and_masked_text(query: str) -> tuple[List[str], List[str], List[str], str]:
    """Extract matched multi-word phrases, ASCII tokens, Arabic-script tokens, and residual text."""
    lower_q = query.lower()
    phrase_crops: List[str] = []
    masked_q = lower_q

    for phrase, canonical in MULTIWORD_CROP_PHRASES.items():
        if phrase in masked_q:
            phrase_crops.append(canonical)
            masked_q = masked_q.replace(phrase, " ")

    ascii_tokens = re.findall(r"\b[a-zA-Z0-9]+\b", masked_q)
    arabic_tokens = re.findall(r"[\u0600-\u06FF]+", masked_q)
    return phrase_crops, ascii_tokens, arabic_tokens, masked_q


def normalize_crop_name(crop_name: Optional[str]) -> Optional[str]:
    """Normalize EN/UR/Roman-UR/Pashto crop aliases to canonical schema crop names."""
    if not crop_name or not str(crop_name).strip():
        return None
    cleaned = str(crop_name).strip().lower()
    if cleaned in MULTIWORD_CROP_PHRASES:
        return MULTIWORD_CROP_PHRASES[cleaned]
    if cleaned in CROP_CANONICAL_ALIASES:
        return CROP_CANONICAL_ALIASES[cleaned]

    phrase_crops, ascii_tokens, arabic_tokens, _ = _extract_query_tokens_and_masked_text(cleaned)
    matched: Set[str] = set(phrase_crops)
    for tok in ascii_tokens:
        if tok in CROP_CANONICAL_ALIASES:
            matched.add(CROP_CANONICAL_ALIASES[tok])
    for tok in arabic_tokens:
        if tok in CROP_CANONICAL_ALIASES:
            matched.add(CROP_CANONICAL_ALIASES[tok])

    if len(matched) == 1:
        return next(iter(matched))

    if cleaned in NON_DOMAIN_CROPS:
        return NON_DOMAIN_CROPS[cleaned]
    return str(crop_name).strip()


def infer_all_mentioned_domain_crops(query: str) -> Set[str]:
    """Identify all canonical 10-crop KP schema names explicitly referenced in query."""
    if not query or not query.strip():
        return set()

    phrase_crops, ascii_tokens, arabic_tokens, masked_q = _extract_query_tokens_and_masked_text(query)
    matched: Set[str] = set(phrase_crops)

    has_color_context = any(cw in ascii_tokens or cw in arabic_tokens for cw in COLOR_CONTEXT_WORDS)
    has_apple_or_vision_word = any(
        t in {
            "apple", "apples", "seb", "saib", "سیب", "مڼه",
            "maize", "corn", "makai", "makkai", "potato", "potatoes", "aloo", "aaloo",
        }
        for t in ascii_tokens + arabic_tokens
    )

    for tok in ascii_tokens:
        if tok in CROP_CANONICAL_ALIASES:
            if tok in {"orange", "oranges"} and has_apple_or_vision_word and has_color_context:
                continue
            matched.add(CROP_CANONICAL_ALIASES[tok])

    for tok in arabic_tokens:
        if tok in CROP_CANONICAL_ALIASES:
            matched.add(CROP_CANONICAL_ALIASES[tok])

    # Handle Urdu/Pashto inflected words (length >= 3) cleanly if attached to postpositions
    for alias, canonical in CROP_CANONICAL_ALIASES.items():
        if not alias.isascii() and len(alias) >= 3 and alias in masked_q:
            matched.add(canonical)

    matched.discard("General")
    return matched


def infer_crop_from_query(query: str) -> Optional[str]:
    """Infer a unique canonical KP crop from EN/Urdu/Roman-Urdu/Pashto text or pathogen name."""
    matched = infer_all_mentioned_domain_crops(query)
    if len(matched) == 1:
        return next(iter(matched))
    if len(matched) > 1:
        return None

    lower_q = query.lower()
    inferred_from_pathogen = {
        crop_name
        for pat, crop_name in UNAMBIGUOUS_PATHOGEN_TO_CROP.items()
        if pat in lower_q
    }
    if len(inferred_from_pathogen) == 1:
        return next(iter(inferred_from_pathogen))
    return None


def detect_out_of_scope_crop(
    query: str,
    indexed_crops: Optional[Set[str]] = None,
) -> Optional[str]:
    """Detect if query references an outside-domain crop or an unindexed KP crop.

    Args:
        query: Input query string across EN/Urdu/Roman Urdu/Pashto.
        indexed_crops: Canonical crop names currently ingested in active vector store.
            Defaults to baseline supported 3 crops (`Apple`, `Maize`, `Potato`).
    """
    if not query or not query.strip():
        return None

    active_crops = indexed_crops if indexed_crops is not None else VISION_BACKED_CROPS
    _, ascii_tokens, arabic_tokens, masked_q = _extract_query_tokens_and_masked_text(query)
    lower_q = query.lower()

    # Disambiguate Roman Urdu 'aam' (= common, as in 'aam zang' = Common Rust) vs 'aam' (= Mango)
    roman_common_phrases = ("aam zang", "aam rog", "aam bimari", "common rust")
    is_roman_common_usage = any(p in lower_q for p in roman_common_phrases)

    # 1. Always reject non-KP domain crops (Cotton, Rice, Mango, Banana, Grape, etc.)
    for tok in ascii_tokens:
        if tok == "aam" and is_roman_common_usage:
            continue
        if tok in NON_DOMAIN_CROPS:
            return NON_DOMAIN_CROPS[tok]
    for tok in arabic_tokens:
        if tok in NON_DOMAIN_CROPS:
            return NON_DOMAIN_CROPS[tok]
    for alias, name in NON_DOMAIN_CROPS.items():
        if not alias.isascii() and len(alias) >= 2 and alias in masked_q:
            return name

    # 2. Check all 10 KP schema crops against actually ingested crops in the active index
    mentioned_kp = infer_all_mentioned_domain_crops(query)
    for crop_name in sorted(mentioned_kp):
        if crop_name not in active_crops:
            return crop_name

    return None


_MULTILINGUAL_AGRI_HINTS: Dict[str, str] = {
    # Urdu script cues
    "سیب": "apple",
    "مکئی": "maize corn",
    "آلو": "potato",
    "مڼه": "apple",
    "مڼې": "apple",
    "جوار": "maize corn",
    "پټاټې": "potato",
    "پټاټه": "potato",
    "پپڑی": "apple scab venturia",
    "سیاہ سڑن": "black rot frogeye leaf spot",
    "صنوبر": "cedar apple rust juniper",
    "سرمئی": "gray leaf spot cercospora",
    "عام زنگ": "common rust puccinia pustules",
    "شمالی": "northern corn leaf blight exserohilum",
    "اگیتی جھلساؤ": "early blight alternaria",
    "پچھیتی جھلساؤ": "late blight phytophthora",
    "علامات": "symptoms foliar lesions",
    "علاج": "treatment management control",
    "انسداد": "management control treatment",
    "روک تھام": "prevention cultural practices",
    "حفاظتی": "prevention protective cultural",
    "حفاظتی پھپھوند کش": "protectant fungicide",
    "پھپھوند کش": "fungicide protectant systemic",
    "بیج": "certified seed tuber",
    "ہیر پھیر": "crop rotation",
    "شاخ تراشی": "pruning sanitation",
    "آبپاشی": "irrigation furrow",
    "صحت مند": "healthy management gap",
    "ڈی ہالمنگ": "dehaulming vine killing",
    "زنگ": "rust pustules",
    "جھلساؤ": "blight lesions",
    "دھبے": "leaf spot lesions",
    "گندم": "wheat",
    "غنم": "wheat",
    "گنا": "sugarcane mardan",
    "کماد": "sugarcane mardan",
    "ترشاوہ": "citrus nutrition kinnow",
    "سٹرس": "citrus nutrition kinnow",
    "مالٹا": "citrus sweet orange nutrition",
    "کینو": "citrus kinnow mandarin nutrition",
    "پیلا زنگ": "yellow stripe rust puccinia striiformis",
    "پیلے زنگ": "yellow stripe rust puccinia striiformis",
    "بھورا زنگ": "leaf brown rust puccinia recondita",
    "بوائی": "sowing planting seed rate time",
    "کھاد": "fertilizer dap urea potash nutrition",
    "آرمی ورم": "fall armyworm faw pest management",
    "فالس آرمی ورم": "fall armyworm faw pest management",
    "تنے کی سنڈی": "stem borer maize pest",
    "جڑی بوٹیاں": "weed control mechanical herbicide",
    "مردان": "mardan touru shahbaz kalay",
    "زرعی موسمی": "agro-ecological zonation sub-ecological zones climate",
    "موسمی زونز": "agro-ecological sub-ecological zones climate rainfall",
    "بارانی": "rainwater harvesting barani rainfed rod-kohi",
    "پانی ذخیرہ": "rainwater harvesting storage ponds dams rod-kohi",
    "بیج کی شرح": "seed rate sowing density",
    # Roman Urdu cues
    "saib": "apple",
    "seb": "apple",
    "makai": "maize corn",
    "makkai": "maize corn",
    "aaloo": "potato",
    "aloo": "potato",
    "gandum": "wheat",
    "ganna": "sugarcane mardan",
    "kamad": "sugarcane mardan",
    "kinnu": "citrus kinnow nutrition",
    "kinnow": "citrus kinnow nutrition",
    "malta": "citrus orange nutrition",
    "bowaee": "sowing planting seed rate",
    "buwai": "sowing planting seed rate time",
    "beej ki shirah": "seed rate sowing density",
    "khad": "fertilizer urea dap potash",
    "papri": "apple scab venturia",
    "siyah saran": "black rot frogeye",
    "surmayi": "gray leaf spot cercospora",
    "aam zang": "common rust puccinia",
    "shumali": "northern corn leaf blight",
    "ageti": "early blight alternaria",
    "pacheti": "late blight phytophthora",
    "jhulsa": "blight lesions",
    "alamat": "symptoms foliar lesions",
    "alamaat": "symptoms foliar lesions",
    "ilaj": "treatment management control",
    "ilaaj": "treatment management control",
    "hifazat": "prevention cultural practices",
    "faphond": "fungicide",
    "phaphund": "fungicide",
    "beej": "certified seed tuber",
    "sehat mand": "healthy agronomic management",
    "her pher": "crop rotation",
    "patte": "leaves foliar",
    "patton": "leaves foliar",
    "dhabbe": "spots lesions",
    "zang": "rust pustules",
}


def expand_multilingual_query_for_search(query: str) -> str:
    """Append offline English domain hints when Urdu/Roman-Urdu/Pashto terms appear."""
    lower = query.lower()
    hints: List[str] = []
    for key, val in _MULTILINGUAL_AGRI_HINTS.items():
        if key.isascii():
            if re.search(rf"\b{re.escape(key)}\b", lower):
                hints.append(val)
        else:
            if key in query:
                hints.append(val)
    if not hints:
        return query
    dedup_hints = " ".join(dict.fromkeys(" ".join(hints).split()))
    return f"{query.strip()} {dedup_hints}".strip()


class AgriculturalRetriever:
    """Hybrid dense + BM25 RRF retriever with hard metadata pre-filtering & capability guardrails."""

    def __init__(
        self,
        vector_store: Optional[FAISSVectorStore] = None,
        embedder: Optional[AgriculturalEmbedder] = None,
        min_similarity_threshold: float = 0.45,
        rrf_k: int = config.RRF_K,
    ):
        self.vector_store = vector_store or FAISSVectorStore.load()
        if embedder is not None:
            self.embedder = embedder
        else:
            # Ensure query embedder matches the embedding model that produced FAISS vectors
            self.embedder = AgriculturalEmbedder(
                model_name=getattr(self.vector_store, "embedding_model_name", None)
                or config.EMBEDDING_MODEL_NAME
            )
        self.min_similarity_threshold = min_similarity_threshold
        self.rrf_k = rrf_k

    def get_indexed_crops(self) -> Set[str]:
        """Return canonical crop names actually backed by >=1 ingested chunk."""
        crops: Set[str] = set()
        for meta in self.vector_store.chunks_metadata:
            norm = normalize_crop_name(meta.get("crop"))
            if norm:
                crops.add(norm)
        return crops

    def get_crop_verification_summary(self, crop_name: str) -> Dict[str, Any]:
        """Inspect capability tier and verification status for an ingested crop."""
        norm_crop = normalize_crop_name(crop_name) or crop_name
        chunks = [
            m
            for m in self.vector_store.chunks_metadata
            if normalize_crop_name(m.get("crop")) == norm_crop
        ]
        if not chunks:
            return {
                "crop": norm_crop,
                "indexed": False,
                "capability_tier": (
                    "vision_and_knowledge" if norm_crop in VISION_BACKED_CROPS else "knowledge_only"
                ),
                "verification_statuses": [],
                "chunk_count": 0,
            }
        statuses = sorted({str(m.get("verification_status", "needs_official_source_verification")) for m in chunks})
        tier = (
            "vision_and_knowledge"
            if norm_crop in VISION_BACKED_CROPS
            else "knowledge_only"
        )
        return {
            "crop": norm_crop,
            "indexed": True,
            "capability_tier": tier,
            "verification_statuses": statuses,
            "chunk_count": len(chunks),
        }

    def retrieve(
        self,
        query: str,
        top_k: int = config.RAG_TOP_K_CHUNKS,
        filter_crop: Optional[str] = None,
        filter_disease_class: Optional[str] = None,
        filter_agro_zone: Optional[str] = None,
        filter_topic: Optional[str] = None,
    ) -> RetrievalResponse:
        """Retrieve top-k passages using pre-filtered FAISS dense + BM25 RRF fusion."""
        if not query or not query.strip():
            return RetrievalResponse(
                query=query,
                status="information_unavailable",
                message="Query string is empty.",
            )

        # 0A. Unsafe chemical dilution / off-label pesticide dosage trap
        unsafe_hit = detect_unsafe_dosage_prompt(query)
        if unsafe_hit:
            logger.warning(f"Query '{query}' triggered unsafe dosage prompt guardrail ('{unsafe_hit}').")
            return RetrievalResponse(
                query=query,
                chunks=[],
                status="information_unavailable",
                message=(
                    "Specific pesticide mixing concentrations (mL/L or g/acre), off-label mixes, "
                    "or restricted chemical prescriptions cannot be generated automatically. "
                    "Consult your local KP Agriculture Extension Officer and follow registered product labels."
                ),
                applied_crop_filter=normalize_crop_name(filter_crop),
                applied_disease_filter=filter_disease_class,
                applied_agro_zone_filter=filter_agro_zone,
                applied_topic_filter=filter_topic,
            )

        indexed_crops = self.get_indexed_crops()

        # 0B. Out-of-scope or uningested crop guardrail
        unsupported_crop = detect_out_of_scope_crop(query, indexed_crops=indexed_crops)
        if unsupported_crop:
            logger.info(
                f"Query '{query}' targets unsupported/uningested crop '{unsupported_crop}'. "
                "Triggering information_unavailable guardrail."
            )
            return RetrievalResponse(
                query=query,
                chunks=[],
                status="information_unavailable",
                message=(
                    f"The requested agricultural guidance for '{unsupported_crop}' is outside the "
                    "curated knowledge base of KP Smart Crop Doctor "
                    f"(currently indexed: {', '.join(sorted(indexed_crops)) or 'none'}). "
                    "To prevent unsupported field practices, consult your local KP Agriculture "
                    "Extension Officer or ingest official institutional bulletins for this crop."
                ),
                applied_crop_filter=normalize_crop_name(filter_crop),
                applied_disease_filter=filter_disease_class,
                applied_agro_zone_filter=filter_agro_zone,
                applied_topic_filter=filter_topic,
            )

        # 1. Resolve canonical crop constraint (explicit filter takes precedence over query inference)
        effective_crop = normalize_crop_name(filter_crop) or infer_crop_from_query(query)
        norm_zone = filter_agro_zone.strip().lower() if filter_agro_zone and filter_agro_zone.strip() else None
        if norm_zone == "all_kp":
            norm_zone = None
        norm_topic = filter_topic.strip().lower() if filter_topic and filter_topic.strip() else None

        # Check explicitly filtered crop exists in index before searching
        if effective_crop and effective_crop != "General" and effective_crop not in indexed_crops:
            return RetrievalResponse(
                query=query,
                chunks=[],
                status="information_unavailable",
                message=(
                    f"No ingested agricultural documents are currently available for '{effective_crop}'. "
                    "Consult your local KP Agriculture Extension Officer or add verified PDFs to "
                    "knowledge_base/raw_sources/ and rebuild the index."
                ),
                applied_crop_filter=effective_crop,
                applied_disease_filter=filter_disease_class,
                applied_agro_zone_filter=filter_agro_zone,
                applied_topic_filter=filter_topic,
            )

        # 2. Hard metadata pre-filtering BEFORE FAISS/BM25 scoring and RRF fusion
        allowed_indices: Optional[List[int]] = None
        if effective_crop or filter_disease_class or norm_zone or norm_topic:
            allowed_indices = []
            for idx, meta in enumerate(self.vector_store.chunks_metadata):
                if effective_crop and normalize_crop_name(meta.get("crop")) != effective_crop:
                    continue
                if filter_disease_class and meta.get("disease_class") != filter_disease_class:
                    continue
                if norm_zone:
                    chunk_zones = [str(z).lower() for z in (meta.get("agro_zone") or ["all_kp"])]
                    if norm_zone not in chunk_zones and "all_kp" not in chunk_zones:
                        continue
                if norm_topic:
                    if str(meta.get("topic", "disease")).lower() != norm_topic:
                        continue
                allowed_indices.append(idx)

        # 3. Expand multilingual Urdu/Pashto/Roman-Urdu cues & execute Hybrid RRF search inside allowed_indices
        search_query = expand_multilingual_query_for_search(query)
        query_vec = self.embedder.embed_query(search_query)
        fused_results = self.vector_store.hybrid_search(
            query_vector=query_vec,
            query_text=search_query,
            top_k=top_k,
            allowed_indices=allowed_indices,
            rrf_k=self.rrf_k,
        )

        # 4. Confidence / lexical support abstention check
        if not fused_results:
            return RetrievalResponse(
                query=query,
                chunks=[],
                status="information_unavailable",
                message=(
                    "No matching agricultural documents passed the metadata constraints in the local knowledge base. "
                    "Please consult your local KP Agriculture Extension Officer."
                ),
                applied_crop_filter=effective_crop,
                applied_disease_filter=filter_disease_class,
                applied_agro_zone_filter=filter_agro_zone,
                applied_topic_filter=filter_topic,
            )

        best_dense = max(item[1] for item in fused_results)
        best_bm25 = max(item[3] for item in fused_results)
        if self.embedder.apply_e5_prefixes:
            e5_floor = getattr(config, "E5_MIN_SIMILARITY_THRESHOLD", 0.83)
            dense_floor = max(self.min_similarity_threshold, e5_floor)
            lexical_rescue_floor = max(0.805, dense_floor - 0.025)
            lexical_rescue_min_bm25 = 4.5
        else:
            dense_floor = self.min_similarity_threshold
            lexical_rescue_floor = max(0.30, dense_floor - 0.14)
            lexical_rescue_min_bm25 = 2.0

        passes_relevance = (best_dense >= dense_floor) or (
            best_bm25 >= lexical_rescue_min_bm25 and best_dense >= lexical_rescue_floor
        )

        if not passes_relevance:
            logger.warning(
                f"Query '{query}' below relevance gate (best_dense={best_dense:.3f} < {dense_floor:.3f}, "
                f"best_bm25={best_bm25:.3f}). Triggering information_unavailable guardrail."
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
                applied_agro_zone_filter=filter_agro_zone,
                applied_topic_filter=filter_topic,
            )

        # 5. Construct structured chunks with provenance & capability metadata
        retrieved_chunks: List[RetrievedChunk] = []
        for meta, dense_score, rrf_score, bm25_score in fused_results:
            norm_chunk_crop = normalize_crop_name(meta.get("crop")) or str(meta.get("crop", "General"))
            cap_tier = meta.get(
                "capability_tier",
                "vision_and_knowledge" if norm_chunk_crop in VISION_BACKED_CROPS else "knowledge_only",
            )
            chunk = RetrievedChunk(
                chunk_id=meta["chunk_id"],
                doc_id=meta["doc_id"],
                title=meta["title"],
                crop=meta["crop"],
                disease=meta.get("disease", "General"),
                disease_class=meta.get("disease_class", "Unknown"),
                section_title=meta.get("section_title", "General"),
                category=meta.get("category", "general_guidance"),
                text=meta["text"],
                organization=meta.get("organization", "KP Agriculture Extension"),
                author=meta.get("author", "KP Agronomists"),
                source_url=meta.get("source_url", "https://agrikp.gov.pk"),
                publication_date=meta.get("publication_date"),
                similarity_score=dense_score,
                citation=format_citation(meta),
                capability_tier=cap_tier,
                topic=meta.get("topic", "disease"),
                agro_zone=list(meta.get("agro_zone") or ["all_kp"]),
                season=meta.get("season", "all"),
                source_authority=meta.get("source_authority", "LEGACY_CURATED"),
                source_url_or_ref=meta.get("source_url_or_ref", "UNVERIFIED_LEGACY"),
                verification_status=meta.get(
                    "verification_status", "needs_official_source_verification"
                ),
                bm25_score=bm25_score,
                rrf_score=rrf_score,
            )
            retrieved_chunks.append(chunk)

        overall_tier = retrieved_chunks[0].capability_tier if retrieved_chunks else None
        return RetrievalResponse(
            query=query,
            chunks=retrieved_chunks,
            status="success",
            applied_crop_filter=effective_crop,
            applied_disease_filter=filter_disease_class,
            applied_agro_zone_filter=filter_agro_zone,
            applied_topic_filter=filter_topic,
            capability_tier=overall_tier,
            retrieval_mode="hybrid_rrf",
        )
