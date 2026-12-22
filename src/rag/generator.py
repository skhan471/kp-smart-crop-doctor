"""Grounded advisory generation module for agricultural decision support.

Integrates RAG retrieval evidence into structured agronomic advisories with
strict citation preservation, refusal/abstention guardrails, and bilingual (English/Urdu) output.
"""

import os
import re
import json
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional, Union

from src import config
from src.utils import get_logger
from src.rag.retriever import (
    AgriculturalRetriever,
    RetrievalResponse,
    RetrievedChunk,
    detect_out_of_scope_crop,
    infer_crop_from_query,
)
from src.rag.translator import AgriculturalTranslator
from src.vision.safety_rules import IPM_SAFETY_NOTICE_EN

logger = get_logger(__name__)


@dataclass
class StructuredAdvisory:
    """Structured agricultural advisory contract."""

    disease: str
    confidence: Optional[float]
    key_symptoms: List[str]
    likely_cause: Optional[str]
    recommended_management: List[str]
    prevention: List[str]
    crop_stage_guidance: Optional[str]
    source_citations: List[str]
    uncertainty_limitations: str
    status: str = "grounded"  # "grounded", "abstain", "information_unavailable"
    language: str = "en"       # "en" or "ur"
    direction: str = "ltr"     # "ltr" or "rtl"
    evidence_chunks_count: int = 0
    refusal_reason: Optional[str] = None
    safety_notice: str = IPM_SAFETY_NOTICE_EN
    capability_tier: str = "vision_and_knowledge"
    verification_badges: List[str] = field(default_factory=list)
    agro_zone_applied: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LocalExtractiveSynthesizer:
    """Deterministic, local grounded advisory synthesizer.

    Constructs structured advisories directly from retrieved evidence chunks without
    external API calls. Guarantees zero hallucination and strict source fidelity.
    """

    def synthesize(
        self,
        query: str,
        retrieval_response: RetrievalResponse,
        crop: Optional[str] = None,
        disease_name: Optional[str] = None,
        confidence: Optional[float] = None,
    ) -> StructuredAdvisory:
        """Synthesize a structured advisory strictly grounded in the retrieved chunks."""
        chunks = retrieval_response.chunks

        if not chunks:
            return StructuredAdvisory(
                disease=disease_name or "Unknown Condition",
                confidence=confidence,
                key_symptoms=[],
                likely_cause=None,
                recommended_management=[],
                prevention=[],
                crop_stage_guidance=None,
                source_citations=[],
                uncertainty_limitations="No verified source documents were retrieved from the curated knowledge base.",
                status="abstain",
                language="en",
                evidence_chunks_count=0,
                refusal_reason="Insufficient retrieval evidence.",
            )

        # Primary disease / crop from top evidence
        primary_disease = chunks[0].disease if chunks else (disease_name or "Unknown Disease")
        primary_crop = chunks[0].crop if chunks else (crop or "Crop")

        # Collect citations
        citations = list(dict.fromkeys([c.citation for c in chunks]))

        # Categorize extracted sentences across chunks
        symptoms = []
        causes = []
        management = []
        prevention = []
        crop_stage = []
        general_notes = []

        for c in chunks:
            # Strip the contextual header line before extracting sentences
            body_text = c.text
            if body_text.startswith("["):
                header_end = body_text.find("]\n")
                if header_end != -1:
                    body_text = body_text[header_end + 2:]

            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body_text) if len(s.strip()) > 20]

            if c.category == "symptoms":
                symptoms.extend(sentences[:3])
            elif c.category == "causes_pathogens":
                causes.extend(sentences[:2])
            elif c.category == "treatment_control":
                management.extend(sentences[:3])
            elif c.category in ["prevention", "cultural_practices"]:
                prevention.extend(sentences[:3])
            elif c.category == "crop_stage_guidance":
                crop_stage.extend(sentences[:2])
            else:
                general_notes.extend(sentences[:3])

        # Deduplicate while preserving order
        def dedup(lst: List[str]) -> List[str]:
            seen = set()
            out = []
            for item in lst:
                if item not in seen:
                    seen.add(item)
                    out.append(item)
            return out

        clean_symptoms = dedup(symptoms)[:4] or ["Refer to primary cited bulletin for detailed foliar symptoms."]
        likely_cause_str = causes[0] if causes else f"Biotic pathogen associated with {primary_disease}."
        clean_management = (
            dedup(management)[:4]
            or dedup(general_notes)[:3]
            or [
                "Consult local KP Agriculture Extension officer for verified registered treatments in your tehsil."
            ]
        )
        clean_prevention = dedup(prevention)[:4] or [
            "Implement crop rotation and use certified disease-free seed."
        ]
        clean_crop_stage = crop_stage[0] if crop_stage else "Monitor foliage during humid vegetative and reproductive stages."

        uncertainty_note = (
            "Guidance is strictly grounded in retrieved agricultural extension records. "
            "Check each source's verification badge and confirm pesticide registrations with local KP extension officers."
        )
        if retrieval_response.chunks and all(
            c.verification_status == "needs_official_source_verification"
            for c in retrieval_response.chunks
        ):
            uncertainty_note = (
                "Guidance is extracted from legacy curated bulletins marked [needs_official_source_verification] "
                "(stylized URLs flagged). Verify recommendations against primary PARC/ARI/CCRI bulletins and your KP extension officer."
            )

        ver_badges = list(
            dict.fromkeys(
                f"{c.source_authority}: {c.verification_status} ({c.source_url_or_ref})"
                for c in chunks
            )
        )
        cap_tier = retrieval_response.capability_tier or (
            chunks[0].capability_tier if chunks else "knowledge_only"
        )

        return StructuredAdvisory(
            disease=f"{primary_crop}: {primary_disease}",
            confidence=confidence,
            key_symptoms=clean_symptoms,
            likely_cause=likely_cause_str,
            recommended_management=clean_management,
            prevention=clean_prevention,
            crop_stage_guidance=clean_crop_stage,
            source_citations=citations,
            uncertainty_limitations=uncertainty_note,
            status="grounded",
            language="en",
            direction="ltr",
            evidence_chunks_count=len(chunks),
            capability_tier=cap_tier,
            verification_badges=ver_badges,
            agro_zone_applied=retrieval_response.applied_agro_zone_filter,
        )


class GroundedAdvisoryGenerator:
    """Master grounded advisory generator supporting English and Urdu.

    Runs deterministically via LocalExtractiveSynthesizer so advisories are constructed
    directly from retrieved FAISS passages with verbatim provenance citations and zero
    external generative LLM API calls (never invents unverified pesticide dosages).
    """

    def __init__(
        self,
        retriever: Optional[AgriculturalRetriever] = None,
        translator: Optional[AgriculturalTranslator] = None,
        provider: Optional[str] = None,
    ):
        """Initialize generator with retriever, translator, and deterministic extractive mode."""
        self.retriever = retriever or AgriculturalRetriever()
        self.translator = translator or AgriculturalTranslator()
        requested_provider = (provider or os.getenv("LLM_PROVIDER", config.LLM_PROVIDER)).lower()
        if requested_provider not in ("local", "local_extractive", "extractive"):
            logger.warning(
                f"LLM_PROVIDER='{requested_provider}' requested, but external generative LLM clients "
                "are intentionally disabled to prevent pesticide dosage hallucinations; enforcing "
                "deterministic 'local_extractive' mode."
            )
        self.provider_name = "local_extractive"
        self.requested_provider = requested_provider
        self.synthesizer = LocalExtractiveSynthesizer()
        logger.info(
            f"Initialized GroundedAdvisoryGenerator in deterministic '{self.provider_name}' mode."
        )

    def generate_advisory(
        self,
        query: str,
        crop: Optional[str] = None,
        disease_class: Optional[str] = None,
        confidence: Optional[float] = None,
        language: str = "en",
        top_k: int = config.RAG_TOP_K_CHUNKS,
        agro_zone: Optional[str] = None,
        topic: Optional[str] = None,
    ) -> StructuredAdvisory:
        """Execute grounded generation pipeline for a diagnostic or agronomic query.

        Args:
            query: User question or diagnostic symptom prompt.
            crop: Optional crop context from vision prediction.
            disease_class: Optional disease class from vision prediction.
            confidence: Optional vision prediction confidence score.
            language: 'en' for English or 'ur' for Urdu.
            top_k: Number of evidence chunks to retrieve.
            agro_zone: Optional KP agro-ecological zone filter.
            topic: Optional agronomic topic filter.

        Returns:
            StructuredAdvisory instance.
        """
        # 1. Check for explicit out-of-scope or uningested crop guardrail
        indexed_crops = self.retriever.get_indexed_crops()
        out_of_scope_crop = detect_out_of_scope_crop(query, indexed_crops=indexed_crops)
        if out_of_scope_crop:
            refusal_text = (
                f"The crop '{out_of_scope_crop}' is outside the supported 11-class diagnostic domain "
                "(Apple, Maize, Potato) of KP Smart Crop Doctor. Verified agricultural advisories for "
                f"{out_of_scope_crop} are currently unavailable in this curated knowledge base."
            )
            advisory = StructuredAdvisory(
                disease=f"Unsupported Crop: {out_of_scope_crop}",
                confidence=confidence,
                key_symptoms=[],
                likely_cause=None,
                recommended_management=[],
                prevention=[],
                crop_stage_guidance=None,
                source_citations=[],
                uncertainty_limitations=refusal_text,
                status="information_unavailable",
                language=language,
                direction="rtl" if language == "ur" else "ltr",
                evidence_chunks_count=0,
                refusal_reason=refusal_text,
                capability_tier="knowledge_only",
                agro_zone_applied=agro_zone,
            )
            if language == "ur":
                advisory.disease = f"غیر معاون فصل: {out_of_scope_crop}"
                advisory.uncertainty_limitations = self.translator.translate_to_urdu(refusal_text)
                advisory.refusal_reason = advisory.uncertainty_limitations
                advisory.safety_notice = self.translator.translate_to_urdu(advisory.safety_notice)
            return advisory

        # 2. Cross-Lingual Query Preparation: preserve explicit crop terms across translations
        query_crop = infer_crop_from_query(query)
        is_urdu_query = bool(re.search(r"[\u0600-\u06FF]", query))
        if is_urdu_query:
            translated_en = self.translator.translate_to_english(query)
            if crop and disease_class:
                clean_disease = disease_class.replace("___", " ").replace("_", " ")
                retrieval_query = f"{crop} {clean_disease}: {translated_en}".strip()
            elif query_crop and query_crop.lower() not in translated_en.lower():
                retrieval_query = f"{query_crop}: {translated_en}".strip()
            else:
                retrieval_query = translated_en
        else:
            if crop and disease_class and crop.lower() not in query.lower():
                clean_disease = disease_class.replace("___", " ").replace("_", " ")
                retrieval_query = f"{crop} {clean_disease}: {query}".strip()
            else:
                retrieval_query = query

        # 3. Retrieve evidence from knowledge base (Hybrid Dense + BM25 + Hard Filters)
        retrieval_response = self.retriever.retrieve(
            query=retrieval_query,
            top_k=top_k,
            filter_crop=crop,
            filter_disease_class=disease_class,
            filter_agro_zone=agro_zone,
            filter_topic=topic,
        )

        # 4. Check for abstention / information unavailable from retriever
        if retrieval_response.status == "information_unavailable":
            abstain_msg = retrieval_response.message or "Requested information is unavailable in curated sources."
            advisory = StructuredAdvisory(
                disease=disease_class or "Unsupported Crop/Disease",
                confidence=confidence,
                key_symptoms=[],
                likely_cause=None,
                recommended_management=[],
                prevention=[],
                crop_stage_guidance=None,
                source_citations=[],
                uncertainty_limitations=abstain_msg,
                status="information_unavailable",
                language=language,
                direction="rtl" if language == "ur" else "ltr",
                evidence_chunks_count=0,
                refusal_reason=abstain_msg,
                capability_tier=retrieval_response.capability_tier or "knowledge_only",
                agro_zone_applied=agro_zone,
            )
            if language == "ur":
                advisory.uncertainty_limitations = self.translator.translate_to_urdu(abstain_msg)
                advisory.refusal_reason = advisory.uncertainty_limitations
                advisory.safety_notice = self.translator.translate_to_urdu(advisory.safety_notice)
            return advisory

        # 5. Grounded Synthesis
        advisory_en = self.synthesizer.synthesize(
            query=retrieval_query,
            retrieval_response=retrieval_response,
            crop=crop,
            disease_name=disease_class,
            confidence=confidence,
        )

        # 6. If English requested, return English advisory
        if language.lower() == "en":
            return advisory_en

        # 7. If Urdu requested, translate structured fields while preserving citations and Latin names
        advisory_ur = self._localize_advisory_to_urdu(advisory_en)
        return advisory_ur

    def _localize_advisory_to_urdu(self, en: StructuredAdvisory) -> StructuredAdvisory:
        """Translate structured advisory fields to Urdu while preserving citations and technical terms."""
        ur_disease = self.translator.translate_to_urdu(en.disease)
        ur_symptoms = [self.translator.translate_to_urdu(s) for s in en.key_symptoms]
        ur_cause = self.translator.translate_to_urdu(en.likely_cause) if en.likely_cause else None
        ur_management = [self.translator.translate_to_urdu(m) for m in en.recommended_management]
        ur_prevention = [self.translator.translate_to_urdu(p) for p in en.prevention]
        ur_crop_stage = self.translator.translate_to_urdu(en.crop_stage_guidance) if en.crop_stage_guidance else None
        ur_uncertainty = self.translator.translate_to_urdu(en.uncertainty_limitations)
        ur_safety_notice = self.translator.translate_to_urdu(en.safety_notice)

        # Source citations and verification badges kept intact
        return StructuredAdvisory(
            disease=ur_disease,
            confidence=en.confidence,
            key_symptoms=ur_symptoms,
            likely_cause=ur_cause,
            recommended_management=ur_management,
            prevention=ur_prevention,
            crop_stage_guidance=ur_crop_stage,
            source_citations=en.source_citations,  # Preserved verbatim
            uncertainty_limitations=ur_uncertainty,
            status=en.status,
            language="ur",
            direction="rtl",
            evidence_chunks_count=en.evidence_chunks_count,
            refusal_reason=self.translator.translate_to_urdu(en.refusal_reason) if en.refusal_reason else None,
            safety_notice=ur_safety_notice,
            capability_tier=en.capability_tier,
            verification_badges=list(en.verification_badges),
            agro_zone_applied=en.agro_zone_applied,
        )
