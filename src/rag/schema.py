"""Strict Pydantic v2 knowledge schema and validator for KP Smart Crop Doctor RAG.

Enforces provenance accountability, capability-tier separation (vision+knowledge vs.
knowledge-only), KP agro-ecological zone tagging, and verification status tracking.
"""

from enum import Enum
from typing import Any, Dict, List, Optional, Union
import re
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class CanonicalCrop(str, Enum):
    """Supported KP agricultural domain crops across vision and knowledge tiers."""

    APPLE = "Apple"
    MAIZE = "Maize"
    POTATO = "Potato"
    WHEAT = "Wheat"
    SUGARCANE = "Sugarcane"
    TOBACCO = "Tobacco"
    TOMATO = "Tomato"
    ONION = "Onion"
    PEACH_PLUM = "Peach_Plum"
    CITRUS = "Citrus"
    GENERAL = "General"


VISION_SUPPORTED_CROPS = frozenset(
    {CanonicalCrop.APPLE, CanonicalCrop.MAIZE, CanonicalCrop.POTATO}
)

KNOWLEDGE_ONLY_CROPS = frozenset(
    {
        CanonicalCrop.WHEAT,
        CanonicalCrop.SUGARCANE,
        CanonicalCrop.TOBACCO,
        CanonicalCrop.TOMATO,
        CanonicalCrop.ONION,
        CanonicalCrop.PEACH_PLUM,
        CanonicalCrop.CITRUS,
    }
)


class CapabilityTier(str, Enum):
    """Explicit separation between vision-backed classes and text-only knowledge."""

    VISION_AND_KNOWLEDGE = "vision_and_knowledge"
    KNOWLEDGE_ONLY = "knowledge_only"


class KnowledgeTopic(str, Enum):
    """Structured agronomic knowledge categories."""

    DISEASE = "disease"
    PEST = "pest"
    NUTRIENT_DEFICIENCY = "nutrient_deficiency"
    IRRIGATION = "irrigation"
    FERTILIZER = "fertilizer"
    SOWING_CALENDAR = "sowing_calendar"
    SOIL_PREP = "soil_prep"
    IPM_SAFETY = "ipm_safety"
    HARVEST_STORAGE = "harvest_storage"
    GENERAL_MANAGEMENT = "general_management"


class AgroZone(str, Enum):
    """Khyber Pakhtunkhwa agro-ecological zones."""

    PESHAWAR_VALLEY = "peshawar_valley"
    MARDAN_SWABI = "mardan_swabi"
    SWAT_MALAKAND = "swat_malakand"
    KOHAT = "kohat"
    BANNU_KARAK = "bannu_karak"
    DI_KHAN = "di_khan"
    ALL_KP = "all_kp"


class CropSeason(str, Enum):
    """Seasonal cultivation windows in Khyber Pakhtunkhwa."""

    RABI = "rabi"
    KHARIF = "kharif"
    PERENNIAL = "perennial"
    ALL = "all"


class SourceAuthority(str, Enum):
    """Authoritative institutions recognized for agricultural knowledge provenance."""

    PARC_NARC = "PARC_NARC"
    KP_AGRI_DEPT = "KP_AGRI_DEPT"
    ARI_TARNAB = "ARI_TARNAB"
    ARI_MINGORA = "ARI_MINGORA"
    CCRI_PIRSABAK = "CCRI_PIRSABAK"
    SCRI_MARDAN = "SCRI_MARDAN"
    MNFSR = "MNFSR"
    ACIAR = "ACIAR"
    PTB = "PTB"
    FAO = "FAO"
    CIMMYT = "CIMMYT"
    ICARDA = "ICARDA"
    PEER_REVIEWED = "PEER_REVIEWED"
    LEGACY_CURATED = "LEGACY_CURATED"


class VerificationStatus(str, Enum):
    """Provenance audit state preventing unverified sources from posing as official."""

    VERIFIED_OFFICIAL = "verified_official"
    AGRONOMIST_REVIEWED = "agronomist_reviewed"
    NEEDS_OFFICIAL_SOURCE_VERIFICATION = "needs_official_source_verification"


class DocumentLanguage(str, Enum):
    """Supported document languages."""

    EN = "en"
    UR = "ur"
    PS = "ps"


class SafetyTableBlock(BaseModel):
    """Optional structured IPM & chemical-handling block (never free-text invented dosages)."""

    model_config = ConfigDict(extra="forbid")

    ipm_steps_first: List[str] = Field(min_length=1)
    active_ingredient: Optional[str] = None
    frac_irac_group: Optional[str] = None
    phi_days: Optional[Union[int, str]] = None
    ppe_required: List[str] = Field(default_factory=list)
    extension_verification_required: bool = True

    @field_validator("ipm_steps_first")
    @classmethod
    def _validate_ipm_steps(cls, v: List[str]) -> List[str]:
        cleaned = [item.strip() for item in v if item and item.strip()]
        if not cleaned:
            raise ValueError("safety_table.ipm_steps_first must include at least one concrete IPM practice.")
        return cleaned


class KPDocumentMetadata(BaseModel):
    """Strict provenance and taxonomy validator for KP agricultural bulletins."""

    model_config = ConfigDict(extra="allow", use_enum_values=False)

    doc_id: str = Field(min_length=3)
    title: str = Field(min_length=5)
    crop: CanonicalCrop
    capability_tier: CapabilityTier
    topic: KnowledgeTopic
    agro_zone: List[AgroZone] = Field(min_length=1)
    season: CropSeason
    source_authority: SourceAuthority
    source_url_or_ref: str = Field(min_length=3)
    verification_status: VerificationStatus
    language: DocumentLanguage
    safety_table: Optional[SafetyTableBlock] = None

    # Optional backward-compatible provenance fields
    disease: Optional[str] = None
    disease_class: Optional[str] = None
    organization: Optional[str] = None
    author: Optional[str] = None
    publication_date: Optional[str] = None
    retrieval_date: Optional[str] = None
    license: Optional[str] = None
    region: Optional[str] = None

    @field_validator("doc_id", "title", "source_url_or_ref")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Metadata field must not be blank.")
        return cleaned

    @field_validator("agro_zone")
    @classmethod
    def _deduplicate_zones(cls, zones: List[AgroZone]) -> List[AgroZone]:
        if not zones:
            raise ValueError("agro_zone must include at least one valid KP zone.")
        return list(dict.fromkeys(zones))

    @model_validator(mode="after")
    def _enforce_tier_and_verification_invariants(self) -> "KPDocumentMetadata":
        # Invariant 1: Vision support exists ONLY for Apple, Maize, Potato
        if (
            self.capability_tier == CapabilityTier.VISION_AND_KNOWLEDGE
            and self.crop not in VISION_SUPPORTED_CROPS
        ):
            raise ValueError(
                f"Crop '{self.crop.value}' does not have a trained vision model; "
                "capability_tier MUST be 'knowledge_only'."
            )

        # Invariant 2: Unverified / legacy-curated sources cannot falsely claim official verification
        ref_upper = self.source_url_or_ref.upper()
        if (
            ref_upper == "UNVERIFIED_LEGACY"
            or self.source_authority == SourceAuthority.LEGACY_CURATED
        ) and self.verification_status == VerificationStatus.VERIFIED_OFFICIAL:
            raise ValueError(
                "Documents with LEGACY_CURATED authority or UNVERIFIED_LEGACY reference "
                "cannot carry verification_status='verified_official'."
            )
        return self


def is_stylized_legacy_url(url: Optional[str]) -> bool:
    """Identify placeholder/stylized institutional URLs from legacy Phase 1 curation."""
    if not url:
        return True
    lower = url.strip().lower()
    if lower == "unverified_legacy":
        return True
    stylized_prefixes = (
        "https://agrikp.gov.pk/",
        "https://ccri.gov.pk/",
        "https://prc.gov.pk/",
    )
    return lower.startswith(stylized_prefixes)


def infer_agro_zones_from_region(region_text: Optional[str]) -> List[AgroZone]:
    """Map free-text KP region strings deterministically onto AgroZone enums."""
    if not region_text:
        return [AgroZone.ALL_KP]
    lower = region_text.lower()
    zones: List[AgroZone] = []
    if any(k in lower for k in ("peshawar", "charsadda", "nowshera")):
        zones.append(AgroZone.PESHAWAR_VALLEY)
    if any(k in lower for k in ("mardan", "swabi")):
        zones.append(AgroZone.MARDAN_SWABI)
    if any(k in lower for k in ("swat", "malakand", "dir", "chitral", "kalam", "hazara", "abbottabad", "mansehra")):
        zones.append(AgroZone.SWAT_MALAKAND)
    if "kohat" in lower:
        zones.append(AgroZone.KOHAT)
    if any(k in lower for k in ("bannu", "karak")):
        zones.append(AgroZone.BANNU_KARAK)
    if any(k in lower for k in ("d.i. khan", "di khan", "dera ismail")):
        zones.append(AgroZone.DI_KHAN)
    return zones or [AgroZone.ALL_KP]


def normalize_legacy_doc_metadata(raw_meta: Dict[str, Any]) -> KPDocumentMetadata:
    """Convert legacy 11-document YAML frontmatter into strictly validated KPDocumentMetadata."""
    raw_crop = str(raw_meta.get("crop", "General")).strip()
    crop_lookup = {
        "apple": CanonicalCrop.APPLE,
        "maize": CanonicalCrop.MAIZE,
        "corn": CanonicalCrop.MAIZE,
        "corn_(maize)": CanonicalCrop.MAIZE,
        "potato": CanonicalCrop.POTATO,
        "wheat": CanonicalCrop.WHEAT,
        "sugarcane": CanonicalCrop.SUGARCANE,
        "tobacco": CanonicalCrop.TOBACCO,
        "tomato": CanonicalCrop.TOMATO,
        "onion": CanonicalCrop.ONION,
        "peach_plum": CanonicalCrop.PEACH_PLUM,
        "peach": CanonicalCrop.PEACH_PLUM,
        "plum": CanonicalCrop.PEACH_PLUM,
        "citrus": CanonicalCrop.CITRUS,
        "general": CanonicalCrop.GENERAL,
    }
    canonical_crop = crop_lookup.get(raw_crop.lower(), CanonicalCrop.GENERAL)

    disease_class = str(raw_meta.get("disease_class", ""))
    topic = (
        KnowledgeTopic.GENERAL_MANAGEMENT
        if disease_class.endswith("___healthy")
        else KnowledgeTopic.DISEASE
    )

    if canonical_crop == CanonicalCrop.APPLE:
        season = CropSeason.PERENNIAL
    elif canonical_crop == CanonicalCrop.MAIZE:
        season = CropSeason.KHARIF
    elif canonical_crop == CanonicalCrop.POTATO:
        season = CropSeason.ALL
    else:
        season = CropSeason.ALL

    legacy_url = str(raw_meta.get("source_url") or "")
    source_url_or_ref = (
        "UNVERIFIED_LEGACY"
        if is_stylized_legacy_url(legacy_url)
        else legacy_url
    )

    cap_tier = (
        CapabilityTier.VISION_AND_KNOWLEDGE
        if canonical_crop in VISION_SUPPORTED_CROPS
        else CapabilityTier.KNOWLEDGE_ONLY
    )

    return KPDocumentMetadata(
        doc_id=str(raw_meta.get("doc_id", "UNKNOWN-DOC")),
        title=str(raw_meta.get("title", "Untitled Bulletin")),
        crop=canonical_crop,
        capability_tier=CapabilityTier(raw_meta.get("capability_tier", cap_tier.value)),
        topic=KnowledgeTopic(raw_meta.get("topic", topic.value)),
        agro_zone=[
            AgroZone(z)
            for z in (raw_meta.get("agro_zone") or [z.value for z in infer_agro_zones_from_region(raw_meta.get("region"))])
        ],
        season=CropSeason(raw_meta.get("season", season.value)),
        source_authority=SourceAuthority(raw_meta.get("source_authority", SourceAuthority.LEGACY_CURATED.value)),
        source_url_or_ref=str(raw_meta.get("source_url_or_ref", source_url_or_ref)),
        verification_status=VerificationStatus(
            raw_meta.get("verification_status", VerificationStatus.NEEDS_OFFICIAL_SOURCE_VERIFICATION.value)
        ),
        language=DocumentLanguage(raw_meta.get("language", "en")),
        disease=raw_meta.get("disease"),
        disease_class=raw_meta.get("disease_class"),
        organization=raw_meta.get("organization"),
        author=raw_meta.get("author"),
        publication_date=str(raw_meta.get("publication_date")) if raw_meta.get("publication_date") is not None else None,
        retrieval_date=str(raw_meta.get("retrieval_date")) if raw_meta.get("retrieval_date") is not None else None,
        license=raw_meta.get("license"),
        region=raw_meta.get("region"),
        safety_table=raw_meta.get("safety_table"),
    )
