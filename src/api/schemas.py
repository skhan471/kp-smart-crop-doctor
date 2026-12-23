"""Pydantic request and response schemas for KP Smart Crop Doctor REST API."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    model_sha256: str
    active_embedder: str
    chunk_count: int
    bm25_chunk_count: int
    document_count: int
    verification_totals: Dict[str, int]
    database_path: str


class CapabilitiesResponse(BaseModel):
    vision_and_knowledge_crops: List[str]
    knowledge_only_ingested_crops: List[str]
    knowledge_only_pending_crops: List[str]
    kp_agro_zones: List[Dict[str, str]]
    per_crop_verification: Dict[str, Dict[str, int]]
    supported_ui_languages: List[str]


class AdviseRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    crop: Optional[str] = None
    kp_agro_zone: Optional[str] = None
    topic: Optional[str] = None
    language: str = "en"


class AdviseResponse(BaseModel):
    status: str
    requested_language: str
    advisory_language: str
    advisory_language_note: str
    direction: str
    disease: str
    crop: Optional[str] = None
    capability_tier: str
    verification_status: str
    verification_badges: List[str]
    agro_zone_applied: Optional[str] = None
    key_symptoms: List[str]
    likely_cause: Optional[str] = None
    recommended_management: List[str]
    prevention: List[str]
    crop_stage_guidance: Optional[str] = None
    source_citations: List[str]
    doc_ids: List[str]
    uncertainty_limitations: str
    safety_notice: str
    refusal_reason: Optional[str] = None


class DiagnoseResponse(BaseModel):
    scan_id: Optional[str] = None
    status: str  # "diagnosed" | "quality_failed" | "uncertain_or_ood" | "vision_not_supported_for_crop" | "information_unavailable" | "crop_mismatch_abstention"
    requested_language: str
    advisory_language: str
    selected_crop: Optional[str] = None
    crop_triage: Optional[Dict[str, Any]] = None
    image_sha256: str
    quality_gate: Dict[str, Any]
    ood_assessment: Optional[Dict[str, Any]] = None
    prediction: Optional[Dict[str, Any]] = None
    differential_diagnosis: Optional[Dict[str, Any]] = None
    safety_alerts: List[Dict[str, Any]] = Field(default_factory=list)
    advisory: Optional[AdviseResponse] = None
    ipm_safety_notice: str
    gradcam_overlay_base64: Optional[str] = None
    gradcam_heatmap_base64: Optional[str] = None


class AgronomistSummaryResponse(BaseModel):
    total_reviews: int
    mean_diagnosis_accuracy: float
    mean_language_clarity: float
    ipm_safety_pass_rate: float
    kp_zone_appropriate_rate: float
    unique_reviewers: int
    affiliations: List[str]


class FarmerCreateRequest(BaseModel):
    display_name: str = Field(min_length=1, max_length=120)
    preferred_language: str = "en"
    kp_agro_zone: str = "all_kp"


class FieldCreateRequest(BaseModel):
    farmer_id: str = Field(min_length=1)
    field_name: str = Field(min_length=1, max_length=120)
    crop: str = Field(min_length=1)
    sowing_date: Optional[str] = None
    area_kanal: Optional[float] = Field(default=None, ge=0.0)
    notes: Optional[str] = None


class TreatmentCreateRequest(BaseModel):
    field_id: str = Field(min_length=1)
    scan_id: Optional[str] = None
    action_type: str = Field(min_length=1)
    notes: str = Field(min_length=1, max_length=1000)
    next_reminder_date: Optional[str] = None
