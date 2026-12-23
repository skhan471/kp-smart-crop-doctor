"""Validated domain schemas and constants for the Farm & Crop Health Journal."""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator

from src.rag.schema import AgroZone, CanonicalCrop


class FarmerLanguage(str, Enum):
    EN = "en"
    UR = "ur"
    PS = "ps"


class TreatmentActionType(str, Enum):
    IPM_CULTURAL = "ipm_cultural"
    IRRIGATION = "irrigation"
    FERTILIZER = "fertilizer"
    FUNGICIDE_CONSULTED = "fungicide_consulted"
    EXTENSION_VISIT = "extension_visit"
    FOLLOW_UP_CHECK = "follow_up_check"


class FarmerCreateSchema(BaseModel):
    display_name: str = Field(min_length=1, max_length=120)
    preferred_language: FarmerLanguage = FarmerLanguage.EN
    kp_agro_zone: AgroZone = AgroZone.ALL_KP

    @field_validator("display_name")
    @classmethod
    def _clean_name(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("display_name must not be empty.")
        return s


class FieldCreateSchema(BaseModel):
    farmer_id: str = Field(min_length=1)
    field_name: str = Field(min_length=1, max_length=120)
    crop: CanonicalCrop
    sowing_date: Optional[str] = None
    area_kanal: Optional[float] = Field(default=None, ge=0.0)
    notes: Optional[str] = None

    @field_validator("field_name")
    @classmethod
    def _clean_field_name(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("field_name must not be empty.")
        return s


class TreatmentLogCreateSchema(BaseModel):
    field_id: str = Field(min_length=1)
    scan_id: Optional[str] = None
    action_type: TreatmentActionType
    notes: str = Field(min_length=1, max_length=1000)
    next_reminder_date: Optional[str] = None

    @field_validator("notes")
    @classmethod
    def _clean_notes(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("notes must not be empty.")
        return s


class AgronomistReviewCreateSchema(BaseModel):
    scan_id: Optional[str] = None
    case_label: str = Field(min_length=1, max_length=200)
    reviewer_name: str = Field(min_length=1, max_length=120)
    reviewer_affiliation: str = Field(min_length=1, max_length=160)
    diagnosis_accurate: int = Field(ge=1, le=5)
    ipm_safety_safe: bool
    kp_zone_appropriate: bool
    language_clarity: int = Field(ge=1, le=5)
    correction_notes: Optional[str] = Field(default=None, max_length=2000)

    @field_validator("case_label", "reviewer_name", "reviewer_affiliation")
    @classmethod
    def _strip_required(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Field must not be empty.")
        return s
