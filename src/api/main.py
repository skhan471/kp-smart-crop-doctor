"""Decoupled FastAPI backend for KP Smart Crop Doctor & Mobile Farmer PWA.

Exposes:
- GET  /v1/health
- GET  /v1/capabilities
- POST /v1/diagnose
- POST /v1/advise
- POST /v1/farmers
- POST /v1/fields
- GET  /v1/fields/{farmer_id}
- GET  /v1/fields/{field_id}/timeline
- GET  /v1/scans/compare
- POST /v1/treatments
- GET  / (low-bandwidth Mobile-First Farmer PWA)
"""

import base64
from contextlib import asynccontextmanager
import hashlib
from io import BytesIO
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import ValidationError

from src import config
from src.utils import get_logger
from src.security.upload_guard import MAX_UPLOAD_BYTES, UploadValidationError, validate_and_sanitize_upload
from src.vision.preprocessing import get_transforms_for_model
from src.vision.quality_gate import assess_image_quality
from src.vision.ood_detector import (
    UNCERTAIN_OOD_LABEL_EN,
    UNCERTAIN_OOD_LABEL_UR,
    extract_penultimate_and_logits,
)
from src.vision.safety_rules import (
    IPM_SAFETY_NOTICE_EN,
    IPM_SAFETY_NOTICE_UR,
    build_differential_diagnosis,
    evaluate_asymmetric_safety_alerts,
)
from src.explainability.gradcam import predict_and_explain
from src.rag.retriever import normalize_crop_name
from src.rag.generator import StructuredAdvisory
from src.rag.ingest import get_kb_status_report
from src.vision.crop_triage import (
    evaluate_crop_consistency,
    evaluate_pre_vision_crop_gate,
    normalize_selected_crop,
)
from src.api.deps import AppServices, enforce_rate_limit, get_services
from src.api.schemas import (
    AdviseRequest,
    AdviseResponse,
    AgronomistSummaryResponse,
    CapabilitiesResponse,
    DiagnoseResponse,
    FarmerCreateRequest,
    FieldCreateRequest,
    HealthResponse,
    TreatmentCreateRequest,
)

logger = get_logger(__name__)

IPM_SAFETY_NOTICE_PS = (
    "د آفتونو مدغم مدیریت (IPM) او کرنیز خوندیتوب خبرتیا: د کیمیاوي سپرې څخه مخکې د کروندې پاکوالی، "
    "تصدیق شوی تخم او منظم معاینه په لومړیتوب کې وساتئ. د ثبت شوې دوا او سمې اندازې تصدیق د "
    "خېبر پښتونخوا د کرنې د ترویج له افسر څخه وکړئ."
)

UNCERTAIN_OOD_LABEL_PS = "ناڅرګنده یا غیر ملاتړ شوې کښت — په اټکل سره سپرې مه کوئ"

_QUALITY_TIPS_PS = {
    "too_small": "د عکس اندازه ډېره کوچنۍ ده؛ کمره پاڼې ته نږدې کړئ.",
    "too_dark": "عکس ډېر تیاره دی؛ پاڼه په روښانه ورځنۍ رڼا کې ونیسئ.",
    "overexposed": "عکس کې رڼا یا فلش ډېر دی؛ فلش بند کړئ او له مستقیم لمر څخه یې وګرځوئ.",
    "blurry": "عکس تت دی؛ لاس کلک ونیسئ او په سکرین د پاڼې په داغونو فوکس وکړئ.",
}

_DOC_ID_RE = re.compile(r"\[([A-Z0-9\-]+)\]")
WEB_DIR = config.PROJECT_ROOT / "web"


def _extract_doc_ids(citations: List[str]) -> List[str]:
    doc_ids: List[str] = []
    for cite in citations:
        for match in _DOC_ID_RE.findall(str(cite)):
            if match not in doc_ids:
                doc_ids.append(match)
    return doc_ids


def _encode_rgb_array_to_base64_jpeg(arr: np.ndarray, quality: int = 80) -> str:
    img = Image.fromarray(arr.astype(np.uint8))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_crop_from_class(class_name: str) -> str:
    raw_crop = class_name.split("___")[0]
    if "Corn" in raw_crop or "maize" in raw_crop.lower():
        return "Maize"
    if "Apple" in raw_crop:
        return "Apple"
    if "Potato" in raw_crop:
        return "Potato"
    return raw_crop


def _get_ipm_notice_for_lang(lang: str) -> str:
    if lang == "ur":
        return IPM_SAFETY_NOTICE_UR
    if lang == "ps":
        return IPM_SAFETY_NOTICE_PS
    return IPM_SAFETY_NOTICE_EN


def _advisory_to_schema(
    adv: StructuredAdvisory,
    requested_language: str,
    crop_hint: Optional[str] = None,
) -> AdviseResponse:
    badges = list(getattr(adv, "verification_badges", []) or [])
    if any("needs_official_source_verification" in b or "UNVERIFIED_LEGACY" in b for b in badges):
        ver_status = "needs_official_source_verification"
    elif adv.status != "grounded":
        ver_status = "unavailable"
    else:
        ver_status = "verified_official"

    if requested_language == "ps" and adv.language != "ps":
        lang_note = (
            f"Pashto UI shell active; verified source advisory displayed in {adv.language.upper()} "
            "(transparent fallback without synthetic Pashto translation)."
        )
    else:
        lang_note = f"Advisory provided in '{adv.language}'."

    return AdviseResponse(
        status=adv.status,
        requested_language=requested_language,
        advisory_language=adv.language,
        advisory_language_note=lang_note,
        direction="rtl" if adv.language in {"ur", "ps"} else "ltr",
        disease=adv.disease,
        crop=crop_hint,
        capability_tier=getattr(adv, "capability_tier", "knowledge_only"),
        verification_status=ver_status,
        verification_badges=badges,
        agro_zone_applied=getattr(adv, "agro_zone_applied", None),
        key_symptoms=list(adv.key_symptoms),
        likely_cause=adv.likely_cause,
        recommended_management=list(adv.recommended_management),
        prevention=list(adv.prevention),
        crop_stage_guidance=adv.crop_stage_guidance,
        source_citations=list(adv.source_citations),
        doc_ids=_extract_doc_ids(adv.source_citations),
        uncertainty_limitations=adv.uncertainty_limitations,
        safety_notice=getattr(adv, "safety_notice", IPM_SAFETY_NOTICE_EN),
        refusal_reason=adv.refusal_reason,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "services", None) is None:
        app.state.services = AppServices()
    yield


app = FastAPI(
    title="KP Smart Crop Doctor API",
    version="3.0.0",
    description="Explainable, provenance-grounded crop diagnostic and agronomic advisory API for Khyber Pakhtunkhwa.",
    lifespan=lifespan,
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_mobile_pwa() -> FileResponse:
    """Serve mobile-first low-bandwidth Farmer PWA index."""
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Mobile PWA assets not found under web/.")
    return FileResponse(str(index_file))


@app.get("/manifest.json", include_in_schema=False)
def serve_pwa_manifest() -> FileResponse:
    manifest_file = WEB_DIR / "manifest.json"
    if not manifest_file.exists():
        raise HTTPException(status_code=404, detail="manifest.json not found.")
    return FileResponse(str(manifest_file), media_type="application/manifest+json")


@app.get("/sw.js", include_in_schema=False)
def serve_pwa_service_worker() -> FileResponse:
    sw_file = WEB_DIR / "sw.js"
    if not sw_file.exists():
        raise HTTPException(status_code=404, detail="sw.js not found.")
    return FileResponse(
        str(sw_file),
        media_type="application/javascript",
        headers={"Service-Worker-Allowed": "/"},
    )


@app.get("/offline_emergency_cards.json", include_in_schema=False)
def serve_offline_emergency_cards() -> FileResponse:
    cards_file = WEB_DIR / "offline_emergency_cards.json"
    if not cards_file.exists():
        raise HTTPException(status_code=404, detail="offline_emergency_cards.json not found.")
    return FileResponse(str(cards_file), media_type="application/json")


@app.get("/v1/health", response_model=HealthResponse, dependencies=[Depends(enforce_rate_limit)])
def get_health(services: AppServices = Depends(get_services)) -> HealthResponse:
    kb = get_kb_status_report()
    return HealthResponse(
        status="ok" if services.loaded else "degraded",
        models_loaded=services.loaded,
        model_sha256=services.model_sha256,
        active_embedder=services.retriever.embedder.model_name,
        chunk_count=int(kb.get("chunk_count", 0)),
        bm25_chunk_count=int(kb.get("bm25_chunk_count", 0)),
        document_count=int(kb.get("document_count", 0)),
        verification_totals=dict(kb.get("verification_totals", {})),
        database_path=str(services.repo.db_path),
    )


@app.get("/v1/capabilities", response_model=CapabilitiesResponse, dependencies=[Depends(enforce_rate_limit)])
def get_capabilities(services: AppServices = Depends(get_services)) -> CapabilitiesResponse:
    kb = get_kb_status_report()
    indexed = services.retriever.get_indexed_crops()
    vision_crops = ["Apple", "Maize", "Potato"]
    kb_only_all = ["Wheat", "Sugarcane", "Tobacco", "Tomato", "Onion", "Peach_Plum", "Citrus"]
    ingested_only = [c for c in kb_only_all if c in indexed]
    pending_only = [c for c in kb_only_all if c not in indexed]
    zones = [
        {"id": z[0], "label_en": z[1], "label_ur": z[2]}
        for z in config.KP_AGRO_ZONES
    ]
    return CapabilitiesResponse(
        vision_and_knowledge_crops=vision_crops,
        knowledge_only_ingested_crops=ingested_only,
        knowledge_only_pending_crops=pending_only,
        kp_agro_zones=zones,
        per_crop_verification=dict(kb.get("per_crop_verification", {})),
        supported_ui_languages=["en", "ur", "ps"],
    )


@app.post("/v1/diagnose", response_model=DiagnoseResponse, dependencies=[Depends(enforce_rate_limit)])
async def diagnose_leaf_image(
    file: UploadFile = File(...),
    selected_crop: Optional[str] = Form(default=None),
    kp_agro_zone: Optional[str] = Form(default=None),
    language: str = Form(default="en"),
    field_id: Optional[str] = Form(default=None),
    farmer_notes: Optional[str] = Form(default=None),
    include_gradcam: bool = Form(default=False),
    services: AppServices = Depends(get_services),
) -> DiagnoseResponse:
    req_lang = language.strip().lower()
    if req_lang not in {"en", "ur", "ps"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported language '{language}'. Use 'en', 'ur', or 'ps'.",
        )
    advisory_lang = "ur" if req_lang == "ur" else "en"
    norm_selected_crop = normalize_selected_crop(selected_crop)

    if field_id is not None and services.repo.get_field(field_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Field '{field_id}' not found.",
        )

    # Read bounded bytes (+1 byte sentinel to reject oversized payloads safely)
    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    image_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    try:
        guard_res = validate_and_sanitize_upload(raw_bytes)
    except UploadValidationError as uve:
        msg = uve.message_ur if req_lang == "ur" else uve.message_en
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": uve.code, "message": msg},
        ) from uve

    sanitized_img = guard_res.image
    ipm_notice = _get_ipm_notice_for_lang(req_lang)

    # 0. Mandatory Pre-CNN Crop-Gated Triage (blocks CNN on non-vision / knowledge-only / unsure crops)
    pre_triage = evaluate_pre_vision_crop_gate(
        selected_crop=norm_selected_crop,
        indexed_crops=services.retriever.get_indexed_crops(),
    )
    if pre_triage is not None:
        banner = (
            pre_triage.banner_ps
            if req_lang == "ps"
            else (pre_triage.banner_ur if req_lang == "ur" else pre_triage.banner_en)
        )
        referral = (
            pre_triage.extension_referral_ps
            if req_lang == "ps"
            else (pre_triage.extension_referral_ur if req_lang == "ur" else pre_triage.extension_referral_en)
        )
        skipped_quality = {
            "passed": True,
            "skipped": True,
            "reasons": [],
            "metrics": {},
            "message": "Vision classifier bypassed by crop-gated triage.",
            "retake_tips": [],
        }
        triage_payload = {
            "selected_crop": pre_triage.selected_crop,
            "predicted_crop": None,
            "vision_supported": False,
            "advisory_available": pre_triage.advisory_available,
            "mismatch_detected": False,
            "banner": banner,
            "extension_referral": referral,
        }
        ood_triage = {
            "is_in_distribution": False,
            "status": pre_triage.status,
            "decision_label": banner,
            "reasons": ["crop_outside_vision_scope"],
            "confidence": None,
            "margin": None,
            "energy_score": None,
            "min_centroid_distance": None,
            "explanation": f"{banner} {referral}".strip(),
        }

        adv_resp: Optional[AdviseResponse] = None
        doc_ids: List[str] = []
        ver_status = pre_triage.status
        if pre_triage.status == "vision_not_supported_for_crop" and pre_triage.knowledge_query:
            adv_struct = services.generator.generate_advisory(
                query=pre_triage.knowledge_query,
                crop=pre_triage.selected_crop,
                disease_class=None,
                confidence=None,
                language=advisory_lang,
                agro_zone=kp_agro_zone,
            )
            adv_resp = _advisory_to_schema(
                adv_struct,
                requested_language=req_lang,
                crop_hint=pre_triage.selected_crop,
            )
            doc_ids = list(adv_resp.doc_ids)
            ver_status = adv_resp.verification_status

        scan_id: Optional[str] = None
        if field_id:
            rec = services.repo.create_scan_record(
                field_id=field_id,
                image_sha256=image_sha256,
                quality_pass=True,
                ood_flagged=True,
                predicted_class=None,
                top1_prob=None,
                margin=None,
                differential_triggered=False,
                late_blight_alert=False,
                advisory_doc_ids=doc_ids,
                verification_status=ver_status,
                farmer_notes=farmer_notes,
            )
            scan_id = rec["scan_id"]

        return DiagnoseResponse(
            scan_id=scan_id,
            status=pre_triage.status,
            requested_language=req_lang,
            advisory_language=(adv_resp.advisory_language if adv_resp is not None else advisory_lang),
            selected_crop=pre_triage.selected_crop,
            crop_triage=triage_payload,
            image_sha256=image_sha256,
            quality_gate=skipped_quality,
            ood_assessment=ood_triage,
            prediction=None,
            advisory=adv_resp,
            ipm_safety_notice=ipm_notice,
        )

    # 1. Input Quality Gate
    q_res = assess_image_quality(sanitized_img)
    if req_lang == "ur":
        q_msg = q_res.message_ur
        q_tips = q_res.retake_tips_ur
    elif req_lang == "ps":
        q_msg = (
            "د پاڼې انځور معیار ناکام شو — مهرباني وکړئ د لاندې لارښوونو سره سم نوی روښانه عکس واخلئ."
            if not q_res.passed
            else "د عکس معیار سم دی."
        )
        q_tips = [_QUALITY_TIPS_PS.get(r, r) for r in q_res.reasons]
    else:
        q_msg = q_res.message_en
        q_tips = q_res.retake_tips_en

    quality_payload = {
        "passed": q_res.passed,
        "reasons": list(q_res.reasons),
        "metrics": dict(q_res.metrics),
        "message": q_msg,
        "retake_tips": q_tips,
    }

    if not q_res.passed:
        scan_id: Optional[str] = None
        if field_id:
            rec = services.repo.create_scan_record(
                field_id=field_id,
                image_sha256=image_sha256,
                quality_pass=False,
                ood_flagged=False,
                predicted_class=None,
                top1_prob=None,
                margin=None,
                differential_triggered=False,
                late_blight_alert=False,
                advisory_doc_ids=[],
                verification_status="quality_failed",
                farmer_notes=farmer_notes,
            )
            scan_id = rec["scan_id"]
        return DiagnoseResponse(
            scan_id=scan_id,
            status="quality_failed",
            requested_language=req_lang,
            advisory_language=advisory_lang,
            image_sha256=image_sha256,
            quality_gate=quality_payload,
            ipm_safety_notice=ipm_notice,
        )

    # 2. Vision Inference & OOD Abstention Check
    eval_tf = get_transforms_for_model(services.model)
    if include_gradcam:
        pred_res = predict_and_explain(
            model=services.model,
            image=sanitized_img,
            class_names=services.class_names,
            alpha=config.HEATMAP_ALPHA,
        )
        tensor = eval_tf(sanitized_img).unsqueeze(0)
        emb_np, logits_np = extract_penultimate_and_logits(services.model, tensor)
        ood_res = services.ood_detector.score_tensors(
            logits=logits_np[0],
            embedding=(emb_np[0] if emb_np is not None else None),
        )
    else:
        tensor = eval_tf(sanitized_img).unsqueeze(0)
        emb_np, logits_np = extract_penultimate_and_logits(services.model, tensor)
        logits = logits_np[0]
        lg_s = logits - np.max(logits)
        probs = np.exp(lg_s) / np.sum(np.exp(lg_s))
        sorted_idx = np.argsort(probs)[::-1]
        top1_idx = int(sorted_idx[0])
        top2_preds = [
            {
                "class_idx": int(i),
                "class_name": services.class_names[int(i)],
                "confidence": float(probs[int(i)]),
            }
            for i in sorted_idx[:2]
        ]
        all_preds = [
            {
                "class_idx": int(i),
                "class_name": services.class_names[int(i)],
                "confidence": float(probs[int(i)]),
            }
            for i in sorted_idx
        ]
        pred_res = {
            "predicted_class": services.class_names[top1_idx],
            "confidence": float(probs[top1_idx]),
            "top2_predictions": top2_preds,
            "all_predictions": all_preds,
        }
        ood_res = services.ood_detector.score_tensors(
            logits=logits,
            embedding=(emb_np[0] if emb_np is not None else None),
        )

    ood_label = (
        UNCERTAIN_OOD_LABEL_UR
        if req_lang == "ur"
        else (UNCERTAIN_OOD_LABEL_PS if req_lang == "ps" else UNCERTAIN_OOD_LABEL_EN)
    )
    ood_payload = {
        "is_in_distribution": ood_res.is_in_distribution,
        "status": ood_res.status,
        "decision_label": (
            ood_res.decision_label_ur
            if (ood_res.is_in_distribution and req_lang == "ur")
            else (ood_res.decision_label_en if ood_res.is_in_distribution else ood_label)
        ),
        "reasons": list(ood_res.reasons),
        "confidence": round(ood_res.confidence, 4),
        "margin": round(ood_res.margin, 4),
        "energy_score": round(ood_res.energy_score, 4),
        "min_centroid_distance": (
            round(ood_res.min_centroid_distance, 4)
            if ood_res.min_centroid_distance is not None
            else None
        ),
        "explanation": ood_res.explanation_ur if req_lang == "ur" else ood_res.explanation_en,
    }

    if not ood_res.is_in_distribution:
        scan_id = None
        if field_id:
            rec = services.repo.create_scan_record(
                field_id=field_id,
                image_sha256=image_sha256,
                quality_pass=True,
                ood_flagged=True,
                predicted_class=None,
                top1_prob=round(ood_res.confidence, 4),
                margin=round(ood_res.margin, 4),
                differential_triggered=False,
                late_blight_alert=False,
                advisory_doc_ids=[],
                verification_status="uncertain_or_ood",
                farmer_notes=farmer_notes,
            )
            scan_id = rec["scan_id"]
        return DiagnoseResponse(
            scan_id=scan_id,
            status="uncertain_or_ood",
            requested_language=req_lang,
            advisory_language=advisory_lang,
            image_sha256=image_sha256,
            quality_gate=quality_payload,
            ood_assessment=ood_payload,
            prediction=None,
            advisory=None,
            ipm_safety_notice=ipm_notice,
        )

    # 3. Crop Consistency Gate + Differential Diagnosis + Asymmetric Safety Rules + Grounded RAG Advisory
    pred_class = pred_res["predicted_class"]
    confidence = float(pred_res["confidence"])
    crop_name = _extract_crop_from_class(pred_class)

    prediction_payload = {
        "predicted_class": pred_class,
        "crop": crop_name,
        "confidence": round(confidence, 4),
        "top2_predictions": [
            {
                "class_name": p["class_name"],
                "confidence": round(float(p["confidence"]), 4),
            }
            for p in pred_res["top2_predictions"]
        ],
    }

    overlay_b64 = None
    heatmap_b64 = None
    if include_gradcam:
        overlay_b64 = _encode_rgb_array_to_base64_jpeg(pred_res["gradcam_overlay"])
        heatmap_b64 = _encode_rgb_array_to_base64_jpeg(pred_res["gradcam_heatmap"])

    mismatch = evaluate_crop_consistency(norm_selected_crop, pred_class)
    if mismatch is not None:
        mm_headline = (
            mismatch.headline_ps
            if req_lang == "ps"
            else (mismatch.headline_ur if req_lang == "ur" else mismatch.headline_en)
        )
        mm_guidance = (
            mismatch.guidance_ps
            if req_lang == "ps"
            else (mismatch.guidance_ur if req_lang == "ur" else mismatch.guidance_en)
        )
        mm_ood = dict(ood_payload)
        mm_ood["is_in_distribution"] = False
        mm_ood["status"] = "crop_mismatch_abstention"
        mm_ood["decision_label"] = mm_headline
        mm_ood["reasons"] = list(mm_ood.get("reasons", [])) + ["crop_selection_mismatch"]
        mm_ood["explanation"] = mm_guidance

        scan_id = None
        if field_id:
            rec = services.repo.create_scan_record(
                field_id=field_id,
                image_sha256=image_sha256,
                quality_pass=True,
                ood_flagged=True,
                predicted_class=pred_class,
                top1_prob=round(confidence, 4),
                margin=round(ood_res.margin, 4),
                differential_triggered=False,
                late_blight_alert=False,
                advisory_doc_ids=[],
                verification_status="crop_mismatch_abstention",
                farmer_notes=farmer_notes,
            )
            scan_id = rec["scan_id"]

        return DiagnoseResponse(
            scan_id=scan_id,
            status="crop_mismatch_abstention",
            requested_language=req_lang,
            advisory_language=advisory_lang,
            selected_crop=norm_selected_crop,
            crop_triage={
                "selected_crop": mismatch.selected_crop,
                "predicted_crop": mismatch.predicted_crop,
                "predicted_class": mismatch.predicted_class,
                "vision_supported": True,
                "advisory_available": False,
                "mismatch_detected": True,
                "banner": mm_headline,
                "guidance": mm_guidance,
            },
            image_sha256=image_sha256,
            quality_gate=quality_payload,
            ood_assessment=mm_ood,
            prediction=prediction_payload,
            differential_diagnosis=None,
            safety_alerts=[],
            advisory=None,
            ipm_safety_notice=ipm_notice,
            gradcam_overlay_base64=overlay_b64,
            gradcam_heatmap_base64=heatmap_b64,
        )

    diff = build_differential_diagnosis(pred_res["top2_predictions"])
    diff_payload = None
    if diff is not None:
        diff_payload = {
            "top1_class": diff.top1_class,
            "top1_prob": round(diff.top1_prob, 4),
            "top2_class": diff.top2_class,
            "top2_prob": round(diff.top2_prob, 4),
            "margin": round(diff.margin, 4),
            "headline": diff.headline_ur if req_lang == "ur" else diff.headline_en,
            "questions": diff.questions_ur if req_lang == "ur" else diff.questions_en,
        }

    alerts = evaluate_asymmetric_safety_alerts(pred_res, selected_crop=norm_selected_crop)
    alerts_payload = [
        {
            "rule_id": a.rule_id,
            "severity": a.severity,
            "title": a.title_ur if req_lang == "ur" else a.title_en,
            "message": a.message_ur if req_lang == "ur" else a.message_en,
        }
        for a in alerts
    ]
    late_blight_flag = any(a.rule_id == "late_blight_escalation" for a in alerts)

    adv_struct = services.generator.generate_advisory(
        query=f"What are the diagnostic symptoms, causes, and recommended management for {crop_name} {pred_class}?",
        crop=crop_name,
        disease_class=pred_class,
        confidence=confidence,
        language=advisory_lang,
        agro_zone=kp_agro_zone,
    )
    adv_resp = _advisory_to_schema(adv_struct, requested_language=req_lang, crop_hint=crop_name)

    scan_id = None
    if field_id:
        rec = services.repo.create_scan_record(
            field_id=field_id,
            image_sha256=image_sha256,
            quality_pass=True,
            ood_flagged=False,
            predicted_class=pred_class,
            top1_prob=round(confidence, 4),
            margin=round(ood_res.margin, 4),
            differential_triggered=(diff is not None),
            late_blight_alert=late_blight_flag,
            advisory_doc_ids=adv_resp.doc_ids,
            verification_status=adv_resp.verification_status,
            farmer_notes=farmer_notes,
        )
        scan_id = rec["scan_id"]

    return DiagnoseResponse(
        scan_id=scan_id,
        status="diagnosed",
        requested_language=req_lang,
        advisory_language=adv_resp.advisory_language,
        selected_crop=norm_selected_crop,
        crop_triage={
            "selected_crop": norm_selected_crop,
            "predicted_crop": crop_name,
            "vision_supported": True,
            "advisory_available": adv_resp.status == "grounded",
            "mismatch_detected": False,
        },
        image_sha256=image_sha256,
        quality_gate=quality_payload,
        ood_assessment=ood_payload,
        prediction=prediction_payload,
        differential_diagnosis=diff_payload,
        safety_alerts=alerts_payload,
        advisory=adv_resp,
        ipm_safety_notice=ipm_notice,
        gradcam_overlay_base64=overlay_b64,
        gradcam_heatmap_base64=heatmap_b64,
    )


@app.post("/v1/advise", response_model=AdviseResponse, dependencies=[Depends(enforce_rate_limit)])
def advise_text_question(
    payload: AdviseRequest,
    services: AppServices = Depends(get_services),
) -> AdviseResponse:
    req_lang = payload.language.strip().lower()
    if req_lang not in {"en", "ur", "ps"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported language '{payload.language}'. Use 'en', 'ur', or 'ps'.",
        )
    advisory_lang = "ur" if req_lang == "ur" else "en"
    norm_crop = normalize_crop_name(payload.crop) if payload.crop else None

    adv_struct = services.generator.generate_advisory(
        query=payload.query,
        crop=norm_crop,
        language=advisory_lang,
        agro_zone=payload.kp_agro_zone,
        topic=payload.topic,
    )
    return _advisory_to_schema(adv_struct, requested_language=req_lang, crop_hint=norm_crop)


@app.post("/v1/farmers", status_code=status.HTTP_201_CREATED, dependencies=[Depends(enforce_rate_limit)])
def create_farmer(
    payload: FarmerCreateRequest,
    services: AppServices = Depends(get_services),
) -> Dict[str, Any]:
    try:
        return services.repo.create_farmer(
            display_name=payload.display_name,
            preferred_language=payload.preferred_language,
            kp_agro_zone=payload.kp_agro_zone,
        )
    except (ValueError, ValidationError) as err:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(err)) from err


@app.post("/v1/fields", status_code=status.HTTP_201_CREATED, dependencies=[Depends(enforce_rate_limit)])
def create_field(
    payload: FieldCreateRequest,
    services: AppServices = Depends(get_services),
) -> Dict[str, Any]:
    if services.repo.get_farmer(payload.farmer_id) is None:
        raise HTTPException(status_code=404, detail=f"Farmer '{payload.farmer_id}' not found.")
    try:
        return services.repo.create_field(
            farmer_id=payload.farmer_id,
            field_name=payload.field_name,
            crop=payload.crop,
            sowing_date=payload.sowing_date,
            area_kanal=payload.area_kanal,
            notes=payload.notes,
        )
    except (ValueError, ValidationError) as err:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(err)) from err


@app.get("/v1/fields/{farmer_id}", dependencies=[Depends(enforce_rate_limit)])
def list_farmer_fields(
    farmer_id: str,
    services: AppServices = Depends(get_services),
) -> Dict[str, Any]:
    farmer = services.repo.get_farmer(farmer_id)
    if farmer is None:
        raise HTTPException(status_code=404, detail=f"Farmer '{farmer_id}' not found.")
    return {
        "farmer": farmer,
        "fields": services.repo.list_fields_for_farmer(farmer_id),
    }


@app.get("/v1/fields/{field_id}/timeline", dependencies=[Depends(enforce_rate_limit)])
def get_field_timeline_endpoint(
    field_id: str,
    descending: bool = Query(default=True),
    services: AppServices = Depends(get_services),
) -> Dict[str, Any]:
    field = services.repo.get_field(field_id)
    if field is None:
        raise HTTPException(status_code=404, detail=f"Field '{field_id}' not found.")
    timeline = services.repo.get_field_timeline(field_id, descending=descending)
    return {"field": field, "timeline": timeline}


@app.get("/v1/scans/compare", dependencies=[Depends(enforce_rate_limit)])
def compare_field_scans(
    before_id: str = Query(...),
    after_id: str = Query(...),
    services: AppServices = Depends(get_services),
) -> Dict[str, Any]:
    try:
        return services.repo.compare_scans(before_id, after_id)
    except ValueError as err:
        msg = str(err)
        code = 404 if "not found" in msg else 400
        raise HTTPException(status_code=code, detail=msg) from err


@app.post("/v1/treatments", status_code=status.HTTP_201_CREATED, dependencies=[Depends(enforce_rate_limit)])
def create_treatment_log(
    payload: TreatmentCreateRequest,
    services: AppServices = Depends(get_services),
) -> Dict[str, Any]:
    if services.repo.get_field(payload.field_id) is None:
        raise HTTPException(status_code=404, detail=f"Field '{payload.field_id}' not found.")
    if payload.scan_id is not None and services.repo.get_scan_record(payload.scan_id) is None:
        raise HTTPException(status_code=404, detail=f"Scan '{payload.scan_id}' not found.")
    try:
        return services.repo.log_treatment(
            field_id=payload.field_id,
            scan_id=payload.scan_id,
            action_type=payload.action_type,
            notes=payload.notes,
            next_reminder_date=payload.next_reminder_date,
        )
    except (ValueError, ValidationError) as err:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(err)) from err


@app.get(
    "/v1/audit/agronomist-summary",
    response_model=AgronomistSummaryResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
def get_agronomist_audit_summary(
    services: AppServices = Depends(get_services),
) -> AgronomistSummaryResponse:
    """Return read-only aggregate human agronomist clinical validation metrics."""
    return AgronomistSummaryResponse(**services.repo.get_agronomist_summary())


if __name__ == "__main__":
    import os
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
    )
