"""Modular UI components and layout helpers for KP Smart Crop Doctor Streamlit Dashboard.

Supports:
1. Bilingual styling (English LTR and fluent Urdu RTL typography).
2. Prediction metric cards with Top-2 comparison and calibration disclaimers.
3. Grad-CAM interactive explanation view with dynamic opacity blending.
4. Structured agronomic advisory tabs with institutional citation links.
5. Follow-up conversational Q&A interface with scope guardrails.
"""

import html
from typing import Dict, Any, List, Optional
import numpy as np
from PIL import Image
import streamlit as st

from src.explainability.gradcam import generate_overlay
from src.rag.generator import StructuredAdvisory, GroundedAdvisoryGenerator
from src.vision.quality_gate import QualityCheckResult
from src.vision.ood_detector import OODAssessment
from src.vision.safety_rules import (
    DifferentialDiagnosis,
    AsymmetricSafetyAlert,
    build_differential_diagnosis,
    evaluate_asymmetric_safety_alerts,
    IPM_SAFETY_NOTICE_EN,
    IPM_SAFETY_NOTICE_UR,
)


def escape_html(value: Any) -> str:
    """Safely escape dynamic values before interpolation inside unsafe_allow_html blocks."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def inject_custom_css(language: str = "en") -> None:
    """Inject responsive custom CSS styling with bilingual typography and RTL support."""
    is_urdu = (language == "ur")

    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Nastaliq+Urdu:wght@400;600;700&display=swap');

    /* Global Typography */
    html, body, [class*="css"] {{
        font-family: {"'Noto Nastaliq Urdu', 'Segoe UI', Tahoma, sans-serif" if is_urdu else "'Inter', -apple-system, BlinkMacSystemFont, sans-serif"};
        {"direction: rtl !important; text-align: right !important;" if is_urdu else "direction: ltr; text-align: left;"}
    }}

    /* Title and Subtitle */
    .app-header-title {{
        color: #1b5e20;
        font-weight: 800;
        font-size: 2.2rem;
        margin-bottom: 0.2rem;
        {"direction: rtl; text-align: right;" if is_urdu else "direction: ltr; text-align: left;"}
    }}
    .app-header-subtitle {{
        color: #455a64;
        font-size: 1.05rem;
        margin-bottom: 1.2rem;
        {"direction: rtl; text-align: right;" if is_urdu else "direction: ltr; text-align: left;"}
    }}

    /* Card styling */
    .metric-card {{
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }}
    .metric-title {{
        font-size: 0.9rem;
        color: #64748b;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }}
    .metric-value {{
        font-size: 1.6rem;
        font-weight: 700;
        color: #0f172a;
        margin: 4px 0;
    }}
    .metric-badge-high {{
        display: inline-block;
        background: #dcfce7;
        color: #15803d;
        padding: 3px 10px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
    }}
    .metric-badge-warning {{
        display: inline-block;
        background: #fef3c7;
        color: #b45309;
        padding: 3px 10px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
    }}

    /* Advisory sections */
    .advisory-box {{
        background: #ffffff;
        border-left: {"none" if is_urdu else "4px solid #16a34a"};
        border-right: {"4px solid #16a34a" if is_urdu else "none"};
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 14px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.05);
        border-top: 1px solid #f1f5f9;
        border-bottom: 1px solid #f1f5f9;
    }}
    .advisory-title {{
        font-weight: 700;
        color: #1e293b;
        font-size: 1.1rem;
        margin-bottom: 8px;
    }}

    /* Citation badge */
    .citation-tag {{
        display: inline-block;
        background: #e0f2fe;
        color: #0369a1;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 4px 4px 4px 0;
        direction: ltr !important;
        unicode-bidi: isolate !important;
    }}

    /* Disclaimer banner */
    .disclaimer-banner {{
        background: #fffbeb;
        border: 1px solid #fef3c7;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 18px;
        color: #92400e;
        font-size: 0.88rem;
        {"direction: rtl; text-align: right;" if is_urdu else "direction: ltr; text-align: left;"}
    }}

    /* Urdu text enhancements */
    .urdu-text {{
        font-family: 'Noto Nastaliq Urdu', 'Jameel Noori Nastaleeq', Arial, sans-serif !important;
        direction: rtl !important;
        text-align: right !important;
        line-height: 2.1 !important;
        font-size: 1.05rem !important;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def render_header(language: str = "en") -> None:
    """Render application header and subtitle in selected language."""
    if language == "ur":
        st.markdown(
            """
            <div class="app-header-title">🌱 کے پی سمارٹ کراپ ڈاکٹر</div>
            <div class="app-header-subtitle">
                خیبر پختونخوا کے لیے قابلِ فہم اور تصدیق شدہ زرعی تشخیصی نظام (سیب، مکئی، آلو)
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="app-header-title">🌱 KP Smart Crop Doctor</div>
            <div class="app-header-subtitle">
                Explainable, Knowledge-Grounded Agricultural Advisory System for Khyber Pakhtunkhwa (Apple, Maize, Potato)
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_disclaimer(language: str = "en") -> None:
    """Render prominent academic prototype and agricultural advisory disclaimer."""
    if language == "ur":
        st.markdown(
            """
            <div class="disclaimer-banner">
                ⚠️ <strong>ضروری انتباہ:</strong> یہ نظام زرعی تحقیق اور باغبانی کی مدد کے لیے ایک تعلیمی اور تشخیصی پروٹوٹائپ ہے۔ 
                کسی بھی کیڑے مار دوا یا کیمیائی سپرے کے عملی استعمال سے قبل اپنی تحصیل کے مقامی محکمہ زراعت توسیع (KP Agri Extension) کے افسر سے لازمی تصدیق کریں۔
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="disclaimer-banner">
                ⚠️ <strong>Decision-Support Notice:</strong> KP Smart Crop Doctor is an AI research prototype designed for agricultural decision support. 
                Before applying chemical sprays or significant crop interventions, always verify diagnoses and product registrations with your local KP Agriculture Extension officer.
            </div>
            """,
            unsafe_allow_html=True,
        )


def format_class_name(raw_name: str, language: str = "en") -> str:
    """Format raw dataset class name (e.g. 'Potato___Late_blight') into clean readable text."""
    parts = raw_name.split("___")
    crop = parts[0].replace("_", " ").replace("Corn (maize)", "Maize")
    disease = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown"

    if language == "ur":
        crop_ur_map = {
            "Apple": "سیب",
            "Corn (maize)": "مکئی",
            "Maize": "مکئی",
            "Potato": "آلو",
        }
        disease_ur_map = {
            "Apple scab": "پپڑی روگ (ایپل سکيب)",
            "Black rot": "سیاہ سڑن (بلیک راٹ)",
            "Cedar apple rust": "سیب اور صنوبر کا زنگ",
            "healthy": "صحت مند پتا",
            "Cercospora leaf spot Gray leaf spot": "سرمئی پتا دھبہ روگ (گرے لیف سپاٹ)",
            "Common rust": "عام زنگ (کامن رسٹ)",
            "Northern Leaf Blight": "شمالی پتوں کا جھلساؤ (ناردن لیف بلائٹ)",
            "Early blight": "اگیتی جھلساؤ (ارلی بلائٹ)",
            "Late blight": "پچھیتی جھلساؤ (لیٹ بلائٹ)",
        }
        clean_crop = crop_ur_map.get(crop, crop)
        clean_disease = disease_ur_map.get(disease, disease)
        return f"{clean_crop}: {clean_disease}"

    return f"{crop}: {disease.title()}"


def render_prediction_card(
    prediction_result: Dict[str, Any],
    language: str = "en",
    selected_crop: Optional[str] = None,
) -> None:
    """Render prediction metrics, confidence score, and top-2 comparison bars."""
    top1_name = prediction_result["predicted_class"]
    top1_conf = prediction_result["confidence"]
    top2_preds = prediction_result.get("top2_predictions", [])

    formatted_title = format_class_name(top1_name, language=language)
    conf_pct = top1_conf * 100.0

    is_high_conf = conf_pct >= 85.0
    badge_class = "metric-badge-high" if is_high_conf else "metric-badge-warning"
    badge_label = ("اعلیٰ اعتماد" if is_high_conf else "معتدل اعتماد") if language == "ur" else ("High Confidence" if is_high_conf else "Moderate Confidence")

    safe_title = escape_html(formatted_title)
    safe_badge_class = escape_html(badge_class)
    safe_badge_label = escape_html(badge_label)
    safe_diag_hdr = escape_html("تشخیص شدہ کیفیت" if language == "ur" else "Primary Vision Diagnosis")
    safe_softmax_note = escape_html("ماڈل کا حسابی تناسب (Softmax)" if language == "ur" else "Softmax confidence estimate")

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{safe_diag_hdr}</div>
            <div class="metric-value">{safe_title}</div>
            <div>
                <span class="{safe_badge_class}">{safe_badge_label}: {conf_pct:.1f}%</span>
                <span style="font-size: 0.8rem; color: #64748b; margin-left: 8px;">
                    {safe_softmax_note}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top-2 Comparison Section
    safe_top2_hdr = escape_html("اوّلین ۲ احتمالات (Top-2 Predictions):" if language == "ur" else "Top-2 Class Probability Comparison:")
    st.markdown(
        f"<strong>{safe_top2_hdr}</strong>",
        unsafe_allow_html=True,
    )

    for i, pred in enumerate(top2_preds):
        p_name = format_class_name(pred["class_name"], language=language)
        p_conf = pred["confidence"]
        p_pct = p_conf * 100.0

        col1, col2 = st.columns([3, 1])
        with col1:
            st.progress(min(max(p_conf, 0.0), 1.0))
        with col2:
            st.markdown(f"**{p_pct:.1f}%** - {p_name}")

    # Differential Diagnosis prompt when Top-1 and Top-2 classes are close
    diff = build_differential_diagnosis(top2_preds)
    if diff is not None:
        render_differential_diagnosis(diff, language=language)

    # Asymmetric safety & epidemic monitoring alerts (Late Blight & borderline Healthy)
    safety_alerts = evaluate_asymmetric_safety_alerts(
        prediction_result,
        selected_crop=selected_crop,
    )
    if safety_alerts:
        render_safety_alerts(safety_alerts, language=language)


def render_quality_gate_failure(
    quality_result: QualityCheckResult,
    language: str = "en",
) -> None:
    """Render readable bilingual image-quality alert and photo retake guidance."""
    is_ur = (language == "ur")
    msg = quality_result.message_ur if is_ur else quality_result.message_en
    tips = quality_result.retake_tips_ur if is_ur else quality_result.retake_tips_en
    tips_hdr = "تصویر دوبارہ لینے کی ہدایات:" if is_ur else "Recommended Photo Retake Steps:"

    st.error(f"📷 {msg}")
    tips_items = "".join(f"<li>{escape_html(t)}</li>" for t in tips)
    metrics = quality_result.metrics
    metrics_line = (
        f"Resolution: {int(metrics.get('width', 0))}x{int(metrics.get('height', 0))}px | "
        f"Sharpness (Laplacian Var): {metrics.get('blur_laplacian_var', 0.0):.1f} | "
        f"Mean Brightness: {metrics.get('mean_brightness', 0.0):.1f}/255"
    )
    st.markdown(
        f"""
        <div class="advisory-box" style="border-left-color: #d97706;">
            <strong>{escape_html(tips_hdr)}</strong>
            <ul style="margin-top: 6px; margin-bottom: 8px;">{tips_items}</ul>
            <div style="font-size: 0.8rem; color: #64748b;">{escape_html(metrics_line)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_ood_rejection(
    ood_result: OODAssessment,
    image: Optional[Image.Image] = None,
    language: str = "en",
) -> None:
    """Render explicit OOD/uncertainty abstention card and withhold spray advice."""
    is_ur = (language == "ur")
    title = ood_result.decision_label_ur if is_ur else ood_result.decision_label_en
    explanation = ood_result.explanation_ur if is_ur else ood_result.explanation_en
    ipm_note = IPM_SAFETY_NOTICE_UR if is_ur else IPM_SAFETY_NOTICE_EN

    if image is not None:
        col_img, col_msg = st.columns([1, 2])
        with col_img:
            st.image(
                image,
                caption="اپلوڈ کردہ تصویر (غیر تصدیق شدہ)" if is_ur else "Uploaded Image (Unverified Domain)",
                use_container_width=True,
            )
        with col_msg:
            st.error(f"🛑 **{title}**")
            st.warning(explanation)
            st.info(f"🛡️ {ipm_note}")
    else:
        st.error(f"🛑 **{title}**")
        st.warning(explanation)
        st.info(f"🛡️ {ipm_note}")


def render_differential_diagnosis(
    diff: DifferentialDiagnosis,
    language: str = "en",
) -> None:
    """Render Top-2 differential diagnosis card with 2 morphological field check questions."""
    is_ur = (language == "ur")
    headline = diff.headline_ur if is_ur else diff.headline_en
    questions = diff.questions_ur if is_ur else diff.questions_en
    t1 = format_class_name(diff.top1_class, language=language)
    t2 = format_class_name(diff.top2_class, language=language)

    q_html = "".join(f"<li>{escape_html(q)}</li>" for q in questions)
    st.markdown(
        f"""
        <div class="advisory-box" style="border-left-color: #ea580c; background-color: #fff7ed; margin-top: 10px;">
            <strong>🔎 {escape_html(headline)}</strong>
            <div style="font-size: 0.88rem; margin-top: 4px; color: #7c2d12;">
                <strong>1.</strong> {escape_html(t1)} ({diff.top1_prob * 100:.1f}%) &nbsp;|&nbsp;
                <strong>2.</strong> {escape_html(t2)} ({diff.top2_prob * 100:.1f}%)
            </div>
            <ul style="margin-top: 6px; margin-bottom: 4px;">{q_html}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_safety_alerts(
    alerts: List[AsymmetricSafetyAlert],
    language: str = "en",
) -> None:
    """Render asymmetric epidemic escalation and 48-hour monitoring banners."""
    is_ur = (language == "ur")
    for alert in alerts:
        title = alert.title_ur if is_ur else alert.title_en
        msg = alert.message_ur if is_ur else alert.message_en
        if alert.severity == "critical":
            st.error(f"🚨 **{title}**\n\n{msg}")
        else:
            st.warning(f"⚠️ **{title}**\n\n{msg}")


def render_gradcam_view(
    prediction_result: Dict[str, Any],
    alpha: float = 0.45,
    language: str = "en",
) -> None:
    """Render 3-column Grad-CAM explanation: Original, Heatmap, and Blended Overlay."""
    orig_img = prediction_result["original_image"]
    raw_cam = prediction_result["raw_cam"]

    # Re-blend dynamically using the user's alpha slider
    orig_np = np.array(orig_img)
    overlay_rgb, heatmap_rgb = generate_overlay(orig_np, raw_cam, alpha=alpha)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(
            orig_img,
            caption="اصل پتہ (Original Leaf)" if language == "ur" else "1. Original Leaf Image",
            use_container_width=True,
        )
    with c2:
        st.image(
            heatmap_rgb,
            caption="حرارتی نقشہ (Grad-CAM Heatmap)" if language == "ur" else "2. Grad-CAM Activation Heatmap",
            use_container_width=True,
        )
    with c3:
        st.image(
            overlay_rgb,
            caption=f"مشترکہ تصویر (Overlay, α={alpha:.2f})" if language == "ur" else f"3. Blended Heatmap Overlay (α={alpha:.2f})",
            use_container_width=True,
        )

    explanation_text = (
        "🔍 <strong>بصری وضاحت (Explainable AI):</strong> گرم رنگ (سرخ اور زرد) پتے کے ان اہم حصوں کی نشان دہی کرتے ہیں جن پر ماڈل نے بیماری کی شناخت کے لیے سب سے زیادہ توجہ مرکوز کی۔ ٹھنڈے رنگ (نیلے) غیر متعلقہ پس منظر کی عکاسی کرتے ہیں۔"
        if language == "ur"
        else "🔍 <strong>Explainable AI Inspection:</strong> Warm colors (red and yellow) highlight the primary visual features (lesions, margins, pustules) that drove the model's prediction. Cool colors (blue) represent background or unweighted leaf tissue."
    )
    st.markdown(f"<div style='font-size: 0.88rem; color: #475569; margin-top: 6px;'>{explanation_text}</div>", unsafe_allow_html=True)


def render_structured_advisory(advisory: StructuredAdvisory, language: str = "en") -> None:
    """Render grounded agricultural advisory with structured tabs and citation badges."""
    is_ur = (language == "ur")

    if advisory.status == "information_unavailable":
        refusal_msg = advisory.uncertainty_limitations or "The requested agricultural information is outside the supported KP knowledge base."
        st.warning(f"🚫 {refusal_msg}")
        return

    # Tabs for structured advisory sections
    tab_labels = (
        ["تشخیص و سبب", "اہم علامات", "علاج و تدارک", "حفاظتی تدابیر", "فصل کا مرحلہ", "سرکاری حوالہ جات"]
        if is_ur
        else ["Diagnosis & Cause", "Key Symptoms", "Management & Control", "Prevention & Sanitation", "Crop-Stage Guidance", "Institutional Citations"]
    )

    t1, t2, t3, t4, t5, t6 = st.tabs(tab_labels)

    with t1:
        st.markdown(f"### {advisory.disease}")
        cap_tier = getattr(advisory, "capability_tier", "vision_and_knowledge")
        tier_lbl = (
            ("🔬 کیمرہ + علمی رہنمائی (معاون فصل)" if is_ur else "🔬 Capability Tier: Camera + Knowledge Advisory")
            if cap_tier == "vision_and_knowledge"
            else ("📘 صرف علمی رہنمائی (تصویری تشخیص دستیاب نہیں)" if is_ur else "📘 Capability Tier: Knowledge Advisory Only (No Image Model)")
        )
        badges = getattr(advisory, "verification_badges", []) or []
        needs_ver = any("needs_official_source_verification" in b or "UNVERIFIED_LEGACY" in b for b in badges)
        ver_lbl = (
            ("⚠️ ماخذ کی سرکاری تصدیق باقی ہے (UNVERIFIED_LEGACY)" if is_ur else "⚠️ Source Status: UNVERIFIED_LEGACY (Needs Official Verification)")
            if needs_ver
            else ("✅ تصدیق شدہ سرکاری/ماہرِ زراعت ماخذ" if is_ur else "✅ Source Status: Verified / Agronomist Reviewed")
        )
        zone_txt = getattr(advisory, "agro_zone_applied", None)
        zone_html = (
            f" &nbsp;|&nbsp; <span class='citation-tag'>KP Zone: {escape_html(zone_txt)}</span>"
            if zone_txt and zone_txt != "all_kp"
            else ""
        )
        st.markdown(
            f"<div style='margin-bottom: 10px;'><span class='metric-badge-high'>{escape_html(tier_lbl)}</span> "
            f"<span class='metric-badge-warning'>{escape_html(ver_lbl)}</span>{zone_html}</div>",
            unsafe_allow_html=True,
        )
        if advisory.likely_cause:
            safe_cause_lbl = escape_html("پیتھوجن / حیاتیاتی سبب:" if is_ur else "Pathogen / Biological Cause:")
            safe_cause_val = escape_html(advisory.likely_cause)
            st.markdown(
                f"<div class='advisory-box'><strong>{safe_cause_lbl}</strong><br/>{safe_cause_val}</div>",
                unsafe_allow_html=True,
            )
        st.info(advisory.uncertainty_limitations)
        if getattr(advisory, "safety_notice", ""):
            st.warning(f"🛡️ {advisory.safety_notice}")

    with t2:
        st.markdown(f"### {'تشخیصی علامات' if is_ur else 'Diagnostic Symptoms'}")
        if advisory.key_symptoms:
            for s in advisory.key_symptoms:
                st.markdown(f"- {s}")
        else:
            st.write("تفصیلی علامات کے لیے بنیادی حوالہ ملاحظہ کریں۔" if is_ur else "Refer to primary citation for symptom checklist.")

    with t3:
        st.markdown(f"### {'مجوزہ کنٹرول اور ادویات' if is_ur else 'Recommended Management & Control'}")
        safety_banner = getattr(advisory, "safety_notice", "") or (
            IPM_SAFETY_NOTICE_UR if is_ur else IPM_SAFETY_NOTICE_EN
        )
        st.markdown(
            f"<div style='font-size: 0.85rem; color: #b45309; background-color: #fffbeb; padding: 8px 12px; border-left: 3px solid #d97706; border-radius: 4px; margin-bottom: 10px;'>⚠️ <strong>{escape_html(safety_banner)}</strong></div>",
            unsafe_allow_html=True,
        )
        if advisory.recommended_management:
            for m in advisory.recommended_management:
                st.markdown(f"- {m}")
        else:
            st.write("مقامی زرعی افسر سے تصدیق شدہ علاج معلوم کریں۔" if is_ur else "Consult local extension officer for recommended treatments.")

    with t4:
        st.markdown(f"### {'حفاظتی اقدامات اور زرعی طریقے' if is_ur else 'Preventive Cultural Practices'}")
        if advisory.prevention:
            for p in advisory.prevention:
                st.markdown(f"- {p}")
        else:
            st.write("فصلوں کا ہیر پھیر اور تصدیق شدہ بیج استعمال کریں۔" if is_ur else "Practice crop rotation and use certified seed.")

    with t5:
        st.markdown(f"### {'فصل کے نازک مراحل' if is_ur else 'Critical Crop Stages'}")
        stage_text = advisory.crop_stage_guidance or ("نم آلود مراحل کے دوران باقاعدہ نگرانی کریں۔" if is_ur else "Monitor foliage during humid vegetative and reproductive stages.")
        st.markdown(f"<div class='advisory-box'>{escape_html(stage_text)}</div>", unsafe_allow_html=True)

    with t6:
        st.markdown(f"### {'سرکاری زرعی ماخذ اور حوالہ جات' if is_ur else 'Curated Institutional Provenance Citations'}")
        safe_cite_intro = escape_html("اس مشورے کے تمام نکات درج ذیل تصدیق شدہ دستاویزات سے اخذ کیے گئے ہیں:" if is_ur else "All agronomic recommendations above are grounded strictly in the following curated institutional sources:")
        st.markdown(
            f"<p style='color: #64748b; font-size: 0.88rem;'>{safe_cite_intro}</p>",
            unsafe_allow_html=True,
        )
        for cite in advisory.source_citations:
            st.markdown(f"<span class='citation-tag'>{escape_html(cite)}</span>", unsafe_allow_html=True)


def render_followup_qa(
    generator: GroundedAdvisoryGenerator,
    context_crop: Optional[str] = None,
    context_disease: Optional[str] = None,
    language: str = "en",
    context_agro_zone: Optional[str] = None,
) -> None:
    """Render interactive follow-up Q&A assistant grounded in RAG with scope & tier guardrails."""
    is_ur = (language == "ur")
    from src.rag.retriever import infer_crop_from_query, normalize_crop_name

    st.markdown("---")
    st.markdown(
        f"### {'💬 فالو اپ زرعی سوالات پوچھیں' if is_ur else '💬 Follow-up & Knowledge-Tier Agronomic Q&A'}"
    )
    indexed_sorted = ", ".join(sorted(generator.retriever.get_indexed_crops())) or "Apple, Maize, Potato"
    st.caption(
        f"دستیاب علمی فصلیں ({indexed_sorted}) — دیگر غیر مصدقہ فصلوں پر نظام محفوظ انداز میں معذرت ظاہر کرے گا۔"
        if is_ur
        else f"Currently indexed KB crops: {indexed_sorted}. Questions outside indexed/verified bulletins will safely abstain."
    )

    # Pre-canned suggested query buttons
    suggested_queries = (
        [
            "اس بیماری کے لیے کیڑے مار ادویات کے متبادل کون سے طریقے ہیں؟",
            "کونپلیں نکلنے کے مرحلے پر کیا حفاظتی سپرے تجویز کی جاتی ہے؟",
            "گندم کے زنگ کی دوا کیا ہے؟ (غیر مصدقہ/غیر شامل فصل ٹیسٹ)",
        ]
        if is_ur
        else [
            f"What certified seed practices prevent {context_disease or 'this condition'}?",
            f"What are the organic sanitation steps for {context_crop or 'this crop'}?",
            "What fungicide cures wheat yellow rust? (Capability / Out-of-Scope Test)",
        ]
    )

    cols = st.columns(len(suggested_queries))
    selected_suggestion = None
    for idx, (col, sq) in enumerate(zip(cols, suggested_queries)):
        with col:
            if st.button(sq, key=f"sq_btn_{idx}", use_container_width=True):
                selected_suggestion = sq

    # Text input
    input_placeholder = "اپنا زرعی سوال یہاں درج کریں..." if is_ur else "Enter your agronomic question in English, Urdu, or Roman Urdu..."
    user_query = st.text_input(
        "سوال (Question):" if is_ur else "Agronomic Question:",
        value=selected_suggestion or "",
        placeholder=input_placeholder,
        key="qa_input_box",
    )

    if st.button("رہنمائی حاصل کریں" if is_ur else "Get Grounded Advisory", key="submit_qa_btn", type="primary"):
        if not user_query.strip():
            st.warning("براہ کرم سوال درج کریں۔" if is_ur else "Please enter a question.")
            return

        explicit_crop = infer_crop_from_query(user_query)
        norm_ctx_crop = normalize_crop_name(context_crop)
        if explicit_crop and norm_ctx_crop and explicit_crop != norm_ctx_crop:
            target_crop = explicit_crop
            target_disease = None
        else:
            target_crop = context_crop
            target_disease = context_disease

        with st.spinner("تصدیق شدہ علمی ذخیرے سے تلاش جاری ہے..." if is_ur else "Retrieving grounded agronomic evidence..."):
            qa_advisory = generator.generate_advisory(
                query=user_query,
                crop=target_crop,
                disease_class=target_disease,
                confidence=None,
                language=language,
                agro_zone=context_agro_zone,
            )

        if qa_advisory.status == "information_unavailable":
            st.error(f"🚫 {qa_advisory.uncertainty_limitations}")
        else:
            st.success("✅ تصدیق شدہ مشورہ حاصل ہوا:" if is_ur else "✅ Grounded Advisory Retrieved:")
            render_structured_advisory(qa_advisory, language=language)
