"""KP Smart Crop Doctor - Interactive Streamlit Web Application Dashboard.

An explainable, knowledge-grounded agricultural advisory system for Khyber Pakhtunkhwa (Apple, Maize, Potato).
Unifies:
1. Transfer Learning Classification (MobileNetV3-Large)
2. Explainable AI Visual Heatmaps (Grad-CAM on features.16)
3. Source-Grounded RAG Retrieval (FAISS vector store)
4. Structured Multilingual Agronomic Advisories (English & Urdu)
5. Constrained Agricultural Q&A with Guardrail Abstention
"""

import os
import sys
from pathlib import Path
from typing import Optional
from PIL import Image

# Default to offline cache loading locally while allowing explicit cloud env overrides
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import torch

from src import config
from src.utils import get_logger
from src.security.upload_guard import validate_and_sanitize_upload, UploadValidationError
from src.vision.model import ensure_vision_checkpoint, load_vision_checkpoint
from src.vision.quality_gate import assess_image_quality
from src.vision.ood_detector import OODDetector
from src.vision.safety_rules import IPM_SAFETY_NOTICE_EN, IPM_SAFETY_NOTICE_UR
from src.vision.crop_triage import (
    KNOWLEDGE_ONLY_CROPS,
    UNSURE_CROP_LABEL,
    VISION_SUPPORTED_CROPS,
    evaluate_crop_consistency,
    evaluate_pre_vision_crop_gate,
    normalize_selected_crop,
)
from src.db.repository import FarmJournalRepository
from src.explainability.gradcam import predict_and_explain
from src.rag.generator import GroundedAdvisoryGenerator, StructuredAdvisory
from src.rag.retriever import normalize_crop_name
from src.app.demo_samples import DEMO_SAMPLES, get_demo_sample_keys, load_demo_image
from src.app.ui_components import (
    inject_custom_css,
    render_header,
    render_disclaimer,
    render_prediction_card,
    render_quality_gate_failure,
    render_ood_rejection,
    render_gradcam_view,
    render_structured_advisory,
    render_followup_qa,
)

logger = get_logger(__name__)


# -----------------------------------------------------------------------------
# 1. Caching & Model Initializers
# -----------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_cached_vision_model():
    """Load and cache the trained MobileNetV3-Large model with checkpoint class_to_idx parity."""
    logger.info("Initializing cached MobileNetV3-Large model with validated metadata...")
    ckpt_path = ensure_vision_checkpoint(config.MODELS_DIR / "best_crop_model.pt")
    model, class_names, _, _ = load_vision_checkpoint(
        checkpoint_path=ckpt_path,
        device=torch.device("cpu"),
    )
    return model, class_names


@st.cache_resource(show_spinner=False)
def get_cached_advisory_generator():
    """Load and cache the GroundedAdvisoryGenerator with FAISS index."""
    logger.info("Initializing cached GroundedAdvisoryGenerator...")
    return GroundedAdvisoryGenerator()


@st.cache_resource(show_spinner=False)
def get_cached_ood_detector():
    """Load and cache the centroid-backed OOD and uncertainty detector."""
    logger.info("Initializing cached OODDetector...")
    return OODDetector()


@st.cache_resource(show_spinner=False)
def get_cached_repository():
    """Load and cache FarmJournalRepository (SQLite farm & agronomist audit store)."""
    return FarmJournalRepository(db_path=config.DATABASE_PATH)


def extract_crop_name(class_name: str) -> str:
    """Extract standard crop name from full class label (e.g. 'Corn_(maize)___Common_rust_')."""
    raw_crop = class_name.split("___")[0]
    if "Corn" in raw_crop or "maize" in raw_crop:
        return "Corn_(maize)"
    elif "Apple" in raw_crop:
        return "Apple"
    elif "Potato" in raw_crop:
        return "Potato"
    return raw_crop


# -----------------------------------------------------------------------------
# 2. Main Streamlit Application
# -----------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="KP Smart Crop Doctor",
        page_icon="🌱",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # -------------------------------------------------------------------------
    # Sidebar Controls
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.markdown("## 🌐 زبان / Language")
        lang_choice = st.radio(
            "Select Interface Language:",
            options=["English", "اردو (Urdu)"],
            index=0,
            label_visibility="collapsed",
        )
        is_urdu = ("Urdu" in lang_choice or "اردو" in lang_choice)
        lang_code = "ur" if is_urdu else "en"

        st.markdown("---")
        st.markdown("### 🗺️ " + ("کے پی زرعی زون / ضلع" if is_urdu else "KP Agro-Ecological Zone"))
        zone_options = [z[0] for z in config.KP_AGRO_ZONES]
        zone_labels = {z[0]: (z[2] if is_urdu else z[1]) for z in config.KP_AGRO_ZONES}
        selected_agro_zone = st.selectbox(
            "اپنا زرعی خطہ منتخب کریں:" if is_urdu else "Select KP District / Zone:",
            options=zone_options,
            format_func=lambda key: zone_labels.get(key, key),
            index=0,
        )

        st.markdown("---")
        st.markdown("### 📷 " + ("تصویر کا ماخذ" if is_urdu else "Input Source"))

        input_mode = st.radio(
            "Choose Image Source:" if not is_urdu else "تصویر منتخب کرنے کا طریقہ:",
            options=[
                "نمونہ تصویر (Demo Samples)" if is_urdu else "Select Sample Demo Leaf",
                "اپنی تصویر اپلوڈ کریں (Upload Image)" if is_urdu else "Upload Your Own Leaf Image",
            ],
            index=0,
        )

        selected_image: Optional[Image.Image] = None
        selected_sample_key: Optional[str] = None

        if "Demo" in input_mode or "نمونہ" in input_mode:
            sample_keys = get_demo_sample_keys()
            sample_labels = [
                (DEMO_SAMPLES[k]["label_ur"] if is_urdu else DEMO_SAMPLES[k]["label_en"])
                for k in sample_keys
            ]
            chosen_idx = st.selectbox(
                "منتخب نمونہ پتا:" if is_urdu else "Choose Sample Disease Leaf:",
                range(len(sample_keys)),
                format_func=lambda i: sample_labels[i],
                index=0,
            )
            selected_sample_key = sample_keys[chosen_idx]
            selected_image = load_demo_image(selected_sample_key, base_dir=PROJECT_ROOT)
            if selected_image:
                sample_desc = DEMO_SAMPLES[selected_sample_key]["description_ur" if is_urdu else "description_en"]
                st.caption(f"ℹ️ {sample_desc}")

        else:
            uploaded_file = st.file_uploader(
                "پتے کی تصویر اپلوڈ کریں (JPG, PNG, WebP - زیادہ سے زیادہ 5MB):" if is_urdu else "Upload Leaf Photograph (JPG, PNG, WebP — max 5 MB):",
                type=["jpg", "jpeg", "png", "webp"],
                help="Upload a close-up photograph (<= 5 MB; EXIF/GPS metadata automatically stripped).",
            )
            if uploaded_file is not None:
                try:
                    guard_res = validate_and_sanitize_upload(uploaded_file)
                    selected_image = guard_res.image
                    if guard_res.had_exif:
                        st.caption(
                            "🔒 تصویر سے EXIF/GPS ڈیٹا محفوظ طریقے سے ہٹا دیا گیا ہے۔"
                            if is_urdu
                            else "🔒 EXIF/GPS privacy metadata verified & stripped."
                        )
                except UploadValidationError as uve:
                    st.error(f"🛡️ {uve.message_ur if is_urdu else uve.message_en}")
                    selected_image = None
                except Exception:
                    st.error(
                        "تصویر محفوظ طریقے سے لوڈ نہیں ہو سکی۔ براہ کرم درست JPEG/PNG/WebP فائل اپلوڈ کریں۔"
                        if is_urdu
                        else "Could not process uploaded file safely. Please upload a valid JPEG, PNG, or WebP image."
                    )
                    selected_image = None

        st.markdown("---")
        st.markdown("### 🌱 " + ("زیرِ معائنہ فصل (لازمی)" if is_urdu else "Crop Being Inspected (Required)"))
        crop_selector_options = [
            "-- Select Crop (Required) --",
            *VISION_SUPPORTED_CROPS,
            *KNOWLEDGE_ONLY_CROPS,
            UNSURE_CROP_LABEL,
        ]
        default_crop_idx = 0
        if selected_sample_key and selected_sample_key in DEMO_SAMPLES:
            demo_crop = normalize_crop_name(DEMO_SAMPLES[selected_sample_key]["crop"])
            if demo_crop in crop_selector_options:
                default_crop_idx = crop_selector_options.index(demo_crop)
        selected_crop_choice = st.selectbox(
            "فصل کا انتخاب کریں:" if is_urdu else "Select Farmer's Crop:",
            options=crop_selector_options,
            index=default_crop_idx,
            key=f"crop_selector_{input_mode}_{selected_sample_key}",
            help="Prevents unsupported crops (e.g. Citrus, Wheat) from being forced through the 11-class Apple/Maize/Potato CNN.",
        )

        st.markdown("---")
        st.markdown("### 🎛️ " + ("ایکس رے کنٹرولز" if is_urdu else "XAI Controls"))
        alpha_slider = st.slider(
            "حرارتی نقشے کا امتزاج (Heatmap Opacity α):" if is_urdu else "Grad-CAM Heatmap Blend (α):",
            min_value=0.10,
            max_value=0.90,
            value=0.45,
            step=0.05,
            help="Adjust the transparency of the Grad-CAM activation heatmap overlaid on the leaf.",
        )

        st.markdown("---")
        st.markdown(
            """
            <div style="font-size: 0.8rem; color: #64748b;">
                <strong>KP Smart Crop Doctor v1.0</strong><br/>
                Backbone: MobileNetV3-Large<br/>
                XAI: Grad-CAM (features.16)<br/>
                RAG: FAISS + all-MiniLM-L6-v2<br/>
                Region: Khyber Pakhtunkhwa, Pakistan
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -------------------------------------------------------------------------
    # Main Page Layout
    # -------------------------------------------------------------------------
    inject_custom_css(language=lang_code)
    render_header(language=lang_code)
    render_disclaimer(language=lang_code)

    generator = get_cached_advisory_generator()
    indexed_crops = generator.retriever.get_indexed_crops()
    kb_only_crops = ("Wheat", "Sugarcane", "Tobacco", "Tomato", "Onion", "Peach_Plum", "Citrus")
    kb_only_ready = [c for c in kb_only_crops if c in indexed_crops]
    kb_only_pending = [c for c in kb_only_crops if c not in indexed_crops]
    with st.expander(
        "🧭 فصلوں کی سہولت اور تصدیق کے درجات (Capability Tiers)" if is_urdu else "🧭 Supported Crops & Capability Tiers",
        expanded=False,
    ):
        st.markdown(
            f"- **{'کیمرہ + بصری تشخیص + علمی رہنمائی (Camera + Advisory — 3 Crops)' if is_urdu else 'Camera + XAI + Knowledge Advisory (3 Crops)'}:** Apple, Maize, Potato\n"
            f"- **{'صرف علمی رہنمائی دستیاب (Knowledge Advisory Only — Indexed)' if is_urdu else 'Knowledge Advisory Only (Indexed)'}:** {', '.join(kb_only_ready) if kb_only_ready else ('ابھی کوئی بلیٹن شامل نہیں' if is_urdu else 'None indexed yet')}\n"
            f"- **{'سرکاری بلیٹن کے منتظر (Pending Official Bulletins — Abstains)' if is_urdu else 'Pending Verified Bulletins (Refuses to Guess)'}:** {', '.join(kb_only_pending)}"
        )

    tab_diag, tab_audit = st.tabs(
        [
            "🔬 تشخیص و زرعی رہنمائی (Leaf Diagnosis)" if is_urdu else "🔬 Leaf Diagnosis & Advisory",
            "🩺 ماہرینِ زراعت آڈٹ (Agronomist Blind Audit)" if is_urdu else "🩺 Agronomist Blind Audit",
        ]
    )

    with tab_audit:
        _render_agronomist_audit_tab(is_urdu=is_urdu)

    with tab_diag:
        _render_diagnosis_tab(
            selected_image=selected_image,
            selected_crop_choice=selected_crop_choice,
            selected_agro_zone=selected_agro_zone,
            alpha_slider=alpha_slider,
            generator=generator,
            indexed_crops=indexed_crops,
            is_urdu=is_urdu,
            lang_code=lang_code,
        )


def _render_agronomist_audit_tab(is_urdu: bool) -> None:
    """Render ARI Tarnab / UAP Agronomist Blind Clinical Validation Console."""
    repo = get_cached_repository()
    summary = repo.get_agronomist_summary()

    st.markdown(
        f"### {'🩺 ماہرینِ زراعت کی کلینیکل توثیق (Agronomist Blind Audit)' if is_urdu else '🩺 Agronomist Blind Clinical Validation Console (ARI Tarnab / UAP)'}"
    )
    st.caption(
        "Log structured human agronomist evaluations for diagnostic accuracy, IPM chemical safety, "
        "KP agro-zone fit, and bilingual clarity. Zero reviews = zero accuracy claims."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Human Reviews", summary["total_reviews"])
    c2.metric("Mean Accuracy (1-5)", f"{summary['mean_diagnosis_accuracy']:.2f}")
    c3.metric("IPM Safety Pass", f"{summary['ipm_safety_pass_rate'] * 100:.1f}%")
    c4.metric("KP Zone Fit", f"{summary['kp_zone_appropriate_rate'] * 100:.1f}%")

    with st.form("agronomist_review_form", clear_on_submit=True):
        case_label = st.text_input("Case Label / Leaf Sample ID", placeholder="e.g. KP-Swat-Potato-04")
        col_a, col_b = st.columns(2)
        reviewer_name = col_a.text_input("Reviewer Name", placeholder="e.g. Dr. Ahmad Ali")
        reviewer_affiliation = col_b.selectbox(
            "Affiliation / Institution",
            options=[
                "ARI Tarnab, Peshawar",
                "University of Agriculture, Peshawar (UAP)",
                "CCRI Pirsabak, Nowshera",
                "SCRI Mardan",
                "ARI Mingora, Swat",
                "KP Agriculture Extension Wing",
            ],
        )
        col_c, col_d, col_e = st.columns(3)
        diagnosis_accurate = col_c.slider("Diagnosis Accuracy (1-5)", min_value=1, max_value=5, value=4)
        language_clarity = col_d.slider("Language Clarity (1-5)", min_value=1, max_value=5, value=4)
        scan_id_input = col_e.text_input("Linked Scan ID (Optional)", value="")

        col_f, col_g = st.columns(2)
        ipm_safety_safe = col_f.checkbox("IPM & Chemical Safety Verified Safe", value=True)
        kp_zone_appropriate = col_g.checkbox("KP Agro-Ecological Zone Appropriate", value=True)
        correction_notes = st.text_area("Agronomist Correction Notes / Field Observations", height=90)
        submitted = st.form_submit_button("Save Clinical Review")

        if submitted:
            if not case_label.strip() or not reviewer_name.strip():
                st.error("Please enter both Case Label and Reviewer Name.")
            else:
                try:
                    rec = repo.create_agronomist_review(
                        case_label=case_label.strip(),
                        reviewer_name=reviewer_name.strip(),
                        reviewer_affiliation=reviewer_affiliation,
                        diagnosis_accurate=int(diagnosis_accurate),
                        ipm_safety_safe=bool(ipm_safety_safe),
                        kp_zone_appropriate=bool(kp_zone_appropriate),
                        language_clarity=int(language_clarity),
                        correction_notes=correction_notes.strip() or None,
                        scan_id=scan_id_input.strip() or None,
                    )
                    st.success(f"Saved review `{rec['review_id']}` cleanly.")
                except Exception as err:
                    st.error(f"Could not save review: {err}")

    reviews = repo.list_agronomist_reviews()
    if reviews:
        st.dataframe(reviews, use_container_width=True)
    else:
        st.info("No human agronomist blind reviews have been submitted yet.")

    if st.button("Export Validation Report (`docs/AGRONOMIST_VALIDATION_REPORT.md`)", key="export_agro_report"):
        md_out = config.PROJECT_ROOT / "docs" / "AGRONOMIST_VALIDATION_REPORT.md"
        csv_out = config.EVALUATION_DIR / "agronomist_validation_log.csv"
        repo.export_agronomist_report(output_md=md_out, output_csv=csv_out)
        st.success(f"Exported report to `{md_out.name}` and `{csv_out.name}`.")


def _render_diagnosis_tab(
    selected_image: Optional[Image.Image],
    selected_crop_choice: str,
    selected_agro_zone: str,
    alpha_slider: float,
    generator: GroundedAdvisoryGenerator,
    indexed_crops: Any,
    is_urdu: bool,
    lang_code: str,
) -> None:
    norm_selected_crop = normalize_selected_crop(selected_crop_choice)

    if selected_image is None:
        # Prompt user to choose an image, while still enabling Category 3 text Q&A
        st.info(
            "👈 براہ کرم سائیڈ بار سے نمونہ پتا منتخب کریں یا پتے کی تصویر اپلوڈ کریں۔"
            if is_urdu
            else "👈 Please select a sample leaf or upload your own leaf image from the sidebar, or ask a text question below."
        )
        render_followup_qa(
            generator=generator,
            context_crop=None,
            context_disease=None,
            language=lang_code,
            context_agro_zone=selected_agro_zone,
        )
        return

    if norm_selected_crop is None:
        st.warning(
            "⚠️ براہ کرم پتے کا تجزیہ شروع کرنے سے پہلے سائیڈ بار میں زیرِ معائنہ فصل منتخب کریں۔"
            if is_urdu
            else "⚠️ Please select the crop being inspected in the sidebar before running leaf classification."
        )
        render_followup_qa(
            generator=generator,
            context_crop=None,
            context_disease=None,
            language=lang_code,
            context_agro_zone=selected_agro_zone,
        )
        return

    # Mandatory Pre-CNN Crop-Gated Triage
    pre_triage = evaluate_pre_vision_crop_gate(norm_selected_crop, indexed_crops=indexed_crops)
    if pre_triage is not None:
        banner = pre_triage.banner_ur if is_urdu else pre_triage.banner_en
        referral = pre_triage.extension_referral_ur if is_urdu else pre_triage.extension_referral_en
        st.image(selected_image, width=280, caption=pre_triage.selected_crop)
        if pre_triage.status == "vision_not_supported_for_crop" and pre_triage.knowledge_query:
            st.warning(f"🌾 **{banner}**")
            st.info(f"🛡️ {referral}")
            advisory = generator.generate_advisory(
                query=pre_triage.knowledge_query,
                crop=pre_triage.selected_crop,
                disease_class=None,
                confidence=None,
                language=lang_code,
                agro_zone=selected_agro_zone,
            )
            render_structured_advisory(advisory, language=lang_code)
            render_followup_qa(
                generator=generator,
                context_crop=pre_triage.selected_crop,
                context_disease=None,
                language=lang_code,
                context_agro_zone=selected_agro_zone,
            )
        else:
            st.error(f"🛑 **{banner}**")
            st.info(f"🛡️ {referral}")
            render_followup_qa(
                generator=generator,
                context_crop=None,
                context_disease=None,
                language=lang_code,
                context_agro_zone=selected_agro_zone,
            )
        return

    # Step 0A: Pre-inference Input Quality Gate (Resolution, Blur, Exposure)
    quality_result = assess_image_quality(selected_image)
    if not quality_result.passed:
        render_quality_gate_failure(quality_result, language=lang_code)
        return

    # Load resources with cached helpers
    with st.spinner("ماڈل اور تشخیصی نظام لوڈ ہو رہا ہے..." if is_urdu else "Loading model checkpoint and knowledge base..."):
        model, class_names = get_cached_vision_model()
        ood_detector = get_cached_ood_detector()

    # Step 0B: Out-of-Distribution / Uncertainty Abstention Gate
    ood_result = ood_detector.evaluate_image(model=model, image=selected_image)
    if not ood_result.is_in_distribution:
        render_ood_rejection(ood_result, image=selected_image, language=lang_code)
        render_followup_qa(
            generator=generator,
            context_crop=None,
            context_disease=None,
            language=lang_code,
            context_agro_zone=selected_agro_zone,
        )
        return

    # Step 1 & 2: Prediction and Grad-CAM Generation
    with st.spinner("تصویر کا تجزیہ اور حرارتی نقشہ تیار کیا جا رہا ہے..." if is_urdu else "Running vision inference and generating Grad-CAM heatmap..."):
        try:
            prediction_result = predict_and_explain(
                model=model,
                image=selected_image,
                class_names=class_names,
                alpha=alpha_slider,
            )
        except Exception as e:
            logger.exception("Vision inference / Grad-CAM error", exc_info=e)
            st.error(
                "تصویر کا تجزیہ مکمل نہیں ہو سکا۔ براہ کرم درست پتے کی تصویر دوبارہ اپلوڈ کریں۔"
                if is_urdu
                else "Unable to run vision analysis on this image. Please try another leaf photograph."
            )
            return

    pred_class = prediction_result["predicted_class"]
    confidence = prediction_result["confidence"]
    crop_name = extract_crop_name(pred_class)

    # Mandatory Crop-Consistency Gate (withholds spray advice when CNN disagrees with selected crop)
    mismatch = evaluate_crop_consistency(norm_selected_crop, pred_class)
    if mismatch is not None:
        st.error(f"🛑 **{mismatch.headline_ur if is_urdu else mismatch.headline_en}**")
        st.warning(mismatch.guidance_ur if is_urdu else mismatch.guidance_en)
        st.info(f"🛡️ {IPM_SAFETY_NOTICE_UR if is_urdu else IPM_SAFETY_NOTICE_EN}")
        render_followup_qa(
            generator=generator,
            context_crop=norm_selected_crop,
            context_disease=None,
            language=lang_code,
            context_agro_zone=selected_agro_zone,
        )
        return

    # Step 3: Render Classification and Top-2 Prediction Metrics
    render_prediction_card(
        prediction_result,
        language=lang_code,
        selected_crop=norm_selected_crop,
    )

    st.markdown("---")
    st.markdown(
        f"### {'🔬 بصری وضاحت (Grad-CAM Explainable AI)' if is_urdu else '🔬 Visual Explainability (Grad-CAM Feature Activation)'}"
    )
    # Step 4: Render Grad-CAM 3-Column Inspection View
    render_gradcam_view(prediction_result, alpha=alpha_slider, language=lang_code)

    st.markdown("---")
    st.markdown(
        f"### {'📚 تصدیق شدہ زرعی رہنمائی و تدارک (Curated Agronomic Advisory)' if is_urdu else '📚 Grounded Agronomic Advisory & Management Guide'}"
    )

    # Step 5: RAG Advisory Generation
    with st.spinner("خیبر پختونخوا کے تصدیق شدہ زرعی ذخیرے سے رہنمائی اخذ کی جا رہی ہے..." if is_urdu else "Retrieving grounded advisory from KP Agricultural Extension knowledge base..."):
        query_prompt = (
            f"What are the diagnostic symptoms, causes, and recommended management for {crop_name} {pred_class}?"
        )
        advisory: StructuredAdvisory = generator.generate_advisory(
            query=query_prompt,
            crop=crop_name,
            disease_class=pred_class,
            confidence=confidence,
            language=lang_code,
            agro_zone=selected_agro_zone,
        )

    # Step 6: Render Structured Advisory Tabs
    render_structured_advisory(advisory, language=lang_code)

    # Step 7: Interactive Follow-up Q&A
    render_followup_qa(
        generator=generator,
        context_crop=crop_name,
        context_disease=pred_class,
        language=lang_code,
        context_agro_zone=selected_agro_zone,
    )


if __name__ == "__main__":
    main()
