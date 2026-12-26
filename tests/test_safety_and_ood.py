"""Regression and unit tests for Fix #4 clinical safety layers (ISS-01, ISS-02, ISS-07).

Covers:
1. Pre-inference input image quality gate (blur, darkness, overexposure, size).
2. Out-of-distribution (OOD) / uncertainty abstention ("Uncertain / Unsupported Crop — Do Not Spray Blindly").
3. Top-2 Differential Diagnosis prompt with 2 morphological check questions (Maize GLS vs NLB).
4. Asymmetric safety escalation (Potato Late Blight & borderline Healthy 48h check).
5. Bilingual IPM-first and extension-officer verification notices in StructuredAdvisory.
"""

from pathlib import Path
import numpy as np
import pytest
from PIL import Image, ImageFilter

from src import config
from src.app.demo_samples import DEMO_SAMPLES, load_demo_image
from src.vision.model import load_vision_checkpoint
from src.vision.quality_gate import assess_image_quality
from src.vision.ood_detector import (
    DEFAULT_CENTROIDS_PATH,
    OODDetector,
    UNCERTAIN_OOD_LABEL_EN,
    UNCERTAIN_OOD_LABEL_UR,
)
from src.vision.safety_rules import (
    IPM_SAFETY_NOTICE_EN,
    IPM_SAFETY_NOTICE_UR,
    build_differential_diagnosis,
    evaluate_asymmetric_safety_alerts,
)
from src.rag.generator import GroundedAdvisoryGenerator
from src.rag.translator import AgriculturalTranslator


@pytest.fixture(scope="module")
def vision_model_and_ood():
    """Load unmodified trained MobileNetV3-Large checkpoint and calibrated OOD detector."""
    model, class_names, _, _ = load_vision_checkpoint(
        checkpoint_path=config.MODELS_DIR / "best_crop_model.pt"
    )
    ood = OODDetector(centroids_path=DEFAULT_CENTROIDS_PATH)
    return model, class_names, ood


# =============================================================================
# 1. Input Image Quality Gate (ISS-02)
# =============================================================================


def test_quality_gate_rejects_blurry_dark_overexposed_and_small_images():
    """Verify unreadable leaf photos are rejected with actionable EN/UR retake guidance."""
    sample = load_demo_image("potato_early_blight")
    assert sample is not None

    # Blurry image
    blurry = sample.filter(ImageFilter.GaussianBlur(radius=5))
    res_blur = assess_image_quality(blurry)
    assert res_blur.passed is False
    assert "blurry" in res_blur.reasons
    assert len(res_blur.retake_tips_en) >= 1
    assert len(res_blur.retake_tips_ur) >= 1

    # Severely dark image
    dark = Image.fromarray(np.full((256, 256, 3), 12, dtype=np.uint8))
    res_dark = assess_image_quality(dark)
    assert res_dark.passed is False
    assert "too_dark" in res_dark.reasons

    # Washed-out / overexposed glare image
    glare = Image.fromarray(np.full((256, 256, 3), 252, dtype=np.uint8))
    res_glare = assess_image_quality(glare)
    assert res_glare.passed is False
    assert "overexposed" in res_glare.reasons

    # Too-small thumbnail
    tiny = sample.resize((64, 64), Image.Resampling.BILINEAR)
    res_tiny = assess_image_quality(tiny)
    assert res_tiny.passed is False
    assert "too_small" in res_tiny.reasons


def test_quality_gate_passes_all_11_demo_samples():
    """All 11 curated clean reference images must pass quality checks."""
    for sample_key in DEMO_SAMPLES:
        img = load_demo_image(sample_key)
        assert img is not None
        res = assess_image_quality(img)
        assert res.passed is True, f"Demo sample '{sample_key}' unexpectedly failed quality gate: {res.reasons} {res.metrics}"


# =============================================================================
# 2. Out-of-Distribution / Uncertainty Abstention (ISS-01)
# =============================================================================


def test_ood_detector_flags_synthetic_non_leaf_inputs(vision_model_and_ood):
    """Non-leaf / synthetic out-of-distribution inputs must be blocked cleanly without spray advice.

    - High-frequency random noise & solid non-leaf textures are rejected directly by OODDetector.
    - Smooth olive-tan vertical sine `stripes` mimic maize venation at low blur variance under
      v2 (320x320) and are blocked upstream by the sequential `quality_gate -> OODDetector`
      production safety pipeline (`quality_gate` rejects with reason `'blurry'`).
    """
    model, _, ood = vision_model_and_ood
    assert DEFAULT_CENTROIDS_PATH.exists()
    assert ood.centroids is not None and ood.centroids.shape == (11, 960)

    rng = np.random.default_rng(7)
    direct_ood_images = [
        Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)),
        Image.fromarray(np.full((256, 256, 3), [30, 80, 200], dtype=np.uint8)),
    ]

    for img in direct_ood_images:
        assessment = ood.evaluate_image(model, img)
        assert assessment.is_in_distribution is False
        assert assessment.status == "uncertain_or_ood"
        assert assessment.decision_label_en == UNCERTAIN_OOD_LABEL_EN
        assert assessment.decision_label_ur == UNCERTAIN_OOD_LABEL_UR
        assert len(assessment.reasons) >= 1

    stripes = Image.fromarray(
        (np.sin(np.linspace(0, 40, 256))[None, :, None] * 60 + np.array([160, 150, 40]))
        .clip(0, 255)
        .astype(np.uint8)
        .repeat(256, axis=0)
    )
    q_stripes = assess_image_quality(stripes)
    ood_stripes = ood.evaluate_image(model, stripes)
    # Sequential production safety pipeline must reject `stripes` (via quality_gate and/or OOD)
    assert (not q_stripes.passed) or (not ood_stripes.is_in_distribution)
    assert not q_stripes.passed
    assert "blurry" in q_stripes.reasons


def test_ood_detector_centroid_distance_and_close_pair_logic():
    """Verify embedding-distance rejection vs. close 2-class in-distribution differential passage."""
    centroids = np.eye(3, dtype=np.float32)
    detector = OODDetector(centroids=centroids, centroid_class_names=["A", "B", "C"])

    # Case 1: Artificially confident softmax (0.72) with orthogonal OOD embedding -> REJECT
    ood_logits = np.array([2.2, 0.8, 0.5], dtype=np.float32)  # energy ~ -2.6 > -4.2
    orth_emb = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    # Build an orthogonal 3-D unit vector (actually 1/sqrt(3) gives cos_dist ~ 0.423, use negative axis for dist > 1)
    orth_emb = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    res_ood = detector.score_tensors(logits=ood_logits, embedding=orth_emb)
    assert res_ood.is_in_distribution is False
    assert "high_centroid_distance" in res_ood.reasons

    # Case 2: Close 2-class tie (54% vs 44%) with strong negative energy and small centroid dist -> PASS to Differential Diagnosis
    tie_logits = np.array([5.6, 5.4, -2.0], dtype=np.float32)  # p1~0.55, p2~0.45, energy~-6.2
    near_emb = np.array([0.95, 0.30, 0.0], dtype=np.float32)  # cos_dist ~ 0.046
    res_tie = detector.score_tensors(logits=tie_logits, embedding=near_emb)
    assert res_tie.is_in_distribution is True
    assert res_tie.margin < 0.25


def test_ood_detector_accepts_all_11_demo_samples(vision_model_and_ood):
    """All 11 curated in-domain PlantVillage demo samples must pass OOD gating."""
    model, _, ood = vision_model_and_ood
    for sample_key in DEMO_SAMPLES:
        img = load_demo_image(sample_key)
        assessment = ood.evaluate_image(model, img)
        assert assessment.is_in_distribution is True, (
            f"Demo sample '{sample_key}' was wrongly flagged as OOD: {assessment.to_dict()}"
        )


# =============================================================================
# 3. Top-2 Differential Diagnosis & Asymmetric Safety Rules (ISS-01, ISS-07)
# =============================================================================


def test_differential_diagnosis_maize_gls_vs_nlb():
    """Close GLS vs NLB margin (<0.25) triggers 2 bilingual visual check questions."""
    top2 = [
        {"class_name": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "confidence": 0.54},
        {"class_name": "Corn_(maize)___Northern_Leaf_Blight", "confidence": 0.41},
    ]
    diff = build_differential_diagnosis(top2, margin_threshold=0.25)
    assert diff is not None
    assert len(diff.questions_en) == 2
    assert len(diff.questions_ur) == 2
    assert "Gray Leaf Spot" in diff.questions_en[0]
    assert "Northern Leaf Blight" in diff.questions_en[0]

    # Confident gap (>=0.25) requires no differential confusion alert
    confident_top2 = [
        {"class_name": "Potato___Early_blight", "confidence": 0.88},
        {"class_name": "Potato___Late_blight", "confidence": 0.08},
    ]
    assert build_differential_diagnosis(confident_top2, margin_threshold=0.25) is None


def test_asymmetric_safety_alerts_late_blight_and_borderline_healthy():
    """Verify Late Blight escalation (>=10%) and borderline healthy 48h monitoring rule."""
    # Non-primary Late Blight signal at 14%
    pred_potato = {
        "predicted_class": "Potato___Early_blight",
        "confidence": 0.81,
        "top2_predictions": [
            {"class_name": "Potato___Early_blight", "confidence": 0.81},
            {"class_name": "Potato___Late_blight", "confidence": 0.14},
        ],
        "all_predictions": {
            "Potato___Early_blight": 0.81,
            "Potato___Late_blight": 0.14,
            "Potato___healthy": 0.05,
        },
    }
    alerts = evaluate_asymmetric_safety_alerts(pred_potato)
    assert any(a.rule_id == "late_blight_escalation" and a.severity == "critical" for a in alerts)

    # Borderline healthy output (e.g. 82% healthy with 14% runner-up)
    pred_healthy_borderline = {
        "predicted_class": "Potato___healthy",
        "confidence": 0.82,
        "top2_predictions": [
            {"class_name": "Potato___healthy", "confidence": 0.82},
            {"class_name": "Potato___Late_blight", "confidence": 0.14},
        ],
        "all_predictions": {
            "Potato___healthy": 0.82,
            "Potato___Late_blight": 0.14,
        },
    }
    alerts_h = evaluate_asymmetric_safety_alerts(pred_healthy_borderline)
    rule_ids = {a.rule_id for a in alerts_h}
    assert "healthy_borderline_monitoring" in rule_ids
    assert "late_blight_escalation" in rule_ids

    # Rock-solid healthy output should not emit borderline panic alert
    pred_healthy_clean = {
        "predicted_class": "Apple___healthy",
        "confidence": 0.998,
        "top2_predictions": [
            {"class_name": "Apple___healthy", "confidence": 0.998},
            {"class_name": "Apple___Apple_scab", "confidence": 0.002},
        ],
        "all_predictions": {
            "Apple___healthy": 0.998,
            "Apple___Apple_scab": 0.002,
        },
    }
    assert evaluate_asymmetric_safety_alerts(pred_healthy_clean) == []

    # Rock-solid Potato healthy with negligible 0.08% Late Blight runner-up must not panic-escalate
    pred_potato_healthy_clean = {
        "predicted_class": "Potato___healthy",
        "confidence": 0.9991,
        "top2_predictions": [
            {"class_name": "Potato___healthy", "confidence": 0.9991},
            {"class_name": "Potato___Late_blight", "confidence": 0.0008},
        ],
        "all_predictions": {
            "Potato___healthy": 0.9991,
            "Potato___Late_blight": 0.0008,
            "Apple___healthy": 0.0001,
        },
    }
    assert evaluate_asymmetric_safety_alerts(pred_potato_healthy_clean) == []


def test_bilingual_ipm_safety_notice_in_advisory():
    """Grounded advisories in EN and offline UR must embed IPM-first & extension notice."""
    generator = GroundedAdvisoryGenerator(
        translator=AgriculturalTranslator(enable_online=False)
    )
    adv_en = generator.generate_advisory(
        query="What are symptoms and control for potato early blight?",
        crop="Potato",
        disease_class="Potato___Early_blight",
        confidence=0.95,
        language="en",
    )
    assert adv_en.status == "grounded"
    assert "IPM" in adv_en.safety_notice
    assert "Extension Officer" in adv_en.safety_notice
    assert adv_en.safety_notice == IPM_SAFETY_NOTICE_EN

    adv_ur = generator.generate_advisory(
        query="آلو کے اگیتی جھلساؤ کی علامات اور علاج",
        crop="Potato",
        disease_class="Potato___Early_blight",
        confidence=0.95,
        language="ur",
    )
    assert adv_ur.status == "grounded"
    assert adv_ur.safety_notice == IPM_SAFETY_NOTICE_UR


def test_predict_and_explain_list_format_safety_integration(vision_model_and_ood):
    """Verify evaluate_asymmetric_safety_alerts consumes real predict_and_explain list output."""
    from src.explainability.gradcam import predict_and_explain

    model, class_names, _ = vision_model_and_ood
    img = load_demo_image("potato_late_blight")
    pred_res = predict_and_explain(model=model, image=img, class_names=class_names)
    assert isinstance(pred_res["all_predictions"], list)

    alerts = evaluate_asymmetric_safety_alerts(pred_res)
    assert any(a.rule_id == "late_blight_escalation" for a in alerts)


def test_late_blight_escalation_respects_selected_crop():
    """Potato Late Blight alert fires ONLY for Potato or un-gated (None), never confirmed Maize/Apple."""
    maize_pred_with_lb_runnerup = {
        "predicted_class": "Corn_(maize)___Northern_Leaf_Blight",
        "confidence": 0.765,
        "top2_predictions": [
            {"class_name": "Corn_(maize)___Northern_Leaf_Blight", "confidence": 0.765},
            {"class_name": "Potato___Late_blight", "confidence": 0.145},
        ],
        "all_predictions": {
            "Corn_(maize)___Northern_Leaf_Blight": 0.765,
            "Potato___Late_blight": 0.145,
        },
    }

    # Un-gated (omitted) or explicit Potato allows Late Blight escalation
    ungated_alerts = evaluate_asymmetric_safety_alerts(maize_pred_with_lb_runnerup, selected_crop=None)
    assert any(a.rule_id == "late_blight_escalation" for a in ungated_alerts)

    potato_alerts = evaluate_asymmetric_safety_alerts(maize_pred_with_lb_runnerup, selected_crop="Potato")
    assert any(a.rule_id == "late_blight_escalation" for a in potato_alerts)

    # Confirmed non-Potato crops MUST NOT trigger Potato Late Blight escalation
    for non_potato in ("Maize", "Corn_(maize)", "Apple", "Citrus", "Wheat"):
        scoped_alerts = evaluate_asymmetric_safety_alerts(
            maize_pred_with_lb_runnerup,
            selected_crop=non_potato,
        )
        assert not any(a.rule_id == "late_blight_escalation" for a in scoped_alerts), (
            f"late_blight_escalation wrongly fired for confirmed selected_crop={non_potato!r}"
        )
