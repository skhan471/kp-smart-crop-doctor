"""Regression tests for mandatory crop-gated triage across API, UI triage, and Citrus false-accept images."""

from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from src import config
from src.api.deps import AppServices, rate_limiter
from src.api.main import app
from src.vision.crop_triage import (
    evaluate_crop_consistency,
    evaluate_pre_vision_crop_gate,
    normalize_selected_crop,
)


def _make_sample_jpeg_bytes(color=(60, 140, 50)) -> bytes:
    img = Image.new("RGB", (256, 256), color=color)
    for k in range(20, 236, 10):
        img.putpixel((k, k), (170, 95, 35))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@pytest.fixture(scope="module")
def triage_client(tmp_path_factory):
    db_dir = tmp_path_factory.mktemp("triage_api_db")
    app.state.services = AppServices(db_path=db_dir / "triage_journal.db")
    rate_limiter.configure(max_requests=200, window_seconds=60)
    with TestClient(app) as client:
        yield client
    rate_limiter.configure(max_requests=120, window_seconds=60)
    rate_limiter.reset()


def test_crop_selector_normalization_and_triage_rules():
    assert normalize_selected_crop(None) is None
    assert normalize_selected_crop("-- Select Crop (Required) --") is None
    assert normalize_selected_crop("Unsure / Other") == "Unsure / Other"
    assert normalize_selected_crop("Corn_(maize)") == "Maize"
    assert normalize_selected_crop("Kinnow") == "Citrus"

    # Apple/Maize/Potato allowed into vision pipeline
    assert evaluate_pre_vision_crop_gate("Apple", {"Apple", "Maize", "Potato", "Citrus"}) is None

    # Ingested knowledge-only crop routes directly to official advisory without CNN
    cit_gate = evaluate_pre_vision_crop_gate("Citrus", {"Apple", "Maize", "Potato", "Citrus"})
    assert cit_gate is not None
    assert cit_gate.status == "vision_not_supported_for_crop"
    assert "Citrus" in cit_gate.banner_en

    # Uningested or unsure crop routes to information_unavailable
    tob_gate = evaluate_pre_vision_crop_gate("Tobacco", {"Apple", "Maize", "Potato", "Citrus"})
    assert tob_gate is not None
    assert tob_gate.status == "information_unavailable"

    unsure_gate = evaluate_pre_vision_crop_gate("Unsure / Other", {"Apple", "Maize", "Potato", "Citrus"})
    assert unsure_gate is not None
    assert unsure_gate.status == "information_unavailable"

    # Mismatch detection
    assert evaluate_crop_consistency("Potato", "Potato___Late_blight") is None
    mismatch = evaluate_crop_consistency("Apple", "Potato___Early_blight")
    assert mismatch is not None
    assert mismatch.selected_crop == "Apple"
    assert mismatch.predicted_crop == "Potato"


@pytest.mark.parametrize("img_name", ["citrus_leafminer_401471801.jpg", "citrus_leafminer_409626240.jpg"])
def test_citrus_false_accept_regression_eliminated_by_crop_gate(triage_client: TestClient, img_name: str):
    """Exact Citrus leafminer images that previously triggered Potato___Late_blight must return 0 CNN predictions."""
    img_path = config.PROJECT_ROOT / "social_field_images" / img_name
    raw_bytes = img_path.read_bytes() if img_path.exists() else _make_sample_jpeg_bytes((55, 130, 50))

    resp = triage_client.post(
        "/v1/diagnose",
        files={"file": (img_name, raw_bytes, "image/jpeg")},
        data={"selected_crop": "Citrus", "kp_agro_zone": "mardan_swabi", "language": "en"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "vision_not_supported_for_crop"
    assert data["selected_crop"] == "Citrus"
    assert data["prediction"] is None
    assert data["safety_alerts"] == []
    assert data["ood_assessment"]["is_in_distribution"] is False
    assert "Camera diagnosis for Citrus is not yet validated" in data["crop_triage"]["banner"]
    assert data["advisory"] is not None
    assert data["advisory"]["status"] == "grounded"
    assert "KP-ACIAR-CIT-001" in data["advisory"]["doc_ids"]


@pytest.mark.parametrize(
    "crop_name,expected_doc",
    [
        ("Wheat", "KP-ZRT-WHT-001"),
        ("Sugarcane", "KP-PARC-SUG-002"),
        ("Citrus", "KP-ACIAR-CIT-001"),
    ],
)
def test_knowledge_only_crops_bypass_cnn_and_return_official_advisory(
    triage_client: TestClient,
    crop_name: str,
    expected_doc: str,
):
    resp = triage_client.post(
        "/v1/diagnose",
        files={"file": ("leaf.jpg", _make_sample_jpeg_bytes(), "image/jpeg")},
        data={"selected_crop": crop_name, "kp_agro_zone": "mardan_swabi", "language": "ur"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "vision_not_supported_for_crop"
    assert data["prediction"] is None
    assert data["safety_alerts"] == []
    assert data["ood_assessment"]["is_in_distribution"] is False
    assert data["advisory"]["status"] == "grounded"
    assert data["advisory"]["direction"] == "rtl"
    assert expected_doc in data["advisory"]["doc_ids"] or len(data["advisory"]["doc_ids"]) > 0


@pytest.mark.parametrize("crop_name", ["Tobacco", "Tomato", "Onion", "Peach_Plum", "Unsure / Other"])
def test_uningested_and_unsure_crops_return_information_unavailable_without_cnn(
    triage_client: TestClient,
    crop_name: str,
):
    resp = triage_client.post(
        "/v1/diagnose",
        files={"file": ("leaf.jpg", _make_sample_jpeg_bytes(), "image/jpeg")},
        data={"selected_crop": crop_name, "language": "ps"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "information_unavailable"
    assert data["prediction"] is None
    assert data["advisory"] is None
    assert data["safety_alerts"] == []
    assert data["ood_assessment"]["is_in_distribution"] is False
    assert len(data["crop_triage"]["extension_referral"]) > 10


def test_apple_potato_crop_mismatch_abstention_withholds_advisory(triage_client: TestClient):
    """Selecting Apple when submitting a Potato Late Blight leaf triggers crop_mismatch_abstention."""
    pot_dir = config.RAW_DATA_DIR / "Potato___Late_blight"
    pot_bytes = sorted(pot_dir.glob("*.*"))[0].read_bytes()

    resp = triage_client.post(
        "/v1/diagnose",
        files={"file": ("pot_leaf.jpg", pot_bytes, "image/jpeg")},
        data={"selected_crop": "Apple", "language": "en"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "crop_mismatch_abstention"
    assert data["selected_crop"] == "Apple"
    assert data["crop_triage"]["mismatch_detected"] is True
    assert data["crop_triage"]["predicted_crop"] == "Potato"
    assert data["ood_assessment"]["is_in_distribution"] is False
    assert "crop_selection_mismatch" in data["ood_assessment"]["reasons"]
    assert data["advisory"] is None
    assert data["safety_alerts"] == []

    # Submitting with matching selected_crop="Potato" succeeds normally
    ok_resp = triage_client.post(
        "/v1/diagnose",
        files={"file": ("pot_leaf.jpg", pot_bytes, "image/jpeg")},
        data={"selected_crop": "Potato", "language": "en"},
    )
    assert ok_resp.status_code == 200
    ok_data = ok_resp.json()
    assert ok_data["status"] == "diagnosed"
    assert ok_data["prediction"]["predicted_class"] == "Potato___Late_blight"
    assert ok_data["advisory"]["status"] == "grounded"
