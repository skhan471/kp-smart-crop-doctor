"""Integration tests for FastAPI backend (src/api/) and Mobile Farmer PWA (web/)."""

import base64
import hashlib
import json
from io import BytesIO
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageFilter
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.api.deps import AppServices, rate_limiter
from src.api.main import app


def _make_jpeg_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_blurry_bytes() -> bytes:
    arr = np.full((256, 256, 3), 120, dtype=np.uint8)
    img = Image.fromarray(arr).filter(ImageFilter.GaussianBlur(radius=5))
    return _make_jpeg_bytes(img)


def _make_ood_noise_bytes() -> bytes:
    rng = np.random.default_rng(2026)
    arr = rng.integers(40, 220, size=(256, 256, 3), dtype=np.uint8)
    return _make_jpeg_bytes(Image.fromarray(arr))


def _get_sample_leaf_bytes(class_dir_name: str) -> bytes:
    class_dir = config.RAW_DATA_DIR / class_dir_name
    candidates = sorted(class_dir.glob("*.*"))
    assert candidates, f"Expected sample leaf images under {class_dir}"
    return candidates[0].read_bytes()


@pytest.fixture(scope="module")
def api_client(tmp_path_factory):
    db_dir = tmp_path_factory.mktemp("api_db")
    app.state.services = AppServices(db_path=db_dir / "test_api_journal.db")
    rate_limiter.configure(max_requests=200, window_seconds=60)
    with TestClient(app) as client:
        yield client
    rate_limiter.configure(max_requests=120, window_seconds=60)
    rate_limiter.reset()


@pytest.fixture(autouse=True)
def _reset_rate_limiter_per_test():
    rate_limiter.configure(max_requests=200, window_seconds=60)
    rate_limiter.reset()
    yield
    rate_limiter.configure(max_requests=120, window_seconds=60)
    rate_limiter.reset()


def test_health_endpoint(api_client: TestClient):
    resp = api_client.get("/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["models_loaded"] is True
    expected_sha = hashlib.sha256(
        (config.MODELS_DIR / "best_crop_model.pt").read_bytes()
    ).hexdigest()
    meta_data = json.loads(
        (config.MODELS_DIR / "best_crop_model_metadata.json").read_text(encoding="utf-8")
    )
    assert data["model_sha256"] == expected_sha
    assert data["model_sha256"] == meta_data["checkpoint_sha256"]
    assert data["active_embedder"] == config.EMBEDDING_MODEL_NAME
    assert data["chunk_count"] > 0
    assert data["bm25_chunk_count"] == data["chunk_count"]
    assert data["document_count"] >= 17
    assert data["verification_totals"].get("verified_official", 0) >= 6
    assert data["verification_totals"].get("needs_official_source_verification") == 11


def test_capabilities_endpoint(api_client: TestClient):
    resp = api_client.get("/v1/capabilities")
    assert resp.status_code == 200
    data = resp.json()
    assert data["vision_and_knowledge_crops"] == ["Apple", "Maize", "Potato"]
    assert set(data["knowledge_only_ingested_crops"]) >= {"Wheat", "Sugarcane", "Citrus"}
    kb_only = set(data["knowledge_only_ingested_crops"]) | set(data["knowledge_only_pending_crops"])
    assert kb_only == {"Wheat", "Sugarcane", "Tobacco", "Tomato", "Onion", "Peach_Plum", "Citrus"}
    assert len(data["kp_agro_zones"]) == 7
    assert data["supported_ui_languages"] == ["en", "ur", "ps"]


def test_diagnose_upload_guard_rejects_oversized_and_corrupt(api_client: TestClient):
    oversized = b"\xff\xd8\xff\xe0" + (b"0" * (5 * 1024 * 1024 + 64))
    r_big = api_client.post(
        "/v1/diagnose",
        files={"file": ("big.jpg", oversized, "image/jpeg")},
    )
    assert r_big.status_code == 400
    assert r_big.json()["detail"]["code"] == "file_too_large"

    r_corrupt = api_client.post(
        "/v1/diagnose",
        files={"file": ("evil.jpg", b"not actually a valid image", "image/jpeg")},
    )
    assert r_corrupt.status_code == 400
    assert r_corrupt.json()["detail"]["code"] in {
        "invalid_mime_type",
        "invalid_or_corrupt_image",
        "unsupported_image_format",
    }


def test_diagnose_quality_gate_rejects_blurry_image(api_client: TestClient):
    resp = api_client.post(
        "/v1/diagnose",
        files={"file": ("blurry.jpg", _make_blurry_bytes(), "image/jpeg")},
        data={"language": "en"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "quality_failed"
    assert data["quality_gate"]["passed"] is False
    assert data["prediction"] is None
    assert data["advisory"] is None
    assert len(data["ipm_safety_notice"]) > 20


def test_diagnose_ood_rejects_random_noise_without_advisory(api_client: TestClient):
    resp = api_client.post(
        "/v1/diagnose",
        files={"file": ("noise_ood.jpg", _make_ood_noise_bytes(), "image/jpeg")},
        data={"language": "en"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["quality_gate"]["passed"] is True
    assert data["status"] == "uncertain_or_ood"
    assert data["ood_assessment"]["is_in_distribution"] is False
    assert "Uncertain / Unsupported Crop" in data["ood_assessment"]["decision_label"]
    assert data["prediction"] is None
    assert data["advisory"] is None


def test_diagnose_potato_late_blight_default_gradcam_and_pashto_honesty(api_client: TestClient):
    leaf_bytes = _get_sample_leaf_bytes("Potato___Late_blight")

    # 1. Default include_gradcam=false omits Grad-CAM base64 payloads & fires late blight safety alert
    r_en = api_client.post(
        "/v1/diagnose",
        files={"file": ("lb.jpg", leaf_bytes, "image/jpeg")},
        data={"language": "en", "kp_agro_zone": "swat_malakand"},
    )
    assert r_en.status_code == 200
    data_en = r_en.json()
    assert data_en["status"] == "diagnosed"
    assert data_en["prediction"]["predicted_class"] == "Potato___Late_blight"
    assert data_en["gradcam_overlay_base64"] is None
    assert data_en["gradcam_heatmap_base64"] is None
    assert any(a["rule_id"] == "late_blight_escalation" for a in data_en["safety_alerts"])
    assert data_en["advisory"]["status"] == "grounded"
    assert data_en["advisory"]["verification_status"] == "needs_official_source_verification"
    assert any("UNVERIFIED_LEGACY" in b for b in data_en["advisory"]["verification_badges"])
    assert data_en["advisory"]["agro_zone_applied"] == "swat_malakand"

    # 2. Explicit include_gradcam=true returns valid JPEG base64 strings
    r_cam = api_client.post(
        "/v1/diagnose",
        files={"file": ("lb.jpg", leaf_bytes, "image/jpeg")},
        data={"language": "en", "include_gradcam": "true"},
    )
    assert r_cam.status_code == 200
    data_cam = r_cam.json()
    assert data_cam["gradcam_overlay_base64"] is not None
    assert data_cam["gradcam_heatmap_base64"] is not None
    raw_overlay = base64.b64decode(data_cam["gradcam_overlay_base64"])
    assert raw_overlay.startswith(b"\xff\xd8")

    # 3. Pashto UI discloses transparent EN fallback instead of synthesizing unverified Pashto advice
    r_ps = api_client.post(
        "/v1/diagnose",
        files={"file": ("lb.jpg", leaf_bytes, "image/jpeg")},
        data={"language": "ps", "kp_agro_zone": "swat_malakand"},
    )
    assert r_ps.status_code == 200
    data_ps = r_ps.json()
    assert data_ps["requested_language"] == "ps"
    assert data_ps["advisory_language"] == "en"
    assert "without synthetic Pashto translation" in data_ps["advisory"]["advisory_language_note"]


def test_advise_multilingual_grounding_and_guardrails(api_client: TestClient):
    # English grounded
    r_en = api_client.post(
        "/v1/advise",
        json={"query": "How do I manage potato late blight?", "crop": "Potato", "language": "en"},
    )
    assert r_en.status_code == 200
    d_en = r_en.json()
    assert d_en["status"] == "grounded"
    assert d_en["verification_status"] == "needs_official_source_verification"
    assert d_en["doc_ids"] and all(doc.startswith("KP-AGRI-POT-") for doc in d_en["doc_ids"])

    # Urdu RTL grounded
    r_ur = api_client.post(
        "/v1/advise",
        json={"query": "مکئی کے پتوں پر دھبے", "crop": "Maize", "language": "ur"},
    )
    assert r_ur.status_code == 200
    d_ur = r_ur.json()
    assert d_ur["status"] == "grounded"
    assert d_ur["direction"] == "rtl"
    assert d_ur["doc_ids"] and all(doc.startswith(("KP-AGRI-MAI-", "KP-ZRT-MAI-")) for doc in d_ur["doc_ids"])

    # Roman Urdu grounded
    r_rom = api_client.post(
        "/v1/advise",
        json={"query": "makai ke patton par dhabbe ka ilaj", "language": "en"},
    )
    assert r_rom.status_code == 200
    d_rom = r_rom.json()
    assert d_rom["status"] == "grounded"
    assert d_rom["doc_ids"] and all(doc.startswith(("KP-AGRI-MAI-", "KP-ZRT-MAI-")) for doc in d_rom["doc_ids"])

    # Pashto cue routed to Potato with transparent EN advisory fallback
    r_ps = api_client.post(
        "/v1/advise",
        json={"query": "پټاټې پچھیتی جھلساؤ", "crop": "Potato", "language": "ps"},
    )
    assert r_ps.status_code == 200
    d_ps = r_ps.json()
    assert d_ps["status"] == "grounded"
    assert d_ps["requested_language"] == "ps"
    assert d_ps["advisory_language"] == "en"
    assert "without synthetic Pashto translation" in d_ps["advisory_language_note"]
    assert d_ps["doc_ids"] and all(doc.startswith("KP-AGRI-POT-") for doc in d_ps["doc_ids"])

    # Verified official knowledge-only crop (Wheat) succeeds with KP-ZRT-WHT-001
    r_wheat = api_client.post(
        "/v1/advise",
        json={"query": "wheat stripe rust resistant varieties in KP", "crop": "Wheat", "language": "en"},
    )
    assert r_wheat.status_code == 200
    d_wheat = r_wheat.json()
    assert d_wheat["status"] == "grounded"
    assert "KP-ZRT-WHT-001" in d_wheat["doc_ids"]

    # Remaining uningested knowledge-only crop (Tomato) rejected cleanly
    r_tomato = api_client.post(
        "/v1/advise",
        json={"query": "tomato early blight management", "crop": "Tomato", "language": "en"},
    )
    assert r_tomato.status_code == 200
    assert r_tomato.json()["status"] == "information_unavailable"

    # Gibberish / noise rejected cleanly
    r_noise = api_client.post(
        "/v1/advise",
        json={"query": "xyzzzy qwertz plugh", "language": "en"},
    )
    assert r_noise.status_code == 200
    assert r_noise.json()["status"] == "information_unavailable"


def test_farm_journal_end_to_end_via_api(api_client: TestClient):
    r_farmer = api_client.post(
        "/v1/farmers",
        json={
            "display_name": "Gulalai Khan",
            "preferred_language": "ur",
            "kp_agro_zone": "peshawar_valley",
        },
    )
    assert r_farmer.status_code == 201
    farmer_id = r_farmer.json()["farmer_id"]

    r_field = api_client.post(
        "/v1/fields",
        json={
            "farmer_id": farmer_id,
            "field_name": "Mardan Lower Plot",
            "crop": "Potato",
            "sowing_date": "2026-02-15",
            "area_kanal": 6.0,
        },
    )
    assert r_field.status_code == 201
    field_id = r_field.json()["field_id"]

    r_list = api_client.get(f"/v1/fields/{farmer_id}")
    assert r_list.status_code == 200
    assert len(r_list.json()["fields"]) == 1
    assert r_list.json()["fields"][0]["field_id"] == field_id

    lb_bytes = _get_sample_leaf_bytes("Potato___Late_blight")
    healthy_bytes = _get_sample_leaf_bytes("Potato___healthy")

    r_scan1 = api_client.post(
        "/v1/diagnose",
        files={"file": ("scan1.jpg", lb_bytes, "image/jpeg")},
        data={"field_id": field_id, "language": "en", "farmer_notes": "Initial blight check"},
    )
    assert r_scan1.status_code == 200
    scan_id_1 = r_scan1.json()["scan_id"]
    assert scan_id_1 is not None

    r_trt = api_client.post(
        "/v1/treatments",
        json={
            "field_id": field_id,
            "scan_id": scan_id_1,
            "action_type": "ipm_cultural",
            "notes": "Removed blighted lower foliage and improved furrow drainage.",
            "next_reminder_date": "2026-03-05",
        },
    )
    assert r_trt.status_code == 201
    assert r_trt.json()["log_id"].startswith("trt_")

    r_scan2 = api_client.post(
        "/v1/diagnose",
        files={"file": ("scan2.jpg", healthy_bytes, "image/jpeg")},
        data={"field_id": field_id, "language": "en", "farmer_notes": "Follow-up new leaves"},
    )
    assert r_scan2.status_code == 200
    scan_id_2 = r_scan2.json()["scan_id"]
    assert scan_id_2 is not None

    r_tl = api_client.get(f"/v1/fields/{field_id}/timeline")
    assert r_tl.status_code == 200
    timeline = r_tl.json()["timeline"]
    assert len(timeline) == 3

    r_cmp = api_client.get(f"/v1/scans/compare?before_id={scan_id_1}&after_id={scan_id_2}")
    assert r_cmp.status_code == 200
    cmp_data = r_cmp.json()
    assert cmp_data["field_id"] == field_id
    assert cmp_data["progression_status"] == "transitioned_to_healthy"
    assert cmp_data["late_blight_risk_change"] == "cleared"
    assert len(cmp_data["interim_treatments"]) == 1


def test_rate_limiter_enforces_429(api_client: TestClient):
    rate_limiter.configure(max_requests=2, window_seconds=60)
    assert api_client.get("/v1/health").status_code == 200
    assert api_client.get("/v1/health").status_code == 200
    r3 = api_client.get("/v1/health")
    assert r3.status_code == 429
    assert "Retry-After" in r3.headers
    assert r3.json()["detail"]["error"] == "rate_limit_exceeded"


def test_mobile_pwa_static_routes(api_client: TestClient):
    r_index = api_client.get("/")
    assert r_index.status_code == 200
    html = r_index.text
    assert "leafInput" in html
    assert "agroZoneSelect" in html
    assert "/static/app.js" in html

    r_js = api_client.get("/static/app.js")
    assert r_js.status_code == 200
    js = r_js.text
    assert "compressImageForRuralUpload" in js
    assert "250 * 1024" in js
    assert "speechSynthesis" in js

    r_css = api_client.get("/static/styles.css")
    assert r_css.status_code == 200
    assert "padding-inline-start" in r_css.text
    assert "document.documentElement.dir" in js

    r_manifest = api_client.get("/manifest.json")
    assert r_manifest.status_code == 200
    manifest = r_manifest.json()
    assert manifest["display"] == "standalone"
    assert manifest["name"] == "KP Smart Crop Doctor"
