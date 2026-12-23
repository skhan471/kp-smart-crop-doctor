"""Tests for offline PWA service worker, verified emergency safety cards, and ONNX dependency check."""

import importlib.util
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from src import config
from src.api.deps import AppServices, rate_limiter
from src.api.main import app


@pytest.fixture(scope="module")
def pwa_client(tmp_path_factory):
    db_dir = tmp_path_factory.mktemp("pwa_db")
    app.state.services = AppServices(db_path=db_dir / "pwa_journal.db")
    rate_limiter.configure(max_requests=200, window_seconds=60)
    with TestClient(app) as client:
        yield client
    rate_limiter.configure(max_requests=120, window_seconds=60)
    rate_limiter.reset()


def test_service_worker_and_offline_emergency_cards_routes(pwa_client: TestClient):
    r_sw = pwa_client.get("/sw.js")
    assert r_sw.status_code == 200
    assert "javascript" in r_sw.headers.get("content-type", "")
    assert r_sw.headers.get("service-worker-allowed") == "/"
    assert "/offline_emergency_cards.json" in r_sw.text
    assert "/static/app.js" in r_sw.text

    r_cards = pwa_client.get("/offline_emergency_cards.json")
    assert r_cards.status_code == 200
    cards_payload = r_cards.json()
    cards = cards_payload["cards"]
    assert len(cards) >= 3
    ids = {c["id"] for c in cards}
    assert {"ipm_first_rule", "potato_late_blight_emergency", "photo_capture_checklist"}.issubset(ids)

    # Confirm static mirror also serves identically
    r_static = pwa_client.get("/static/offline_emergency_cards.json")
    assert r_static.status_code == 200
    assert r_static.json() == cards_payload

    # Zero fabricated chemical dosages allowed in offline emergency cards
    raw_lower = r_cards.text.lower()
    for banned in ("ml/acre", "ml/liter", "ml/l", "tablets per ton", "furadan", "carbofuran", "phosphine"):
        assert banned not in raw_lower


def test_mobile_pwa_contains_crop_gate_and_sw_registration(pwa_client: TestClient):
    r_html = pwa_client.get("/")
    assert r_html.status_code == 200
    assert "scanCropSelect" in r_html.text
    assert "Citrus" in r_html.text
    assert "Unsure / Other" in r_html.text

    r_js = pwa_client.get("/static/app.js")
    assert r_js.status_code == 200
    assert 'navigator.serviceWorker.register("/sw.js")' in r_js.text
    assert "vision_not_supported_for_crop" in r_js.text
    assert "crop_mismatch_abstention" in r_js.text
    assert "information_unavailable" in r_js.text


def test_onnx_packages_absent_skips_edge_export_without_installing():
    """Confirm optional ONNX packages status matches workspace without fabricating .onnx artifacts."""
    has_onnx = importlib.util.find_spec("onnx") is not None
    has_ort = importlib.util.find_spec("onnxruntime") is not None
    if not (has_onnx and has_ort):
        edge_dir = config.MODELS_DIR / "edge"
        assert not (edge_dir / "crop_model_fp32.onnx").exists()
