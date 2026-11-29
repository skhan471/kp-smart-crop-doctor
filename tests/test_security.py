"""Security tests for Fix #2 (Phase 0 / ISS-09): Upload guard & HTML XSS sanitization."""

from io import BytesIO
from unittest.mock import patch
import numpy as np
import pytest
from PIL import Image, ImageOps

from src.security.upload_guard import (
    MAX_UPLOAD_BYTES,
    UploadValidationError,
    detect_magic_mime,
    validate_and_sanitize_upload,
)
from src.app.ui_components import escape_html, render_structured_advisory
from src.rag.generator import StructuredAdvisory


def _make_image_bytes(fmt: str, size=(64, 64), exif=None) -> bytes:
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[: size[1] // 2, :, 1] = 200  # Top half green marker for orientation verification
    img = Image.fromarray(arr, mode="RGB")
    buf = BytesIO()
    save_kwargs = {"format": fmt}
    if exif is not None:
        save_kwargs["exif"] = exif
    img.save(buf, **save_kwargs)
    return buf.getvalue()


def test_magic_byte_mime_detection_and_spoof_rejection():
    """Verify authentic JPEG/PNG/WebP pass magic-byte inspection while spoofed payloads fail."""
    jpeg_bytes = _make_image_bytes("JPEG")
    png_bytes = _make_image_bytes("PNG")
    webp_bytes = _make_image_bytes("WEBP")

    assert detect_magic_mime(jpeg_bytes) == "image/jpeg"
    assert detect_magic_mime(png_bytes) == "image/png"
    assert detect_magic_mime(webp_bytes) == "image/webp"

    for payload in [jpeg_bytes, png_bytes, webp_bytes]:
        res = validate_and_sanitize_upload(payload)
        assert res.image.mode == "RGB"
        assert res.exif_stripped is True

    # Fake .jpg with SVG / XSS script bytes or GIF header
    for fake in [b"<svg onload=alert(1)></svg>", b"<html><script>alert(1)</script></html>", b"GIF89a\x01\x00\x01\x00"]:
        assert detect_magic_mime(fake) is None
        with pytest.raises(UploadValidationError) as exc_info:
            validate_and_sanitize_upload(fake)
        assert exc_info.value.code == "invalid_mime_type"


def test_upload_size_cap_and_empty_rejection():
    """Verify 0-byte files and >5 MB uploads are rejected before PIL decode."""
    with pytest.raises(UploadValidationError) as empty_exc:
        validate_and_sanitize_upload(b"")
    assert empty_exc.value.code == "empty_file"

    oversize = b"\xff\xd8\xff" + b"\x00" * (MAX_UPLOAD_BYTES + 10)
    with pytest.raises(UploadValidationError) as big_exc:
        validate_and_sanitize_upload(oversize)
    assert big_exc.value.code == "file_too_large"


def test_decompression_bomb_pixel_limit():
    """Verify excessive image dimensions trigger decompression-bomb protection."""
    png_bytes = _make_image_bytes("PNG", size=(120, 120))  # 14,400 pixels
    with pytest.raises(UploadValidationError) as exc_info:
        validate_and_sanitize_upload(png_bytes, max_pixels=10_000)
    assert exc_info.value.code == "decompression_bomb"


def test_exif_and_gps_metadata_stripped_preserving_orientation():
    """Verify EXIF/GPS tags are completely removed while upright orientation is preserved."""
    exif = Image.Exif()
    exif[274] = 6  # Orientation tag (requires transpose flipping width/height)
    exif[271] = "TestPhoneMaker"
    exif[34853] = {1: "N", 2: (34.0, 1.0, 0.0)}  # GPSInfo IFD pointer data

    raw_bytes = _make_image_bytes("JPEG", size=(60, 100), exif=exif)
    with Image.open(BytesIO(raw_bytes)) as raw_check:
        assert len(raw_check.getexif()) > 0

    result = validate_and_sanitize_upload(raw_bytes)
    assert result.had_exif is True
    assert result.exif_stripped is True
    assert result.original_dimensions == (60, 100)
    # After EXIF transpose for orientation 6, output size flips to (100, 60)
    assert result.image.size == (100, 60)
    # Stripped image retains zero EXIF or info metadata keys
    assert len(result.image.getexif()) == 0
    assert result.image.info == {}


def test_html_xss_escaping_in_advisory_components():
    """Verify dynamic strings inside unsafe_allow_html blocks are strictly HTML-escaped."""
    xss = "<script>alert('xss')</script><img src=x onerror=alert(1)>"
    escaped = escape_html(xss)
    assert "<script>" not in escaped
    assert "&lt;script&gt;" in escaped
    assert "&#x27;" in escaped

    malicious_advisory = StructuredAdvisory(
        disease="Potato: Late Blight",
        confidence=0.95,
        key_symptoms=["Water-soaked spots"],
        likely_cause=f"Phytophthora {xss}",
        recommended_management=["Apply safe practices"],
        prevention=["Rotate crops"],
        crop_stage_guidance=f"Tuber stage {xss}",
        source_citations=[f"[KP-AGRI-POT-002] {xss}"],
        uncertainty_limitations="Verify locally.",
        status="grounded",
        language="en",
        direction="ltr",
        evidence_chunks_count=1,
    )

    rendered_html_calls = []
    with patch("src.app.ui_components.st.markdown", side_effect=lambda body, **kw: rendered_html_calls.append((body, kw))), \
         patch("src.app.ui_components.st.info"), \
         patch("src.app.ui_components.st.write"), \
         patch("src.app.ui_components.st.tabs", return_value=[_DummyCtx(), _DummyCtx(), _DummyCtx(), _DummyCtx(), _DummyCtx(), _DummyCtx()]):
        render_structured_advisory(malicious_advisory, language="en")

    unsafe_bodies = [body for body, kw in rendered_html_calls if kw.get("unsafe_allow_html")]
    assert len(unsafe_bodies) >= 3
    for html_block in unsafe_bodies:
        assert "<script>" not in html_block
        assert "<img src=x" not in html_block


class _DummyCtx:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False
