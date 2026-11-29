"""Strict uploaded-image security guard (size, magic-byte MIME, bomb, EXIF/GPS strip).

Runs BEFORE any full image decode or PyTorch inference in the application entrypoint.
"""

from dataclasses import dataclass
from io import BytesIO
from typing import Optional, Tuple, Union
import warnings
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.utils import get_logger

logger = get_logger(__name__)

MAX_UPLOAD_BYTES: int = 5 * 1024 * 1024  # 5 MiB strict cap
MAX_IMAGE_PIXELS: int = 16_777_216       # 16.7 MP strict decompression-bomb cap (4096x4096)
MIN_IMAGE_DIMENSION: int = 16            # Reject degenerate tiny images

ALLOWED_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})


class UploadValidationError(ValueError):
    """Typed security validation exception with English & Urdu farmer-safe messages."""

    def __init__(self, code: str, message_en: str, message_ur: str):
        super().__init__(message_en)
        self.code = code
        self.message_en = message_en
        self.message_ur = message_ur


@dataclass
class ValidatedUploadResult:
    """Clean, metadata-stripped image output produced after security checks pass."""

    image: Image.Image
    mime_type: str
    byte_size: int
    original_dimensions: Tuple[int, int]
    had_exif: bool
    exif_stripped: bool


def detect_magic_mime(data: bytes) -> Optional[str]:
    """Identify image MIME type strictly from raw binary magic bytes (never file extension)."""
    if not data or len(data) < 12:
        # Check minimum lengths carefully: JPEG is >=3 bytes header, PNG is 8 bytes, WebP is 12 bytes
        if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
            return "image/jpeg"
        if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
            return "image/png"
        return None

    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def strip_image_metadata(pil_img: Image.Image) -> Tuple[Image.Image, bool]:
    """Preserve EXIF orientation, coerce to RGB, and strip ALL EXIF/GPS/XMP/text chunks."""
    has_exif = False
    try:
        exif_obj = pil_img.getexif()
        has_exif = bool(exif_obj and len(exif_obj) > 0)
    except Exception:
        has_exif = False

    if not has_exif and pil_img.info:
        metadata_keys = {"exif", "gps", "icc_profile", "xmp", "XML:com.adobe.xmp", "comment"}
        if any(k in pil_img.info for k in metadata_keys):
            has_exif = True

    oriented = ImageOps.exif_transpose(pil_img)
    rgb = oriented.convert("RGB")
    # Rebuild strictly from raw pixel array so no EXIF, GPS, or ancillary chunks carry forward
    pixel_array = np.asarray(rgb, dtype=np.uint8)
    clean_img = Image.fromarray(pixel_array, mode="RGB")
    return clean_img, has_exif


def _read_uploaded_bytes(
    source: Union[bytes, bytearray, BytesIO, object],
    max_bytes: int,
) -> bytes:
    """Safely extract raw bytes from bytes or file-like upload object without reading unbounded payloads."""
    if isinstance(source, (bytes, bytearray)):
        if len(source) > max_bytes:
            raise UploadValidationError(
                code="file_too_large",
                message_en=f"Uploaded file exceeds the 5 MB security limit ({len(source) / (1024 * 1024):.2f} MB).",
                message_ur=f"اپلوڈ کی گئی فائل 5 میگا بائٹ کی حد سے زیادہ ہے ({len(source) / (1024 * 1024):.2f} MB)۔",
            )
        return bytes(source)

    # Streamlit UploadedFile or BytesIO
    reported_size = getattr(source, "size", None)
    if isinstance(reported_size, int) and reported_size > max_bytes:
        raise UploadValidationError(
            code="file_too_large",
            message_en=f"Uploaded file exceeds the 5 MB security limit ({reported_size / (1024 * 1024):.2f} MB).",
            message_ur=f"اپلوڈ کی گئی فائل 5 میگا بائٹ کی حد سے زیادہ ہے ({reported_size / (1024 * 1024):.2f} MB)۔",
        )

    if hasattr(source, "seek"):
        try:
            source.seek(0)
        except Exception:
            pass

    if hasattr(source, "read"):
        chunk = source.read(max_bytes + 1)
        if len(chunk) > max_bytes:
            raise UploadValidationError(
                code="file_too_large",
                message_en="Uploaded file exceeds the 5 MB security limit.",
                message_ur="اپلوڈ کی گئی فائل 5 میگا بائٹ کی سیکیورٹی حد سے زیادہ ہے۔",
            )
        return bytes(chunk)

    raise TypeError(f"Unsupported upload object type: {type(source)}")


def validate_and_sanitize_upload(
    file_input: Union[bytes, bytearray, BytesIO, object],
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> ValidatedUploadResult:
    """Validate uploaded bytes against size, magic-byte MIME, pixel bomb limits, and strip EXIF/GPS.

    Must execute before downstream PIL transforms or PyTorch inference.
    """
    raw_bytes = _read_uploaded_bytes(file_input, max_bytes=max_bytes)

    if not raw_bytes:
        raise UploadValidationError(
            code="empty_file",
            message_en="Uploaded file is empty (0 bytes). Please upload a valid leaf photograph.",
            message_ur="اپلوڈ کی گئی فائل خالی ہے۔ براہ کرم پتے کی درست تصویر اپلوڈ کریں۔",
        )

    # 1. Magic-byte MIME verification (never trust extension or Content-Type header)
    detected_mime = detect_magic_mime(raw_bytes)
    if detected_mime not in ALLOWED_MIME_TYPES:
        raise UploadValidationError(
            code="invalid_mime_type",
            message_en="Unsupported or disguised file format. Only authentic JPEG, PNG, and WebP images are permitted.",
            message_ur="غیر مجاز فائل فارمیٹ۔ صرف مستند JPEG، PNG یا WebP تصاویر اپلوڈ کرنے کی اجازت ہے۔",
        )

    # 2. Enforce strict Pillow MAX_IMAGE_PIXELS decompression bomb protection
    prev_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)

            # First verify structure & dimensions lazily before pixel allocation
            try:
                with Image.open(BytesIO(raw_bytes)) as img_header:
                    w, h = img_header.size
                    if w < MIN_IMAGE_DIMENSION or h < MIN_IMAGE_DIMENSION:
                        raise UploadValidationError(
                            code="image_too_small",
                            message_en=f"Image resolution ({w}x{h}) is too small for reliable leaf inspection.",
                            message_ur=f"تصویر کا سائز ({w}x{h}) معائنے کے لیے بہت چھوٹا ہے۔",
                        )
                    if (w * h) > max_pixels:
                        raise UploadValidationError(
                            code="decompression_bomb",
                            message_en=f"Image dimensions ({w}x{h}) exceed the safe pixel limit ({max_pixels:,} pixels).",
                            message_ur=f"تصویر کی ریزولوشن ({w}x{h}) محفوظ حد سے زیادہ ہے۔",
                        )
                    img_header.verify()
            except UploadValidationError:
                raise
            except (Image.DecompressionBombError, Image.DecompressionBombWarning) as e:
                logger.warning(f"Blocked potential image decompression bomb: {e}")
                raise UploadValidationError(
                    code="decompression_bomb",
                    message_en="Image blocked by decompression-bomb pixel protection.",
                    message_ur="غیر معمولی بڑے پکسلز کی وجہ سے تصویر کو سیکیورٹی فلٹر نے روک دیا۔",
                )
            except (UnidentifiedImageError, OSError, ValueError) as e:
                logger.warning(f"Rejected corrupted upload: {e}")
                raise UploadValidationError(
                    code="corrupt_image",
                    message_en="The uploaded file could not be decoded as a valid image.",
                    message_ur="فائل خراب ہے یا درست تصویر کے طور پر پڑھی نہیں جا سکی۔",
                )

            # Second pass: decode clean pixels, preserve orientation, strip EXIF/GPS/XMP metadata
            try:
                with Image.open(BytesIO(raw_bytes)) as img_decoded:
                    img_decoded.load()
                    orig_size = img_decoded.size
                    clean_img, had_exif = strip_image_metadata(img_decoded)
            except UploadValidationError:
                raise
            except (Image.DecompressionBombError, Image.DecompressionBombWarning) as e:
                logger.warning(f"Blocked potential bomb during full decode: {e}")
                raise UploadValidationError(
                    code="decompression_bomb",
                    message_en="Image blocked by decompression-bomb pixel protection.",
                    message_ur="غیر معمولی بڑے پکسلز کی وجہ سے تصویر کو سیکیورٹی فلٹر نے روک دیا۔",
                )
            except Exception as e:
                logger.warning(f"Image decode failure: {e}")
                raise UploadValidationError(
                    code="corrupt_image",
                    message_en="Failed to decode uploaded leaf image safely.",
                    message_ur="تصویر کو محفوظ طریقے سے پراسیس نہیں کیا جا سکا۔",
                )
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit

    if had_exif:
        logger.info(
            f"Stripped EXIF/metadata from {detected_mime} upload ({len(raw_bytes)} bytes, {orig_size})."
        )

    return ValidatedUploadResult(
        image=clean_img,
        mime_type=detected_mime,
        byte_size=len(raw_bytes),
        original_dimensions=orig_size,
        had_exif=had_exif,
        exif_stripped=True,
    )
