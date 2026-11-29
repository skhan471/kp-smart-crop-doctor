"""Security hardening utilities for upload validation and safe input handling."""

from src.security.upload_guard import (
    MAX_UPLOAD_BYTES,
    MAX_IMAGE_PIXELS,
    ALLOWED_MIME_TYPES,
    UploadValidationError,
    ValidatedUploadResult,
    detect_magic_mime,
    strip_image_metadata,
    validate_and_sanitize_upload,
)

__all__ = [
    "MAX_UPLOAD_BYTES",
    "MAX_IMAGE_PIXELS",
    "ALLOWED_MIME_TYPES",
    "UploadValidationError",
    "ValidatedUploadResult",
    "detect_magic_mime",
    "strip_image_metadata",
    "validate_and_sanitize_upload",
]
