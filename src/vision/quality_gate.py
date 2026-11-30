"""Input image quality gate prior to vision classification (ISS-02).

Checks resolution, focus sharpness (discrete Laplacian variance), underexposure,
and overexposure/glare before running disease prediction so unreadable photographs
receive clear retake guidance instead of misleading disease diagnoses.
"""

from dataclasses import dataclass, field
from typing import Dict, List
import numpy as np
from PIL import Image

from src.vision.preprocessing import coerce_rgb_pil

# Calibrated on normalized 256x256 analysis frames so all clean 11-class PlantVillage
# samples (min Laplacian var 93.3, min brightness 69.5) pass comfortably while severe
# blur, darkness, washout, and sub-128px thumbnails are rejected for retake.
MIN_DIMENSION_PX: int = 128
MIN_LAPLACIAN_VAR: float = 25.0
MIN_MEAN_BRIGHTNESS: float = 38.0
MAX_MEAN_BRIGHTNESS: float = 225.0
MAX_OVEREXPOSED_FRACTION: float = 0.45
MAX_UNDEREXPOSED_FRACTION: float = 0.65


@dataclass
class QualityCheckResult:
    """Structured result from the pre-inference leaf photo quality gate."""

    passed: bool
    reasons: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    message_en: str = ""
    message_ur: str = ""
    retake_tips_en: List[str] = field(default_factory=list)
    retake_tips_ur: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "passed": self.passed,
            "reasons": list(self.reasons),
            "metrics": dict(self.metrics),
            "message_en": self.message_en,
            "message_ur": self.message_ur,
            "retake_tips_en": list(self.retake_tips_en),
            "retake_tips_ur": list(self.retake_tips_ur),
        }


def compute_laplacian_variance(gray_2d: np.ndarray) -> float:
    """Compute variance of the 3x3 4-neighbor discrete Laplacian filter."""
    if gray_2d.shape[0] < 3 or gray_2d.shape[1] < 3:
        return 0.0
    g = gray_2d.astype(np.float32)
    lap = (
        -4.0 * g[1:-1, 1:-1]
        + g[:-2, 1:-1]
        + g[2:, 1:-1]
        + g[1:-1, :-2]
        + g[1:-1, 2:]
    )
    return float(np.var(lap))


def assess_image_quality(
    image: Image.Image,
    min_dimension: int = MIN_DIMENSION_PX,
    min_laplacian_var: float = MIN_LAPLACIAN_VAR,
    min_mean_brightness: float = MIN_MEAN_BRIGHTNESS,
    max_mean_brightness: float = MAX_MEAN_BRIGHTNESS,
    max_overexposed_fraction: float = MAX_OVEREXPOSED_FRACTION,
    max_underexposed_fraction: float = MAX_UNDEREXPOSED_FRACTION,
) -> QualityCheckResult:
    """Assess leaf photograph resolution, focus sharpness, and lighting exposure."""
    rgb_img = coerce_rgb_pil(image)
    width, height = rgb_img.size

    # Normalize analysis canvas to 256x256 so Laplacian sharpness thresholds remain
    # comparable between 256px reference leaves and multi-megapixel phone uploads.
    gray_analysis = np.asarray(
        rgb_img.resize((256, 256), Image.Resampling.BILINEAR).convert("L"),
        dtype=np.float32,
    )

    blur_var = compute_laplacian_variance(gray_analysis)
    mean_brightness = float(np.mean(gray_analysis))
    overexposed_frac = float(np.mean(gray_analysis >= 250.0))
    underexposed_frac = float(np.mean(gray_analysis <= 20.0))

    metrics = {
        "width": float(width),
        "height": float(height),
        "blur_laplacian_var": round(blur_var, 2),
        "mean_brightness": round(mean_brightness, 2),
        "overexposed_fraction": round(overexposed_frac, 4),
        "underexposed_fraction": round(underexposed_frac, 4),
    }

    reasons: List[str] = []
    tips_en: List[str] = []
    tips_ur: List[str] = []

    if min(width, height) < min_dimension:
        reasons.append("too_small")
        tips_en.append(
            f"Image resolution ({width}x{height}px) is too low; move closer and upload at least {min_dimension}x{min_dimension}px."
        )
        tips_ur.append(
            f"تصویر کا معیار/سائز ({width}x{height}px) بہت کم ہے؛ کیمرہ پتے کے قریب لائیں (کم از کم {min_dimension}x{min_dimension} پکسل)۔"
        )

    if mean_brightness < min_mean_brightness or underexposed_frac > max_underexposed_fraction:
        reasons.append("too_dark")
        tips_en.append(
            "Photo is too dark/underexposed; move to bright natural daylight without casting shadows across the leaf."
        )
        tips_ur.append(
            "تصویر بہت اندھیری ہے؛ پتے کو تیز قدرتی روشنی یا دن کے اجالے میں رکھیں تاکہ سایہ نہ پڑے۔"
        )

    if mean_brightness > max_mean_brightness or overexposed_frac > max_overexposed_fraction:
        reasons.append("overexposed")
        tips_en.append(
            "Photo is overexposed or washed out by glare/flash; turn off camera flash and angle the leaf away from harsh direct sunlight."
        )
        tips_ur.append(
            "تصویر میں روشنی یا چمک (فلیش) بہت زیادہ ہے؛ فلیش بند کریں اور براہِ راست تیز دھوپ سے بچ کر تصویر بنائیں۔"
        )

    if blur_var < min_laplacian_var:
        reasons.append("blurry")
        tips_en.append(
            "Leaf surface appears blurry or lacks clear detail; steady your hand, tap to focus on leaf lesions, and avoid extreme close-up defocus."
        )
        tips_ur.append(
            "تصویر دھندلی ہے یا پتے کے دھبے واضح نہیں؛ ہاتھ کو مستحکم رکھیں اور کیمرہ اسکرین پر پتے کے متاثرہ حصے پر ٹیپ کر کے فوکس کریں۔"
        )

    if not reasons:
        return QualityCheckResult(
            passed=True,
            reasons=[],
            metrics=metrics,
            message_en="Image quality check passed (sharpness, resolution, and exposure are within usable bounds).",
            message_ur="تصویر کا معیار درست ہے (روشنی اور فوکس تشخیص کے لیے موزوں ہیں)۔",
        )

    issue_summary_en = ", ".join(reasons).replace("_", " ")
    message_en = (
        f"Image Quality Check Failed ({issue_summary_en}) — Automated diagnosis paused to prevent misidentification. "
        "Please retake the leaf photo following the tips below."
    )
    message_ur = (
        "تصویر کا معیار ناکام رہا — غلط تشخیص اور غلط اسپرے سے بچاؤ کے لیے خودکار تجزیہ روک دیا گیا ہے۔ "
        "براہِ کرم نیچے دی گئی ہدایات کے مطابق نئی واضح تصویر لیں۔"
    )

    return QualityCheckResult(
        passed=False,
        reasons=reasons,
        metrics=metrics,
        message_en=message_en,
        message_ur=message_ur,
        retake_tips_en=tips_en,
        retake_tips_ur=tips_ur,
    )
