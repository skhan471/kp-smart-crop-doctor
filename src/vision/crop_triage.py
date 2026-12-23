"""Mandatory Crop-Gated Triage logic shared across FastAPI, Streamlit, and safety evaluations.

Prevents unsupported broad-leaf or field crops (e.g. Citrus, Wheat, Sugarcane, Tomato)
from silently passing through the 11-class Apple/Maize/Potato CNN and causing false alerts.
"""

from dataclasses import dataclass
from typing import Collection, Optional

from src.rag.retriever import normalize_crop_name

VISION_SUPPORTED_CROPS = ("Apple", "Maize", "Potato")
KNOWLEDGE_ONLY_CROPS = (
    "Wheat",
    "Sugarcane",
    "Tobacco",
    "Tomato",
    "Onion",
    "Peach_Plum",
    "Citrus",
)
UNSURE_CROP_LABEL = "Unsure / Other"

_UNSURE_ALIASES = {
    "unsure",
    "other",
    "unsure / other",
    "unsure/other",
    "unsure_other",
    "unknown",
    "not sure",
    "پتا نہیں / دیگر",
    "نامعلوم / دیگر",
    "نامعلوم / نور",
}


@dataclass
class PreVisionTriageDecision:
    """Decision when crop context prohibits running the 11-class Apple/Maize/Potato CNN."""

    status: str  # "vision_not_supported_for_crop" | "information_unavailable"
    selected_crop: str
    vision_supported: bool
    advisory_available: bool
    banner_en: str
    banner_ur: str
    banner_ps: str
    knowledge_query: Optional[str] = None
    extension_referral_en: str = ""
    extension_referral_ur: str = ""
    extension_referral_ps: str = ""


@dataclass
class CropMismatchResult:
    """Result when farmer-selected vision crop contradicts the CNN top-1 crop prediction."""

    selected_crop: str
    predicted_crop: str
    predicted_class: str
    headline_en: str
    headline_ur: str
    headline_ps: str
    guidance_en: str
    guidance_ur: str
    guidance_ps: str


def extract_crop_from_class_label(class_name: str) -> str:
    """Extract canonical crop string ('Apple', 'Maize', 'Potato') from a 11-class label."""
    raw = str(class_name).split("___")[0]
    norm = normalize_crop_name(raw)
    if norm in VISION_SUPPORTED_CROPS:
        return norm
    if "corn" in raw.lower() or "maize" in raw.lower():
        return "Maize"
    if "apple" in raw.lower():
        return "Apple"
    if "potato" in raw.lower():
        return "Potato"
    return raw


def normalize_selected_crop(selected_crop: Optional[str]) -> Optional[str]:
    """Normalize explicit UI/API crop selector input while preserving omission as None."""
    if selected_crop is None:
        return None
    raw = str(selected_crop).strip()
    if not raw or raw.startswith("--"):
        return None
    low = raw.lower()
    if low in _UNSURE_ALIASES:
        return UNSURE_CROP_LABEL
    norm = normalize_crop_name(raw)
    return norm if norm else raw


def evaluate_pre_vision_crop_gate(
    selected_crop: Optional[str],
    indexed_crops: Collection[str],
) -> Optional[PreVisionTriageDecision]:
    """Enforce mandatory pre-CNN routing for knowledge-only, uningested, or unsure crops.

    Returns None only when `selected_crop` is omitted (backward compat) or is one of the
    three vision-supported crops ('Apple', 'Maize', 'Potato').
    """
    norm_crop = normalize_selected_crop(selected_crop)
    if norm_crop is None or norm_crop in VISION_SUPPORTED_CROPS:
        return None

    indexed_set = set(indexed_crops)
    if norm_crop in KNOWLEDGE_ONLY_CROPS and norm_crop in indexed_set:
        return PreVisionTriageDecision(
            status="vision_not_supported_for_crop",
            selected_crop=norm_crop,
            vision_supported=False,
            advisory_available=True,
            banner_en=(
                f"Camera diagnosis for {norm_crop} is not yet validated — "
                "showing verified official KP guidance below."
            ),
            banner_ur=(
                f"{norm_crop} کے لیے کیمرہ بیماری کی تشخیص ابھی منظور شدہ نہیں — "
                "نیچے خیبر پختونخوا کی تصدیق شدہ سرکاری رہنمائی پیش کی جا رہی ہے۔"
            ),
            banner_ps=(
                f"د {norm_crop} د پاڼې کمرې تشخیص لا تایید شوی نه دی — "
                "لاندې د خېبر پښتونخوا مستندې لارښوونې وړاندې کېږي."
            ),
            knowledge_query=(
                f"Recommended {norm_crop} production practices, disease prevention, "
                "soil nutrition, and IPM management in Khyber Pakhtunkhwa"
            ),
            extension_referral_en=(
                "For visual symptom confirmation or spray decisions, inspect the field with a KP Agriculture Extension Officer."
            ),
            extension_referral_ur=(
                "بیماری کی بصری تصدیق یا اسپرے کے فیصلے کے لیے مقامی محکمہ زراعت توسیع کے افسر سے مشورہ کریں۔"
            ),
            extension_referral_ps=(
                "د نښو د کره تایید او سپرې پرېکړې لپاره د خېبر پښتونخوا د کرنې ترویج افسر سره مشوره وکړئ."
            ),
        )

    display_target = "Unspecified / Unsure Crop" if norm_crop == UNSURE_CROP_LABEL else norm_crop
    return PreVisionTriageDecision(
        status="information_unavailable",
        selected_crop=norm_crop,
        vision_supported=False,
        advisory_available=False,
        banner_en=(
            f"Camera diagnosis and automated spray advice are unavailable for '{display_target}'. "
            "Visual classification is restricted strictly to validated Apple, Maize, and Potato leaf models."
        ),
        banner_ur=(
            f"'{display_target}' کے لیے کیمرہ تشخیص اور خودکار اسپرے مشورہ دستیاب نہیں۔ "
            "تصویری ماڈل صرف سیب، مکئی اور آلو تک محدود ہے۔"
        ),
        banner_ps=(
            f"د '{display_target}' لپاره د کمرې تشخیص او اتومات سپرې مشوره شتون نلري. "
            "دا کمرې سیسټم یوازې د مڼې، جوارو او پټاټو لپاره تایید شوی دی."
        ),
        knowledge_query=None,
        extension_referral_en=(
            "Do NOT spray blindly. Take physical leaf samples to your nearest KP Agriculture Extension office, ARI Tarnab, or CCRI Pirsabak."
        ),
        extension_referral_ur=(
            "اندازے سے اسپرے ہرگز نہ کریں۔ متاثرہ پتوں کا نمونہ قریبی محکمہ زراعت توسیع یا زرعی تحقیقی مرکز (ARI Tarnab) لے جائیں۔"
        ),
        extension_referral_ps=(
            "په اټکل سره سپرې مه کوئ. د کښت نښې د کرنې نږدې ترویج دفتر یا ARI Tarnab ته یوسئ."
        ),
    )


def evaluate_crop_consistency(
    selected_crop: Optional[str],
    predicted_class: str,
) -> Optional[CropMismatchResult]:
    """Detect contradiction between selected vision crop and CNN predicted crop."""
    norm_selected = normalize_selected_crop(selected_crop)
    if norm_selected is None or norm_selected not in VISION_SUPPORTED_CROPS:
        return None

    predicted_crop = extract_crop_from_class_label(predicted_class)
    if predicted_crop == norm_selected:
        return None

    return CropMismatchResult(
        selected_crop=norm_selected,
        predicted_crop=predicted_crop,
        predicted_class=predicted_class,
        headline_en=(
            f"Crop Selection Mismatch — Selected '{norm_selected}' vs. Visual Match '{predicted_crop}'"
        ),
        headline_ur=(
            f"فصل کے انتخاب میں تضاد — منتخب فصل '{norm_selected}' جبکہ تصویر '{predicted_crop}' سے مشابہ ہے"
        ),
        headline_ps=(
            f"د کښت په ټاکنه کې توپیر — ټاکل شوی '{norm_selected}' خو انځور '{predicted_crop}' ته ورته دی"
        ),
        guidance_en=(
            f"Because you selected {norm_selected} but the leaf pattern matched {predicted_crop} ({predicted_class}), "
            "chemical and disease management advice has been withheld. Please verify your crop selection or retake a clear close-up photo of one single leaf."
        ),
        guidance_ur=(
            f"آپ نے '{norm_selected}' منتخب کیا لیکن تصویر '{predicted_crop}' ({predicted_class}) سے مشابہ پائی گئی۔ "
            "غلط دوا سے بچاؤ کے لیے مشورہ روک دیا گیا ہے۔ براہ کرم فصل کی تصدیق کریں یا ایک واضح پتے کی نئی تصویر لیں۔"
        ),
        guidance_ps=(
            f"تاسو '{norm_selected}' وټاکه خو انځور له '{predicted_crop}' ({predicted_class}) سره ورته و. "
            "د ناسم سپرې مخنیوي لپاره مشوره ودرول شوه؛ مهرباني وکړئ کښت سم وټاکئ یا د یوې روښانه پاڼې نوی عکس واخلئ."
        ),
    )
