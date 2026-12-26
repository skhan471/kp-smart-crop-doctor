"""Clinical decision-safety rules for KP Smart Crop Doctor (ISS-01, ISS-07).

Implements:
1. Top-2 Differential Diagnosis with 2 plain-language morphological check
   questions whenever top1 - top2 probability margin is narrow (< 0.25).
2. Asymmetric epidemic safety alerts:
   - Potato Late Blight (Phytophthora infestans) escalation when predicted or
     runner-up/non-negligible probability >= 0.10.
   - Borderline healthy leaf 48-hour re-inspection monitoring rule.
3. Standardized bilingual IPM-first & KP extension-officer treatment notice.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_DIFFERENTIAL_MARGIN: float = 0.25
LATE_BLIGHT_ALERT_MIN_PROB: float = 0.10
BORDERLINE_HEALTHY_CONF_THRESHOLD: float = 0.95
BORDERLINE_HEALTHY_RUNNERUP_THRESHOLD: float = 0.05

IPM_SAFETY_NOTICE_EN: str = (
    "IPM-First & Extension Safety Notice: Prioritize cultural sanitation, resistant seed, and "
    "field scouting before applying fungicides or bactericides. Do not mix or spray unverified "
    "chemicals; verify registered active ingredients, dosage, and pre-harvest intervals with your "
    "local KP Agriculture Extension Officer."
)

IPM_SAFETY_NOTICE_UR: str = (
    "آئی پی ایم (IPM) اور زرعی توسیعی حفاظتی ہدایت: پھپھوند کش یا کیڑے مار اسپرے سے پہلے فصل کی صفائی، "
    "صحت مند بیج اور کھیت کے معائنے کو ترجیح دیں۔ غیر تصدیق شدہ دوائیں ہرگز استعمال نہ کریں اور درست مقدار "
    "و رجسٹرڈ زہر کی تصدیق مقامی محکمہ زراعت توسیع کے افسر سے ضرور کریں۔"
)


@dataclass
class DifferentialDiagnosis:
    """Pairwise visual confirmation prompt when Top-1 and Top-2 classes are close."""

    top1_class: str
    top1_prob: float
    top2_class: str
    top2_prob: float
    margin: float
    pair_key: str
    headline_en: str
    headline_ur: str
    questions_en: List[str] = field(default_factory=list)
    questions_ur: List[str] = field(default_factory=list)


@dataclass
class AsymmetricSafetyAlert:
    """High-consequence disease escalation or borderline-healthy monitoring alert."""

    rule_id: str  # 'late_blight_escalation' | 'healthy_borderline_monitoring'
    severity: str  # 'critical' | 'warning'
    title_en: str
    title_ur: str
    message_en: str
    message_ur: str


_PAIRWISE_QUESTIONS: Dict[Tuple[str, str], Tuple[List[str], List[str]]] = {
    tuple(
        sorted(
            (
                "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
                "Corn_(maize)___Northern_Leaf_Blight",
            )
        )
    ): (
        [
            "Question 1 (Lesion Shape vs. Veins): Are the spots narrow, rectangular, blocky 'matchsticks' strictly bounded by parallel leaf veins (points toward Gray Leaf Spot), OR long cigar/boat-shaped elliptical lesions crossing multiple veins (2.5–15 cm, points toward Northern Leaf Blight)?",
            "Question 2 (Canopy Pattern & Margin): Do lesions appear greasy/translucent tan-gray along lower canopy leaves in morning dew (Gray Leaf Spot), versus dry grayish-green to tan papery streaks spreading upward rapidly (Northern Leaf Blight)?",
        ],
        [
            "سوال 1 (دھبوں کی شکل اور رگیں): کیا دھبے پتلے، مستطیل اور پتے کی متوازی رگوں کے درمیان محدود ہیں (گرے لیف اسپاٹ)، یا لمبے کشتی/سگار نما بیضوی داغ ہیں جو رگوں کو عبور کر کے پھیلتے ہیں (ناردرن لیف بلائٹ)؟",
            "سوال 2 (رنگ اور ساخت): کیا نچلے پتوں پر صبح کی شبنم میں ہلکے سرمئی بھورے چکنے دھبے ہیں (گرے لیف اسپاٹ)، یا خشک سرمئی سبز سے بھورے کاغذ جیسے لمبے داغ تیزی سے اوپر پھیل رہے ہیں (ناردرن لیف بلائٹ)؟",
        ],
    ),
    tuple(sorted(("Potato___Early_blight", "Potato___Late_blight"))): (
        [
            "Question 1 (Target Rings vs. Underside Mold): Do the brown lesions show distinct concentric 'target-board' rings with yellow halos on older lower leaves (Early Blight), OR rapidly expanding dark water-soaked blotches with fine white downy mold underneath in cool mist (Late Blight)?",
            "Question 2 (Speed & Stem Rot): Have symptoms spread across soft stems/petioles causing rapid wet collapse within 24–72 hours after cool humid weather (escalate immediately for Late Blight)?",
        ],
        [
            "سوال 1 (گول حلقے بمقابلہ سفید روئیں): کیا پرانے نچلے پتوں پر گہرے بھورے گول حلقے (ٹارگٹ رنگز) اور پیلا کنارہ ہے (ارلی بلائٹ)، یا ٹھنڈی نمی میں تیزی سے پھیلنے والے پانی سے بھرے سیاہ دھبے جن کے نیچے سفید روئیں نظر آتے ہیں (لیٹ بلائٹ)؟",
            "سوال 2 (پھیلاؤ کی رفتار اور تنے کا گلنا): کیا بیماری نمی کے بعد 24 سے 72 گھنٹوں میں نرم تنوں تک تیزی سے پھیل رہی ہے (لیٹ بلائٹ کی ہنگامی علامت)؟",
        ],
    ),
    tuple(sorted(("Apple___Apple_scab", "Apple___Black_rot"))): (
        [
            "Question 1 (Velvety Olive Scab vs. Frog-Eye Rings): Are the spots dull olive-green to black velvety patches puckering the leaf surface (Apple Scab), OR circular purple-margined spots turning tan in the center ('frog-eye leaf spot', Black Rot)?",
            "Question 2 (Fruit/Canker Check): Do nearby twigs or mummified fruit show sunken dark cankers or concentric rotting rings (Black Rot), versus raised corky dark scab spots on young fruit?",
        ],
        [
            "سوال 1 (مخملی زیتونی دھبے بمقابلہ فراگ آئی): کیا دھبے زیتونی سبز سے سیاہ مخملی نوعیت کے ہیں (ایپل اسکیب)، یا جامنی کنارے والے گول دھبے جن کا مرکز بھورا ہو (بلیک راٹ / فراگ آئی)؟",
            "سوال 2 (شاخوں اور پھل کا معائنہ): کیا قریبی شاخوں یا خشک پھلوں پر گہرے زخم (کینکر) موجود ہیں (بلیک راٹ) یا پھل پر کھرچنے والے داغ (ایپل اسکیب)؟",
        ],
    ),
    tuple(sorted(("Apple___Apple_scab", "Apple___Cedar_apple_rust"))): (
        [
            "Question 1 (Bright Orange-Yellow vs. Olive-Black): Are the upper leaf spots bright yellow-orange with tiny orange/black dots (Cedar Apple Rust), OR olive-green to dark sooty velvety spots (Apple Scab)?",
            "Question 2 (Underside Tube Projections): Look closely under the leaf spot — are there tiny raised pale-orange cup/tube-like projections (aecia) present under the spots (Cedar Apple Rust)?",
        ],
        [
            "سوال 1 (نارنجی پیلا رنگ بمقابلہ زیتونی سیاہ): کیا اوپری سطح پر شوخ زرد نارنجی دھبے ہیں (سیڈر ایپل رسٹ)، یا زیتونی سبز سے سیاہ مخملی دھبے (ایپل اسکیب)؟",
            "سوال 2 (پتے کے نچلے حصے کا معائنہ): کیا دھبے کے عین نیچے چھوٹے نالی نما ابھار موجود ہیں (سیڈر ایپل رسٹ کی خاص علامت)؟",
        ],
    ),
}


def build_differential_diagnosis(
    top2_predictions: List[Dict[str, Any]],
    margin_threshold: float = DEFAULT_DIFFERENTIAL_MARGIN,
) -> Optional[DifferentialDiagnosis]:
    """Build differential diagnosis check questions when Top-1 and Top-2 margins are close."""
    if len(top2_predictions) < 2:
        return None

    c1 = str(top2_predictions[0]["class_name"])
    p1 = float(top2_predictions[0]["confidence"])
    c2 = str(top2_predictions[1]["class_name"])
    p2 = float(top2_predictions[1]["confidence"])
    margin = p1 - p2

    if margin >= margin_threshold:
        return None

    pair_key_tuple = tuple(sorted((c1, c2)))
    pair_key = f"{pair_key_tuple[0]}__vs__{pair_key_tuple[1]}"

    if pair_key_tuple in _PAIRWISE_QUESTIONS:
        q_en, q_ur = _PAIRWISE_QUESTIONS[pair_key_tuple]
    elif c1.endswith("___healthy") or c2.endswith("___healthy"):
        q_en = [
            "Question 1 (Lighting & Early Spots): Tilt the leaf gently in diffused shade — do faint water-soaked spots, pinhead brown specks, or yellowing margins appear away from camera glare?",
            "Question 2 (Lower Canopy Check): Inspect 5–10 shaded lower leaves in the same row for subtle early lesions before treating the field as completely disease-free.",
        ]
        q_ur = [
            "سوال 1 (روشنی اور ابتدائی دھبے): پتے کو ہلکے سائے میں ترچھا کر کے دیکھیں — کیا چمک کے بغیر باریک بھورے نقطے یا پانی سے بھرے ہلکے دھبے نظر آ رہے ہیں؟",
            "سوال 2 (نچلے پتوں کا معائنہ): پودے کو مکمل صحت مند سمجھنے سے پہلے اسی قطار کے 5 سے 10 نچلے اور سائے دار پتوں کا ضرور معائنہ کریں۔",
        ]
    else:
        q_en = [
            "Question 1 (Lesion Shape & Border): Compare spot shape carefully against both candidate diseases (distinct sharp margins or veins vs. diffuse water-soaked edges) across 3–5 leaves.",
            "Question 2 (Underside & Spread): Inspect the leaf underside for fungal spores/mold and verify whether older lower leaves or young upper leaves are affected first.",
        ]
        q_ur = [
            "سوال 1 (دھبوں کی شکل اور کنارے): 3 سے 5 مختلف پتوں پر دھبوں کے کناروں (واضح لکیر یا رگوں تک محدود، یا پھیلے ہوئے پانی نما کنارے) کا دونوں امراض سے موازنہ کریں۔",
            "سوال 2 (نچلی سطح اور پھیلاؤ): پتے کی نچلی سطح پر پھپھوند یا پاؤڈر دیکھیں اور نوٹ کریں کہ بیماری پہلے نچلے پرانے پتوں پر آئی یا اوپر والے نئے پتوں پر۔",
        ]

    return DifferentialDiagnosis(
        top1_class=c1,
        top1_prob=p1,
        top2_class=c2,
        top2_prob=p2,
        margin=margin,
        pair_key=pair_key,
        headline_en=(
            f"Close Differential Match ({p1 * 100:.1f}% vs {p2 * 100:.1f}%, margin {margin * 100:.1f}%) — "
            "Perform these 2 field visual checks before selecting control measures:"
        ),
        headline_ur=(
            f"قریبی مشابہت ({p1 * 100:.1f}% بمقابلہ {p2 * 100:.1f}% — فرق {margin * 100:.1f}%): "
            "علاج منتخب کرنے سے پہلے کھیت میں ان 2 بصری سوالات کی تصدیق کریں:"
        ),
        questions_en=list(q_en),
        questions_ur=list(q_ur),
    )


def _extract_probability_map(
    all_preds: Any,
    top2_preds: List[Dict[str, Any]],
) -> Dict[str, float]:
    """Normalize prediction probabilities from either list-of-dicts or dict-map format."""
    prob_map: Dict[str, float] = {}
    if isinstance(all_preds, dict):
        for cls, val in all_preds.items():
            prob_map[str(cls)] = float(val)
    elif isinstance(all_preds, list):
        for item in all_preds:
            if isinstance(item, dict) and "class_name" in item:
                prob_map[str(item["class_name"])] = float(item.get("confidence", 0.0))

    for item in top2_preds:
        if isinstance(item, dict) and "class_name" in item:
            cls = str(item["class_name"])
            prob_map[cls] = max(prob_map.get(cls, 0.0), float(item.get("confidence", 0.0)))
    return prob_map


def evaluate_asymmetric_safety_alerts(
    prediction_result: Dict[str, Any],
    late_blight_min_prob: float = LATE_BLIGHT_ALERT_MIN_PROB,
    healthy_conf_threshold: float = BORDERLINE_HEALTHY_CONF_THRESHOLD,
    healthy_runnerup_threshold: float = BORDERLINE_HEALTHY_RUNNERUP_THRESHOLD,
    selected_crop: Optional[str] = None,
) -> List[AsymmetricSafetyAlert]:
    """Evaluate high-consequence agronomic monitoring and false-negative mitigation rules."""
    alerts: List[AsymmetricSafetyAlert] = []

    pred_class = str(prediction_result.get("predicted_class", ""))
    confidence = float(prediction_result.get("confidence", 0.0))
    top2_preds = prediction_result.get("top2_predictions") or []
    all_preds = prediction_result.get("all_predictions") or []
    prob_map = _extract_probability_map(all_preds, top2_preds)

    # Extract Potato Late Blight probability
    late_blight_prob = prob_map.get("Potato___Late_blight", 0.0)
    norm_selected_crop: Optional[str] = None
    if selected_crop is not None:
        from src.vision.crop_triage import normalize_selected_crop

        norm_selected_crop = normalize_selected_crop(selected_crop)
    late_blight_crop_allowed = norm_selected_crop is None or norm_selected_crop == "Potato"

    # Asymmetric Rule 1: High-consequence Potato Late Blight epidemic escalation
    # Fires ONLY when selected_crop confirms Potato or crop is omitted/un-gated.
    if late_blight_crop_allowed and (
        pred_class == "Potato___Late_blight"
        or late_blight_prob >= late_blight_min_prob
    ):
        is_primary = pred_class == "Potato___Late_blight"
        prob_pct = late_blight_prob * 100.0 if late_blight_prob > 0 else (confidence * 100.0 if is_primary else 0.0)
        alerts.append(
            AsymmetricSafetyAlert(
                rule_id="late_blight_escalation",
                severity="critical",
                title_en=(
                    "High-Risk Potato Late Blight Alert — Urgent Field Scouting"
                    if is_primary
                    else f"Asymmetric Late Blight Safety Warning ({prob_pct:.1f}% risk signal)"
                ),
                title_ur=(
                    "آلو کے پچھیتی جھلساؤ (لیٹ بلائٹ) کا ہنگامی انتباہ"
                    if is_primary
                    else f"لیٹ بلائٹ کا حفاظتی انتباہ (امکان: {prob_pct:.1f}%)"
                ),
                message_en=(
                    "Potato Late Blight (Phytophthora infestans) can destroy unprotected crops within days "
                    "during cool, humid weather. Immediately scout neighboring plants for water-soaked lesions "
                    "and white underside mold, avoid evening sprinkler irrigation, remove heavily blighted stems, "
                    "and contact your KP Agriculture Extension Officer for verified protectant/systemic scheduling."
                ),
                message_ur=(
                    "آلو کا پچھیتی جھلساؤ (Phytophthora infestans) ٹھنڈے اور نم موسم میں چند دنوں میں پوری فصل تباہ کر سکتا ہے۔ "
                    "فوراً قریبی پودوں کے پتوں کی نچلی سطح پر سفید روئیں اور پانی بھرے دھبے چیک کریں، شام کے وقت اوپری آبپاشی بند رکھیں، "
                    "اور تصدیق شدہ اسپرے پروگرام کے لیے محکمہ زراعت توسیع کے افسر سے فوری رابطہ کریں۔"
                ),
            )
        )

    # Asymmetric Rule 2: Borderline Healthy false-negative protection (48h field re-inspection)
    if pred_class.endswith("___healthy"):
        runner_up_prob = 0.0
        if len(top2_preds) >= 2:
            runner_up_prob = float(top2_preds[1].get("confidence", 0.0))
        else:
            other_probs = [float(p) for cls, p in prob_map.items() if cls != pred_class]
            if other_probs:
                runner_up_prob = max(other_probs)

        if confidence < healthy_conf_threshold or runner_up_prob >= healthy_runnerup_threshold:
            alerts.append(
                AsymmetricSafetyAlert(
                    rule_id="healthy_borderline_monitoring",
                    severity="warning",
                    title_en="Borderline Healthy Result — Re-Inspect Within 48 Hours",
                    title_ur="مشکوک صحت مند نتیجہ — 48 گھنٹوں میں کھیت کا دوبارہ معائنہ کریں",
                    message_en=(
                        f"Healthy confidence is {confidence * 100:.1f}% (secondary signal {runner_up_prob * 100:.1f}%). "
                        "Single-leaf photos can miss early microscopic infections or lower-canopy lesions. "
                        "Do not skip field scouting: re-inspect shaded lower leaves and adjacent plants within 48 hours, "
                        "especially after morning dew, fog, or rainfall."
                    ),
                    message_ur=(
                        f"صحت مند ہونے کا تناسب {confidence * 100:.1f}% ہے (متبادل بیماری کا امکان {runner_up_prob * 100:.1f}%)۔ "
                        "ایک تصویر میں نچلے پتوں یا ابتدائی باریک دھبوں کا نظر آنا ممکن ہے رہ جائے۔ "
                        "48 گھنٹوں کے اندر خاص طور پر صبح کی شبنم یا بارش کے بعد نچلے پتوں کا دوبارہ معائنہ ضرور کریں۔"
                    ),
                )
            )

    return alerts
