"""Out-of-distribution (OOD) and uncertainty detector for vision predictions (ISS-01).

Combines softmax confidence, top-1 vs top-2 margin, free-energy score over logits,
and cosine distance to deterministic 960-D MobileNetV3-Large penultimate class
centroids computed from the training split (without modifying model weights).

When an input falls outside the calibrated 11-class envelope (Apple, Maize, Potato),
emits the explicit abstention label:
    "Uncertain / Unsupported Crop — Do Not Spray Blindly"
so misleading single-class spray advice is withheld.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src import config
from src.utils import get_logger
from src.vision.preprocessing import (
    coerce_rgb_pil,
    get_eval_transforms,
    get_transforms_for_model,
)

logger = get_logger(__name__)

DEFAULT_CENTROIDS_PATH: Path = config.MODELS_DIR / "best_crop_model_centroids.npz"

# Empirically anchored thresholds across validation & field stress tests:
#   - v1 Lab (data/splits/val.csv, N=1,377, 224px): 99th pct cos_dist = 0.428, energy = -3.90
#   - v2 Field (v2_combined_val, 320px aspect-preserving): 95th/99th pct cos_dist = 0.329/0.522,
#     95th/99th pct energy = -7.76/-5.54.
# Keeping max_centroid_distance = 0.52 aligns with v2 val p99 (0.522) and protects real field
# leaves (e.g. PlantDoc Potato Late Blight), while upstream quality_gate + mandatory selected_crop
# crop-gating handle blurry synthetic textures and unsupported broad-leaf crops.
DEFAULT_MIN_CONFIDENCE: float = 0.60
DEFAULT_HARD_MIN_CONFIDENCE: float = 0.45
DEFAULT_MAX_ENERGY: float = -4.20
DEFAULT_MAX_CENTROID_COS_DIST: float = 0.52
DEFAULT_BORDERLINE_COS_DIST: float = 0.42
DEFAULT_TEMPERATURE: float = 1.0

UNCERTAIN_OOD_LABEL_EN: str = "Uncertain / Unsupported Crop — Do Not Spray Blindly"
UNCERTAIN_OOD_LABEL_UR: str = "غیر یقینی / غیر معاون فصل — اندازے سے اسپرے ہرگز نہ کریں"


@dataclass
class OODAssessment:
    """Structured uncertainty and OOD gate result for a single leaf image."""

    is_in_distribution: bool
    status: str  # "in_distribution" | "uncertain_or_ood"
    decision_label_en: str
    decision_label_ur: str
    reasons: List[str] = field(default_factory=list)
    confidence: float = 0.0
    margin: float = 0.0
    top2_combined_prob: float = 0.0
    energy_score: float = 0.0
    min_centroid_distance: Optional[float] = None
    nearest_centroid_class: Optional[str] = None
    explanation_en: str = ""
    explanation_ur: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_in_distribution": self.is_in_distribution,
            "status": self.status,
            "decision_label_en": self.decision_label_en,
            "decision_label_ur": self.decision_label_ur,
            "reasons": list(self.reasons),
            "confidence": round(self.confidence, 4),
            "margin": round(self.margin, 4),
            "top2_combined_prob": round(self.top2_combined_prob, 4),
            "energy_score": round(self.energy_score, 4),
            "min_centroid_distance": (
                round(self.min_centroid_distance, 4)
                if self.min_centroid_distance is not None
                else None
            ),
            "nearest_centroid_class": self.nearest_centroid_class,
            "explanation_en": self.explanation_en,
            "explanation_ur": self.explanation_ur,
        }


def extract_penultimate_and_logits(
    model: nn.Module,
    input_tensor: torch.Tensor,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Extract penultimate pooled embeddings (960-D for MobileNetV3-Large) and raw logits."""
    model.eval()
    device = next(model.parameters()).device
    x = input_tensor.to(device)

    with torch.no_grad():
        if (
            hasattr(model, "features")
            and hasattr(model, "avgpool")
            and hasattr(model, "classifier")
        ):
            feat = model.features(x)
            pooled = model.avgpool(feat)
            flat = torch.flatten(pooled, 1)
            logits = model.classifier(flat)
            emb_np = flat.detach().cpu().numpy().astype(np.float32)
            logits_np = logits.detach().cpu().numpy().astype(np.float32)
            return emb_np, logits_np

        logits = model(x)
        return None, logits.detach().cpu().numpy().astype(np.float32)


class _SplitImageDataset(Dataset):
    """Minimal read-only dataset wrapper over split CSVs for deterministic centroid fitting."""

    def __init__(
        self,
        csv_path: Path,
        class_to_idx: Dict[str, int],
        preprocessing_meta: Optional[Dict[str, Any]] = None,
    ):
        self.df = pd.read_csv(csv_path)
        self.class_to_idx = class_to_idx
        self.transform = get_eval_transforms(preprocessing_meta=preprocessing_meta)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        with Image.open(row["file_path"]) as img:
            tensor = self.transform(coerce_rgb_pil(img))
        return tensor, self.class_to_idx[row["class_name"]]


def compute_and_save_class_centroids(
    model: nn.Module,
    train_csv: Path,
    class_to_idx: Dict[str, int],
    val_csv: Optional[Path] = None,
    output_path: Path = DEFAULT_CENTROIDS_PATH,
    batch_size: int = 64,
    preprocessing_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    """Compute normalized penultimate class centroids from train.csv without changing model weights."""
    idx_to_class = {int(v): k for k, v in class_to_idx.items()}
    ordered_classes = [idx_to_class[i] for i in range(len(idx_to_class))]
    effective_meta = preprocessing_meta if preprocessing_meta is not None else getattr(model, "preprocessing_meta", None)

    train_loader = DataLoader(
        _SplitImageDataset(train_csv, class_to_idx, preprocessing_meta=effective_meta),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    emb_batches: List[np.ndarray] = []
    label_batches: List[np.ndarray] = []
    for xb, yb in train_loader:
        emb_np, _ = extract_penultimate_and_logits(model, xb)
        if emb_np is None:
            raise ValueError("Model must expose features/avgpool/classifier to compute centroids.")
        emb_batches.append(emb_np)
        label_batches.append(yb.numpy())

    all_embs = np.concatenate(emb_batches, axis=0)
    all_labels = np.concatenate(label_batches, axis=0)
    norms = np.clip(np.linalg.norm(all_embs, axis=1, keepdims=True), 1e-8, None)
    all_embs_norm = all_embs / norms

    centroids = []
    for cls_idx in range(len(ordered_classes)):
        cls_vecs = all_embs_norm[all_labels == cls_idx]
        if len(cls_vecs) == 0:
            raise ValueError(f"Zero training samples found for class index {cls_idx}.")
        centroid = cls_vecs.mean(axis=0)
        centroid = centroid / np.clip(np.linalg.norm(centroid), 1e-8, None)
        centroids.append(centroid)
    centroid_matrix = np.stack(centroids, axis=0).astype(np.float32)

    val_metrics: Dict[str, float] = {}
    if val_csv is not None and val_csv.exists():
        val_loader = DataLoader(
            _SplitImageDataset(val_csv, class_to_idx, preprocessing_meta=effective_meta),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )
        v_embs, v_logits = [], []
        for xb, _ in val_loader:
            emb_np, lg_np = extract_penultimate_and_logits(model, xb)
            v_embs.append(emb_np)
            v_logits.append(lg_np)
        ve = np.concatenate(v_embs, axis=0)
        vl = np.concatenate(v_logits, axis=0)
        ve_n = ve / np.clip(np.linalg.norm(ve, axis=1, keepdims=True), 1e-8, None)
        cos_dist = 1.0 - np.max(ve_n @ centroid_matrix.T, axis=1)
        lmax = vl.max(axis=1, keepdims=True)
        energy = -(np.log(np.exp(vl - lmax).sum(axis=1)) + lmax.squeeze(1))
        val_metrics = {
            "val_cos_dist_p95": float(np.percentile(cos_dist, 95)),
            "val_cos_dist_p99": float(np.percentile(cos_dist, 99)),
            "val_energy_p95": float(np.percentile(energy, 95)),
            "val_energy_p99": float(np.percentile(energy, 99)),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        centroids=centroid_matrix,
        class_names=np.asarray(ordered_classes, dtype=object),
        train_samples=np.asarray([len(all_labels)], dtype=np.int64),
        val_cos_dist_p95=np.asarray([val_metrics.get("val_cos_dist_p95", np.nan)], dtype=np.float32),
        val_cos_dist_p99=np.asarray([val_metrics.get("val_cos_dist_p99", np.nan)], dtype=np.float32),
        val_energy_p95=np.asarray([val_metrics.get("val_energy_p95", np.nan)], dtype=np.float32),
        val_energy_p99=np.asarray([val_metrics.get("val_energy_p99", np.nan)], dtype=np.float32),
    )
    logger.info(
        f"Saved {len(ordered_classes)} class centroids (dim={centroid_matrix.shape[1]}) to {output_path}"
    )
    return output_path


def load_class_centroids(
    centroids_path: Path = DEFAULT_CENTROIDS_PATH,
) -> Tuple[Optional[np.ndarray], Optional[List[str]]]:
    """Load saved penultimate class centroids (.npz) if available on disk."""
    if not centroids_path.exists():
        return None, None
    try:
        data = np.load(centroids_path, allow_pickle=True)
        centroids = data["centroids"].astype(np.float32)
        class_names = [str(c) for c in data["class_names"].tolist()]
        return centroids, class_names
    except Exception as e:
        logger.warning(f"Failed to load centroids from {centroids_path}: {e}")
        return None, None


class OODDetector:
    """Evaluates whether an input image belongs reliably to the 11-class diagnostic domain."""

    def __init__(
        self,
        centroids: Optional[np.ndarray] = None,
        centroid_class_names: Optional[List[str]] = None,
        centroids_path: Optional[Path] = DEFAULT_CENTROIDS_PATH,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        hard_min_confidence: float = DEFAULT_HARD_MIN_CONFIDENCE,
        max_energy: float = DEFAULT_MAX_ENERGY,
        max_centroid_distance: float = DEFAULT_MAX_CENTROID_COS_DIST,
        borderline_centroid_distance: float = DEFAULT_BORDERLINE_COS_DIST,
        temperature: float = DEFAULT_TEMPERATURE,
    ):
        if centroids is not None:
            norms = np.clip(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-8, None)
            self.centroids: Optional[np.ndarray] = (centroids / norms).astype(np.float32)
            self.centroid_class_names = centroid_class_names
        elif centroids_path is not None:
            loaded, loaded_names = load_class_centroids(centroids_path)
            self.centroids = loaded
            self.centroid_class_names = loaded_names
        else:
            self.centroids = None
            self.centroid_class_names = None

        self.min_confidence = min_confidence
        self.hard_min_confidence = hard_min_confidence
        self.max_energy = max_energy
        self.max_centroid_distance = max_centroid_distance
        self.borderline_centroid_distance = borderline_centroid_distance
        self.temperature = temperature

    def score_tensors(
        self,
        logits: np.ndarray,
        embedding: Optional[np.ndarray] = None,
    ) -> OODAssessment:
        """Compute confidence, margin, energy score, centroid distance, and accept/abstain decision."""
        lg = np.asarray(logits, dtype=np.float32).reshape(-1)
        lg_shifted = lg - np.max(lg)
        exp_lg = np.exp(lg_shifted)
        probs = exp_lg / np.sum(exp_lg)
        sorted_probs = np.sort(probs)

        top1_prob = float(sorted_probs[-1])
        top2_prob = float(sorted_probs[-2]) if len(sorted_probs) >= 2 else 0.0
        margin = top1_prob - top2_prob
        top2_combined = top1_prob + top2_prob

        # Free energy score: E(x) = -T * log sum_k exp(logit_k / T)
        scaled = lg / self.temperature
        smax = float(np.max(scaled))
        energy_score = -self.temperature * float(
            np.log(np.sum(np.exp(scaled - smax))) + smax
        )

        min_cos_dist: Optional[float] = None
        nearest_cls: Optional[str] = None
        if embedding is not None and self.centroids is not None:
            emb_vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
            emb_norm = float(np.linalg.norm(emb_vec))
            if emb_vec.shape[0] == self.centroids.shape[1] and emb_norm > 1e-8:
                cos_sims = self.centroids @ (emb_vec / emb_norm)
                best_idx = int(np.argmax(cos_sims))
                min_cos_dist = 1.0 - float(cos_sims[best_idx])
                if self.centroid_class_names and best_idx < len(self.centroid_class_names):
                    nearest_cls = self.centroid_class_names[best_idx]

        reasons: List[str] = []

        if top1_prob < self.hard_min_confidence:
            reasons.append("very_low_confidence")

        if min_cos_dist is not None and min_cos_dist > self.max_centroid_distance:
            reasons.append("high_centroid_distance")

        if energy_score > self.max_energy:
            reasons.append("high_energy")

        # Low softmax confidence (< 0.60) is tolerated ONLY if feature embedding is firmly
        # inside a 2-class differential competition (e.g. 54% GLS vs 44% NLB on real Maize leaf).
        is_close_supported_pair = (
            top1_prob >= self.hard_min_confidence
            and top2_combined >= 0.78
            and (min_cos_dist is None or min_cos_dist <= self.borderline_centroid_distance)
            and energy_score <= (self.max_energy - 0.8)
        )
        if top1_prob < self.min_confidence and not is_close_supported_pair:
            reasons.append("low_confidence")

        is_in_dist = len(reasons) == 0
        if is_in_dist:
            return OODAssessment(
                is_in_distribution=True,
                status="in_distribution",
                decision_label_en="In-Domain Supported Condition",
                decision_label_ur="تصدیق شدہ معاون فصل کی کیفیت",
                reasons=[],
                confidence=top1_prob,
                margin=margin,
                top2_combined_prob=top2_combined,
                energy_score=energy_score,
                min_centroid_distance=min_cos_dist,
                nearest_centroid_class=nearest_cls,
                explanation_en="Prediction metrics fall within calibrated 11-class feature and confidence bounds.",
                explanation_ur="تصویر کے فیچرز اور ماڈل کا اعتماد 11 معاون امراض کے دائرے کے اندر ہیں۔",
            )

        dist_note = (
            f", feature centroid distance={min_cos_dist:.3f}"
            if min_cos_dist is not None
            else ""
        )
        return OODAssessment(
            is_in_distribution=False,
            status="uncertain_or_ood",
            decision_label_en=UNCERTAIN_OOD_LABEL_EN,
            decision_label_ur=UNCERTAIN_OOD_LABEL_UR,
            reasons=reasons,
            confidence=top1_prob,
            margin=margin,
            top2_combined_prob=top2_combined,
            energy_score=energy_score,
            min_centroid_distance=min_cos_dist,
            nearest_centroid_class=nearest_cls,
            explanation_en=(
                f"Input image does not reliably match the 11 supported leaf classes "
                f"(Apple, Maize, Potato). Uncertainty triggers: {', '.join(reasons)} "
                f"(confidence={top1_prob * 100:.1f}%, energy={energy_score:.2f}{dist_note}). "
                "Specific chemical treatment advice has been withheld — verify crop species or "
                "consult your local KP Agriculture Extension Officer before spraying."
            ),
            explanation_ur=(
                "یہ تصویر ماڈل کی 11 تصدیق شدہ بیماریوں (سیب، مکئی، آلو) سے واضح مطابقت نہیں رکھتی "
                f"(اعتماد={top1_prob * 100:.1f}%)۔ اندازے سے کسی کیڑے مار یا پھپھوند کش اسپرے کا مشورہ "
                "روک دیا گیا ہے۔ براہِ کرم فصل کی تصدیق کریں یا مقامی محکمہ زراعت توسیع کے افسر سے مشورہ کریں۔"
            ),
        )

    def evaluate_image(
        self,
        model: nn.Module,
        image: Image.Image,
    ) -> OODAssessment:
        """Preprocess image identically to vision inference and evaluate OOD/uncertainty state."""
        rgb = coerce_rgb_pil(image)
        tensor = get_transforms_for_model(model)(rgb).unsqueeze(0)
        emb_np, logits_np = extract_penultimate_and_logits(model, tensor)
        return self.score_tensors(logits=logits_np[0], embedding=(emb_np[0] if emb_np is not None else None))
