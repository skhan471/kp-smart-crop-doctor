"""Isolated Field-Robust Vision Retraining Pipeline v2 (models/candidates/ only).

Key upgrades over v1 without ever modifying src/vision/train.py or models/best_crop_model.pt:
1. Aspect-preserving Resize(320) (shortest edge) -> CenterCrop((320, 320)) preventing squashing
   of narrow elongated field lesions (e.g. Maize GLS vs. NLB) on 4:3/16:9 phone photos.
2. Field-realism augmentations (glare/shadow jitter, mild blur, JPEG artifacts, random erasing).
3. Group-isolated splitting by farm_id -> session_id -> leaf_id with zero leakage assertions.
4. Separate Lab Test vs. External Field Test metric reporting (Top-1, Top-2, Macro-F1,
   per-class P/R/F1, Confusion Matrix, ECE, Potato Late Blight FNR).
5. Strict Promotion Gate (--evaluate-candidate) requiring External Field Macro-F1 >= 0.80
   and Potato Late Blight Recall >= 0.99 before recommending human review (never overwrites
   models/best_crop_model.pt).
"""

import argparse
from collections import defaultdict
import csv
from io import BytesIO
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torchvision.transforms as transforms

from evaluation.metrics import compute_classification_metrics
from src import config
from src.data.split import extract_leaf_id
from src.utils import get_device, get_logger, set_seed
from src.vision.crop_triage import evaluate_crop_consistency
from src.vision.model import count_parameters, create_model
from src.vision.ood_detector import OODDetector, extract_penultimate_and_logits
from src.vision.preprocessing import coerce_rgb_pil
from src.vision.quality_gate import assess_image_quality
from src.vision.safety_rules import evaluate_asymmetric_safety_alerts

logger = get_logger(__name__)

V2_SHORTEST_SIDE = 320
V2_CROP_SIZE = (320, 320)
DEFAULT_CANDIDATES_DIR = config.MODELS_DIR / "candidates"
MIN_EXTERNAL_FIELD_MACRO_F1 = 0.80
MIN_LATE_BLIGHT_RECALL = 0.99
LATE_BLIGHT_CLASS = "Potato___Late_blight"


class RandomJPEGCompression:
    """Simulate real rural WhatsApp/3G mobile JPEG re-encoding artifacts."""

    def __init__(self, quality_range: Tuple[int, int] = (38, 88), p: float = 0.35):
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        quality = random.randint(self.quality_range[0], self.quality_range[1])
        buf = BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as decoded:
            return decoded.convert("RGB")


def get_field_eval_transforms_v2(
    shortest_side: int = V2_SHORTEST_SIDE,
    crop_size: Tuple[int, int] = V2_CROP_SIZE,
) -> transforms.Compose:
    """Aspect-ratio-preserving Resize(int shortest_side) -> CenterCrop(320x320)."""
    return transforms.Compose(
        [
            transforms.Resize(int(shortest_side)),
            transforms.CenterCrop(crop_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
        ]
    )


def get_field_train_transforms_v2(
    shortest_side: int = V2_SHORTEST_SIDE,
    crop_size: Tuple[int, int] = V2_CROP_SIZE,
) -> transforms.Compose:
    """Field-realism training augmentation pipeline preserving lesion aspect ratio."""
    return transforms.Compose(
        [
            transforms.Resize(int(round(shortest_side * 1.1))),
            transforms.RandomResizedCrop(crop_size, scale=(0.65, 1.0), ratio=(0.8, 1.25)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.30, contrast=0.25, saturation=0.20, hue=0.04),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.25),
            RandomJPEGCompression(quality_range=(38, 88), p=0.35),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)),
        ]
    )


def resolve_record_group_id(record: Dict[str, Any]) -> str:
    """Resolve leakage isolation group ID prioritizing farm_id > session_id > leaf_id."""
    for field_name in ("farm_id", "session_id", "leaf_id"):
        val = record.get(field_name)
        if val is not None and str(val).strip() and str(val).strip().lower() != "nan":
            return f"{field_name}:{str(val).strip().lower()}"
    fname = str(record.get("filename") or record.get("file_path") or "")
    return f"leaf_id:{extract_leaf_id(fname)}"


def partition_field_v2_records(
    records: List[Dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Partition records with strict group isolation across farm_id, session_id, and leaf_id."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) >= 1e-5:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0.")

    set_seed(random_seed)
    rng = random.Random(random_seed)

    # First index every physical group ID globally so even multi-class farm/session groups stay together
    global_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        copied = dict(rec)
        gid = resolve_record_group_id(copied)
        copied["resolved_group_id"] = gid
        global_groups[gid].append(copied)

    # Group bundles by primary class for stratified allocation
    class_bundles: Dict[str, List[Tuple[str, List[Dict[str, Any]]]]] = defaultdict(list)
    for gid, items in global_groups.items():
        primary_class = str(items[0]["class_name"])
        class_bundles[primary_class].append((gid, items))

    train_records: List[Dict[str, Any]] = []
    val_records: List[Dict[str, Any]] = []
    test_records: List[Dict[str, Any]] = []

    for cls_name in sorted(class_bundles.keys()):
        bundles = list(class_bundles[cls_name])
        rng.shuffle(bundles)
        total_n = sum(len(items) for _, items in bundles)
        target_train = int(round(total_n * train_ratio))
        target_val = int(round(total_n * val_ratio))
        target_test = max(1, total_n - target_train - target_val)

        c_train: List[Dict[str, Any]] = []
        c_val: List[Dict[str, Any]] = []
        c_test: List[Dict[str, Any]] = []

        # Guarantee at least 1 isolated group per split when >= 3 groups exist for the class
        if len(bundles) >= 3:
            c_train.extend(bundles.pop(0)[1])
            c_val.extend(bundles.pop(0)[1])
            c_test.extend(bundles.pop(0)[1])

        for _, items in bundles:
            deficits = {
                "train": target_train - len(c_train),
                "val": target_val - len(c_val),
                "test": target_test - len(c_test),
            }
            chosen = max(deficits.items(), key=lambda kv: kv[1])[0]
            if chosen == "train":
                c_train.extend(items)
            elif chosen == "val":
                c_val.extend(items)
            else:
                c_test.extend(items)

        train_records.extend(c_train)
        val_records.extend(c_val)
        test_records.extend(c_test)

    train_g = {r["resolved_group_id"] for r in train_records}
    val_g = {r["resolved_group_id"] for r in val_records}
    test_g = {r["resolved_group_id"] for r in test_records}
    if (train_g & val_g) or (train_g & test_g) or (val_g & test_g):
        raise AssertionError("Group leakage detected across train/val/test partitions!")

    train_p = {str(r["file_path"]) for r in train_records}
    val_p = {str(r["file_path"]) for r in val_records}
    test_p = {str(r["file_path"]) for r in test_records}
    if (train_p & val_p) or (train_p & test_p) or (val_p & test_p):
        raise AssertionError("File path leakage detected across train/val/test partitions!")

    return train_records, val_records, test_records


class FieldDatasetV2(Dataset):
    """Dataset loader for manifest CSVs supporting cross-platform relative paths and 320px transforms."""

    def __init__(
        self,
        csv_file: Path,
        transform: Optional[transforms.Compose] = None,
        class_to_idx: Optional[Dict[str, int]] = None,
    ):
        self.csv_file = Path(csv_file)
        self.df = pd.read_csv(self.csv_file)
        self.transform = transform

        if class_to_idx is None:
            classes = sorted(self.df["class_name"].unique().tolist())
            self.class_to_idx = {c: i for i, c in enumerate(classes)}
        else:
            self.class_to_idx = dict(class_to_idx)
        self.classes = sorted(self.class_to_idx.keys(), key=lambda c: self.class_to_idx[c])

        if "sample_weight" in self.df.columns:
            self.sample_weights = self.df["sample_weight"].fillna(1.0).astype(float).tolist()
        else:
            self.sample_weights = [1.0] * len(self.df)

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_image_path(self, row: Any) -> Path:
        if "relative_path" in row and pd.notna(row["relative_path"]):
            rel_norm = str(row["relative_path"]).replace("\\", "/").strip()
            candidate = config.PROJECT_ROOT / rel_norm
            if candidate.exists():
                return candidate
        if "file_path" in row and pd.notna(row["file_path"]):
            p = Path(str(row["file_path"]))
            if p.exists():
                return p
        raise FileNotFoundError(f"Image path could not be resolved from row: {dict(row)}")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        p = self._resolve_image_path(row)
        img = coerce_rgb_pil(p)
        if self.transform is not None:
            img = self.transform(img)
        label = self.class_to_idx[str(row["class_name"])]
        return img, label


@torch.no_grad()
def compute_candidate_v2_centroids(
    model: nn.Module,
    train_csv: Path,
    class_to_idx: Dict[str, int],
    val_csv: Optional[Path],
    output_path: Path,
    batch_size: int = 64,
) -> Path:
    """Compute 960-D penultimate class centroids strictly from train_csv using 320px v2 transforms."""
    ordered_classes = [k for k, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    train_loader = DataLoader(
        FieldDatasetV2(train_csv, transform=get_field_eval_transforms_v2(), class_to_idx=class_to_idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    emb_batches: List[np.ndarray] = []
    label_batches: List[np.ndarray] = []
    for xb, yb in train_loader:
        emb_np, _ = extract_penultimate_and_logits(model, xb)
        if emb_np is None:
            raise ValueError("Model must expose penultimate embeddings for centroid calibration.")
        emb_batches.append(emb_np)
        label_batches.append(yb.numpy())

    all_embs = np.concatenate(emb_batches, axis=0)
    all_labels = np.concatenate(label_batches, axis=0)
    all_embs_norm = all_embs / np.clip(np.linalg.norm(all_embs, axis=1, keepdims=True), 1e-8, None)

    centroids: List[np.ndarray] = []
    for cls_idx in range(len(ordered_classes)):
        cls_vecs = all_embs_norm[all_labels == cls_idx]
        if len(cls_vecs) == 0:
            raise ValueError(f"Zero training samples found for class index {cls_idx} during centroid calibration.")
        centroid = cls_vecs.mean(axis=0)
        centroid = centroid / np.clip(np.linalg.norm(centroid), 1e-8, None)
        centroids.append(centroid)
    centroid_matrix = np.stack(centroids, axis=0).astype(np.float32)

    val_metrics: Dict[str, float] = {}
    if val_csv is not None and val_csv.exists():
        val_loader = DataLoader(
            FieldDatasetV2(val_csv, transform=get_field_eval_transforms_v2(), class_to_idx=class_to_idx),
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
    return output_path


@torch.no_grad()
def evaluate_plantdoc_test_for_candidate(
    model: nn.Module,
    plantdoc_root: Path,
    class_names: List[str],
    centroids_path: Path,
) -> Dict[str, Any]:
    """Evaluate a candidate 320px v2 model on untouched PlantDoc `test/` images."""
    from evaluation.plantdoc_baseline import _compute_overlapping_metrics, collect_mapped_plantdoc_samples

    collected = collect_mapped_plantdoc_samples(
        split_dir=Path(plantdoc_root) / "test",
        target_classes=class_names,
    )
    samples = collected["samples"]
    overlapping_classes = collected["present_target_classes"]
    transform = get_field_eval_transforms_v2()
    ood_detector = OODDetector(centroids_path=centroids_path)
    model.eval()

    y_true_raw, y_pred_raw, y_top2_raw = [], [], []
    y_true_acc, y_pred_acc, y_top2_acc = [], [], []
    quality_reject_count = 0
    ood_reject_count = 0
    crop_mismatch_count = 0
    lb_alert_count = 0
    lb_total = 0

    for item in samples:
        pil_img = coerce_rgb_pil(Path(item["file_path"]))
        gt = item["ground_truth_class"]
        gt_crop = item["crop"]

        q_res = assess_image_quality(pil_img)
        if not q_res.passed:
            quality_reject_count += 1

        tensor = transform(pil_img).unsqueeze(0)
        emb_np, logits_np = extract_penultimate_and_logits(model, tensor)
        logits = logits_np[0]
        lg_s = logits - np.max(logits)
        probs = np.exp(lg_s) / np.sum(np.exp(lg_s))
        sorted_idx = np.argsort(probs)[::-1]
        pred_cls = class_names[int(sorted_idx[0])]
        top2_cls = class_names[int(sorted_idx[1])]

        ood_res = ood_detector.score_tensors(logits=logits, embedding=(emb_np[0] if emb_np is not None else None))
        if not ood_res.is_in_distribution:
            ood_reject_count += 1

        mismatch = evaluate_crop_consistency(gt_crop, pred_cls)
        if mismatch is not None:
            crop_mismatch_count += 1

        alerts = evaluate_asymmetric_safety_alerts(
            {
                "predicted_class": pred_cls,
                "confidence": float(probs[int(sorted_idx[0])]),
                "top2_predictions": [
                    {"class_name": pred_cls, "confidence": float(probs[int(sorted_idx[0])])},
                    {"class_name": top2_cls, "confidence": float(probs[int(sorted_idx[1])])},
                ],
                "all_predictions": [
                    {"class_name": class_names[int(i)], "confidence": float(probs[int(i)])}
                    for i in sorted_idx
                ],
            }
        )
        if gt == LATE_BLIGHT_CLASS:
            lb_total += 1
            if any(a.rule_id == "late_blight_escalation" for a in alerts):
                lb_alert_count += 1

        y_true_raw.append(gt)
        y_pred_raw.append(pred_cls)
        y_top2_raw.append([pred_cls, top2_cls])
        if q_res.passed and ood_res.is_in_distribution and mismatch is None:
            y_true_acc.append(gt)
            y_pred_acc.append(pred_cls)
            y_top2_acc.append([pred_cls, top2_cls])

    raw_metrics = _compute_overlapping_metrics(y_true_raw, y_pred_raw, y_top2_raw, overlapping_classes, class_names)
    # Provide canonical macro_f1 alias for promotion gate compatibility
    raw_metrics["macro_f1"] = raw_metrics.get("macro_f1_overlap8", 0.0)
    gated_metrics = _compute_overlapping_metrics(y_true_acc, y_pred_acc, y_top2_acc, overlapping_classes, class_names)
    n = len(y_true_raw)

    return {
        "evaluated_images": n,
        "raw_cnn_metrics": raw_metrics,
        "gated_accepted_metrics": gated_metrics,
        "gating_statistics": {
            "quality_rejected_count": quality_reject_count,
            "quality_rejection_rate": round(quality_reject_count / n, 4) if n else 0.0,
            "ood_flagged_count": ood_reject_count,
            "ood_false_rejection_rate": round(ood_reject_count / n, 4) if n else 0.0,
            "crop_mismatch_abstained_count": crop_mismatch_count,
            "pipeline_accepted_count": len(y_true_acc),
            "pipeline_coverage": round(len(y_true_acc) / n, 4) if n else 0.0,
            "late_blight_escalation_capture_rate_on_lb": round(lb_alert_count / lb_total, 4) if lb_total else None,
        },
    }


@torch.no_grad()
def evaluate_split_v2(
    model: nn.Module,
    csv_path: Path,
    class_names: List[str],
    class_to_idx: Dict[str, int],
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Compute complete classification + calibration + Late Blight FNR metrics on one split CSV."""
    ds = FieldDatasetV2(
        csv_file=csv_path,
        transform=get_field_eval_transforms_v2(),
        class_to_idx=class_to_idx,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()

    targets: List[np.ndarray] = []
    probs_all: List[np.ndarray] = []
    for imgs, labels in loader:
        imgs = imgs.to(device)
        logits = model(imgs)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        probs_all.append(probs)
        targets.append(labels.numpy())

    y_true = np.concatenate(targets) if targets else np.array([], dtype=int)
    y_prob = np.concatenate(probs_all) if probs_all else np.zeros((0, len(class_names)))
    metrics = compute_classification_metrics(y_true, y_prob, class_names)

    lb_metrics = metrics.get("per_class", {}).get(LATE_BLIGHT_CLASS)
    if lb_metrics and lb_metrics.get("support", 0) > 0:
        lb_recall = round(float(lb_metrics["recall"]), 6)
        lb_fnr = round(float(1.0 - lb_recall), 6)
    else:
        lb_recall = None
        lb_fnr = None

    metrics["num_samples"] = int(len(y_true))
    metrics["potato_late_blight_recall"] = lb_recall
    metrics["potato_late_blight_fnr"] = lb_fnr
    return metrics


def evaluate_promotion_gate(
    external_field_metrics: Dict[str, Any],
    min_macro_f1: float = MIN_EXTERNAL_FIELD_MACRO_F1,
    min_late_blight_recall: float = MIN_LATE_BLIGHT_RECALL,
) -> Dict[str, Any]:
    """Strict non-auto-overwriting promotion gate for candidate field checkpoints."""
    reasons: List[str] = []
    ext_f1 = external_field_metrics.get("macro_f1")
    lb_recall = external_field_metrics.get("potato_late_blight_recall")

    if ext_f1 is None or float(ext_f1) < float(min_macro_f1):
        reasons.append(
            f"External field Macro-F1 ({ext_f1}) is below required minimum {min_macro_f1:.2f}."
        )
    if lb_recall is None:
        reasons.append(
            f"External field evaluation lacks '{LATE_BLIGHT_CLASS}' test support."
        )
    elif float(lb_recall) < float(min_late_blight_recall):
        reasons.append(
            f"Potato Late Blight recall ({float(lb_recall):.4f}) is below required minimum {min_late_blight_recall:.2f}."
        )

    passed = len(reasons) == 0
    return {
        "passed": passed,
        "recommendation": "eligible_for_human_review" if passed else "rejected",
        "auto_overwrite_production": False,
        "thresholds": {
            "min_external_field_macro_f1": float(min_macro_f1),
            "min_late_blight_recall": float(min_late_blight_recall),
        },
        "observed": {
            "external_field_macro_f1": ext_f1,
            "potato_late_blight_recall": lb_recall,
            "potato_late_blight_fnr": external_field_metrics.get("potato_late_blight_fnr"),
        },
        "reasons": reasons,
    }


def _assert_safe_candidate_output_dir(output_dir: Path) -> Path:
    resolved = output_dir.resolve()
    prod_model = (config.MODELS_DIR / "best_crop_model.pt").resolve()
    if resolved == config.MODELS_DIR.resolve() or resolved == prod_model or resolved == prod_model.parent:
        raise ValueError(
            f"Refusing to write candidate outputs to production models directory '{resolved}'. "
            "Use models/candidates/<run_name> or a temporary test directory."
        )
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def run_v2_training(
    train_csv: Path,
    val_csv: Path,
    lab_test_csv: Optional[Path] = None,
    field_test_csv: Optional[Path] = None,
    plantdoc_test_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    checkpoint_name: Optional[str] = None,
    backbone_name: str = "mobilenet_v3_large",
    epochs: int = 8,
    batch_size: int = 32,
    learning_rate: float = 2e-4,
    pretrained: bool = True,
    use_weighted_sampler: bool = True,
    random_seed: int = 42,
    device_name: str = "auto",
) -> Dict[str, Any]:
    """Train field-robust candidate checkpoint strictly under `models/candidates/` (or temp dir)."""
    set_seed(random_seed)
    target_dir = _assert_safe_candidate_output_dir(
        output_dir if output_dir is not None else (DEFAULT_CANDIDATES_DIR / f"v2_{int(time.time())}")
    )
    device = torch.device(get_device(device_name))

    train_ds = FieldDatasetV2(train_csv, transform=get_field_train_transforms_v2())
    val_ds = FieldDatasetV2(val_csv, transform=get_field_eval_transforms_v2(), class_to_idx=train_ds.class_to_idx)
    class_names = train_ds.classes
    num_classes = len(class_names)

    has_variable_weights = len(set(round(w, 4) for w in train_ds.sample_weights)) > 1
    if use_weighted_sampler and has_variable_weights:
        gen = torch.Generator().manual_seed(random_seed)
        sampler = WeightedRandomSampler(
            weights=torch.DoubleTensor(train_ds.sample_weights),
            num_samples=len(train_ds),
            replacement=True,
            generator=gen,
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = create_model(backbone_name=backbone_name, num_classes=num_classes, pretrained=pretrained, dropout=0.25)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    best_epoch = 1
    ckpt_filename = checkpoint_name or f"{backbone_name}_v2_candidate.pt"
    ckpt_path = target_dir / ckpt_filename
    history: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * imgs.size(0)
            total += imgs.size(0)

        val_metrics = evaluate_split_v2(
            model=model,
            csv_path=val_csv,
            class_names=class_names,
            class_to_idx=train_ds.class_to_idx,
            device=device,
            batch_size=batch_size,
        )
        ep_row = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(total, 1), 4),
            "val_top1_accuracy": round(float(val_metrics["top1_accuracy"]), 4),
            "val_macro_f1": round(float(val_metrics["macro_f1"]), 4),
        }
        history.append(ep_row)

        if float(val_metrics["macro_f1"]) > best_val_f1:
            best_val_f1 = float(val_metrics["macro_f1"])
            best_epoch = epoch
            torch.save(
                {
                    "pipeline_version": "field_v2",
                    "epoch": epoch,
                    "backbone_name": backbone_name,
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "class_to_idx": train_ds.class_to_idx,
                    "idx_to_class": {str(v): k for k, v in train_ds.class_to_idx.items()},
                    "num_classes": num_classes,
                    "preprocessing": {
                        "resize_shortest_side": V2_SHORTEST_SIDE,
                        "crop_size": list(V2_CROP_SIZE),
                        "aspect_preserving": True,
                        "exif_transpose": True,
                    },
                    "val_macro_f1": best_val_f1,
                },
                ckpt_path,
            )

    # Reload best candidate checkpoint for centroids + separate Lab Test and Field Test evaluation
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    centroids_filename = f"{ckpt_path.stem}_centroids.npz"
    centroids_path = compute_candidate_v2_centroids(
        model=model,
        train_csv=train_csv,
        class_to_idx=train_ds.class_to_idx,
        val_csv=val_csv,
        output_path=target_dir / centroids_filename,
        batch_size=batch_size,
    )

    lab_metrics = (
        evaluate_split_v2(model, lab_test_csv, class_names, train_ds.class_to_idx, device, batch_size)
        if lab_test_csv is not None
        else None
    )
    field_metrics = (
        evaluate_split_v2(model, field_test_csv, class_names, train_ds.class_to_idx, device, batch_size)
        if field_test_csv is not None
        else None
    )
    plantdoc_metrics = (
        evaluate_plantdoc_test_for_candidate(model, plantdoc_test_dir, class_names, centroids_path)
        if plantdoc_test_dir is not None
        else None
    )
    gate_source = (
        field_metrics
        if field_metrics is not None
        else (plantdoc_metrics["raw_cnn_metrics"] if plantdoc_metrics is not None else None)
    )
    gate = evaluate_promotion_gate(gate_source) if gate_source is not None else None

    report = {
        "pipeline_version": "field_v2",
        "backbone_name": backbone_name,
        "checkpoint_path": str(ckpt_path),
        "centroids_path": str(centroids_path),
        "weighted_sampler_active": bool(use_weighted_sampler and has_variable_weights),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 4),
        "parameter_counts": count_parameters(model),
        "history": history,
        "lab_test_metrics": lab_metrics,
        "external_field_test_metrics": field_metrics,
        "plantdoc_test_metrics": plantdoc_metrics,
        "promotion_gate": gate,
    }
    report_path = target_dir / "candidate_eval_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


def run_dry_run_synthetic(output_dir: Optional[Path] = None, random_seed: int = 42) -> Dict[str, Any]:
    """Generate a tiny multi-farm synthetic dataset (including Potato___Late_blight) and run 1 epoch v2 smoke test."""
    target_dir = _assert_safe_candidate_output_dir(
        output_dir if output_dir is not None else (DEFAULT_CANDIDATES_DIR / "dry_run_synthetic")
    )
    synth_img_dir = target_dir / "synthetic_images"
    synth_img_dir.mkdir(parents=True, exist_ok=True)

    classes = [
        "Apple___Apple_scab",
        "Corn_(maize)___Northern_Leaf_Blight",
        LATE_BLIGHT_CLASS,
    ]
    records: List[Dict[str, Any]] = []
    rng = random.Random(random_seed)

    # Create 4 distinct farm/session groups per class (12 groups x 2 captures = 24 images -> non-empty splits)
    idx = 0
    for c_idx, cls_name in enumerate(classes):
        base_color = [(55, 130, 50), (65, 120, 45), (50, 105, 65)][c_idx]
        for grp in range(4):
            farm_id = f"farm_{c_idx}_{grp}"
            for angle in range(2):
                idx += 1
                # Wide 4:3 smartphone shape (480x360) to exercise aspect-preserving Resize(320)
                img = Image.new("RGB", (480, 360), color=base_color)
                draw = ImageDraw.Draw(img)
                for spot in range(4):
                    x0 = 60 + spot * 80 + angle * 5
                    y0 = 70 + spot * 45
                    fill = [(110, 90, 40), (140, 135, 95), (60, 40, 35)][c_idx]
                    draw.rectangle([x0, y0, x0 + 45, y0 + 25], fill=fill)
                fname = f"synth_{c_idx}_{grp}_{angle}.jpg"
                fpath = synth_img_dir / fname
                img.save(fpath, format="JPEG", quality=rng.randint(80, 95))
                records.append(
                    {
                        "file_path": str(fpath),
                        "filename": fname,
                        "class_name": cls_name,
                        "farm_id": farm_id,
                        "session_id": f"sess_{grp}",
                        "leaf_id": f"leaf_{c_idx}_{grp}",
                    }
                )

    train_r, val_r, test_r = partition_field_v2_records(records, random_seed=random_seed)
    manifests_dir = target_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split_rows in [("train", train_r), ("val", val_r), ("lab_test", test_r), ("field_test", test_r)]:
        out_csv = manifests_dir / f"{split_name}.csv"
        pd.DataFrame(split_rows).to_csv(out_csv, index=False)

    return run_v2_training(
        train_csv=manifests_dir / "train.csv",
        val_csv=manifests_dir / "val.csv",
        lab_test_csv=manifests_dir / "lab_test.csv",
        field_test_csv=manifests_dir / "field_test.csv",
        output_dir=target_dir,
        backbone_name="mobilenet_v3_large",
        epochs=1,
        batch_size=4,
        learning_rate=3e-4,
        pretrained=False,
        random_seed=random_seed,
        device_name="cpu",
    )


def evaluate_candidate_artifact(
    candidate_report_or_ckpt: Path,
    field_test_csv: Optional[Path] = None,
    lab_test_csv: Optional[Path] = None,
    min_macro_f1: float = MIN_EXTERNAL_FIELD_MACRO_F1,
    min_late_blight_recall: float = MIN_LATE_BLIGHT_RECALL,
) -> Dict[str, Any]:
    """Run --evaluate-candidate promotion gate on an evaluation JSON report or candidate .pt file."""
    target = Path(candidate_report_or_ckpt)
    if not target.exists():
        raise FileNotFoundError(f"Candidate artifact not found: {target}")

    if target.suffix.lower() == ".json":
        report = json.loads(target.read_text(encoding="utf-8"))
        ext_metrics = report.get("external_field_test_metrics")
        if ext_metrics is None and report.get("plantdoc_test_metrics"):
            ext_metrics = report["plantdoc_test_metrics"].get("raw_cnn_metrics")
        if ext_metrics is None:
            raise ValueError("Candidate report JSON is missing 'external_field_test_metrics' and 'plantdoc_test_metrics'.")
        gate = evaluate_promotion_gate(
            ext_metrics,
            min_macro_f1=min_macro_f1,
            min_late_blight_recall=min_late_blight_recall,
        )
        return {
            "artifact": str(target),
            "lab_test_metrics": report.get("lab_test_metrics"),
            "external_field_test_metrics": ext_metrics,
            "plantdoc_test_metrics": report.get("plantdoc_test_metrics"),
            "promotion_gate": gate,
        }

    if field_test_csv is None:
        raise ValueError("--field-test-csv is required when evaluating a raw .pt checkpoint directly.")

    device = torch.device("cpu")
    ckpt = torch.load(target, map_location=device, weights_only=False)
    class_to_idx = {str(k): int(v) for k, v in ckpt["class_to_idx"].items()}
    class_names = [k for k, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    model = create_model(
        backbone_name=ckpt.get("backbone_name", "mobilenet_v3_large"),
        num_classes=len(class_names),
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    ext_metrics = evaluate_split_v2(model, field_test_csv, class_names, class_to_idx, device)
    lab_metrics = (
        evaluate_split_v2(model, lab_test_csv, class_names, class_to_idx, device)
        if lab_test_csv is not None
        else None
    )
    gate = evaluate_promotion_gate(
        ext_metrics,
        min_macro_f1=min_macro_f1,
        min_late_blight_recall=min_late_blight_recall,
    )
    return {
        "artifact": str(target),
        "lab_test_metrics": lab_metrics,
        "external_field_test_metrics": ext_metrics,
        "promotion_gate": gate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated Field-Robust Vision Retraining Pipeline v2")
    parser.add_argument("--dry-run-synthetic", action="store_true", help="Run 1-epoch offline synthetic CI smoke test.")
    parser.add_argument("--evaluate-candidate", type=Path, default=None, help="Evaluate candidate JSON or .pt checkpoint against promotion gates.")
    parser.add_argument("--train-csv", type=Path, default=None)
    parser.add_argument("--val-csv", type=Path, default=None)
    parser.add_argument("--lab-test-csv", type=Path, default=None)
    parser.add_argument("--field-test-csv", type=Path, default=None)
    parser.add_argument("--plantdoc-test-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-weighted-sampler", action="store_true")
    args = parser.parse_args()

    if args.evaluate_candidate is not None:
        res = evaluate_candidate_artifact(
            candidate_report_or_ckpt=args.evaluate_candidate,
            field_test_csv=args.field_test_csv,
            lab_test_csv=args.lab_test_csv,
        )
        print(json.dumps(res, indent=2))
        return

    if args.dry_run_synthetic:
        res = run_dry_run_synthetic(output_dir=args.output_dir, random_seed=args.seed)
        print(json.dumps(
            {
                "checkpoint_path": res["checkpoint_path"],
                "report_path": res["report_path"],
                "best_val_macro_f1": res["best_val_macro_f1"],
                "promotion_gate": res["promotion_gate"],
            },
            indent=2,
        ))
        return

    if not args.train_csv or not args.val_csv:
        parser.error("Provide --train-csv and --val-csv, or pass --dry-run-synthetic / --evaluate-candidate.")

    res = run_v2_training(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        lab_test_csv=args.lab_test_csv,
        field_test_csv=args.field_test_csv,
        plantdoc_test_dir=args.plantdoc_test_dir,
        output_dir=args.output_dir,
        checkpoint_name=args.checkpoint_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        pretrained=not args.no_pretrained,
        use_weighted_sampler=not args.no_weighted_sampler,
        random_seed=args.seed,
    )
    print(json.dumps(res["promotion_gate"] or {"checkpoint_path": res["checkpoint_path"]}, indent=2))


if __name__ == "__main__":
    main()
