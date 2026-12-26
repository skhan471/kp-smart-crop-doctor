"""Audited Zero-Shot External Field Baseline on PlantDoc-Dataset (Frozen v1 Weights).

Evaluates frozen `models/best_crop_model.pt` strictly on PlantDoc `test/` without
retraining, reporting BOTH raw 11-class CNN predictions and crop-gated + OOD-gated
clinical triage metrics across the exact overlapping classes.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.vision.crop_triage import evaluate_crop_consistency, extract_crop_from_class_label
from src.vision.model import load_vision_checkpoint
from src.vision.ood_detector import OODDetector, extract_penultimate_and_logits
from src.vision.preprocessing import coerce_rgb_pil, get_transforms_for_model
from src.vision.quality_gate import assess_image_quality
from src.vision.safety_rules import evaluate_asymmetric_safety_alerts

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Strictly verified class mapping from PlantDoc folder names -> 11-class model labels
PLANTDOC_TO_TARGET_CLASS: Dict[str, str] = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Apple leaf": "Apple___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
}


def inspect_plantdoc_split_inventory(
    dataset_root: Path,
    target_classes: List[str],
    class_mapping: Dict[str, str] = PLANTDOC_TO_TARGET_CLASS,
) -> Dict[str, Any]:
    """Audit train/test folder counts, mapped classes, unmapped folders, and missing target classes."""
    inventory: Dict[str, Dict[str, Any]] = {}
    for split in ("train", "test"):
        split_dir = Path(dataset_root) / split
        folders: Dict[str, int] = {}
        mapped: Dict[str, Dict[str, Any]] = {}
        unmapped: Dict[str, int] = {}
        if split_dir.exists() and split_dir.is_dir():
            for d in sorted(split_dir.iterdir()):
                if not d.is_dir():
                    continue
                cnt = sum(1 for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)
                # Fall back to all files in folder if extension is missing/unusual
                if cnt == 0:
                    cnt = sum(1 for f in d.iterdir() if f.is_file())
                folders[d.name] = cnt
                if d.name in class_mapping:
                    mapped[d.name] = {
                        "target_class": class_mapping[d.name],
                        "count": cnt,
                    }
                else:
                    unmapped[d.name] = cnt
        inventory[split] = {
            "total_folders": len(folders),
            "total_images": sum(folders.values()),
            "mapped_images": sum(v["count"] for v in mapped.values()),
            "mapped_folders": mapped,
            "unmapped_folders": unmapped,
        }

    present_targets_test = {
        v["target_class"]
        for v in inventory["test"]["mapped_folders"].values()
        if v["count"] > 0
    }
    missing_targets = [c for c in target_classes if c not in present_targets_test]

    return {
        "splits": inventory,
        "overlapping_target_classes": sorted(present_targets_test),
        "missing_target_classes": missing_targets,
    }


def collect_mapped_plantdoc_samples(
    split_dir: Path,
    target_classes: List[str],
    class_mapping: Dict[str, str] = PLANTDOC_TO_TARGET_CLASS,
) -> Dict[str, Any]:
    """Collect image paths cleanly for mapped overlapping classes while excluding unmapped folders."""
    samples: List[Dict[str, str]] = []
    excluded_folders: Dict[str, int] = {}
    present_targets = set()

    if not split_dir.exists() or not split_dir.is_dir():
        raise FileNotFoundError(f"PlantDoc split directory not found: {split_dir}")

    for folder in sorted(split_dir.iterdir()):
        if not folder.is_dir():
            continue
        files = sorted(f for f in folder.iterdir() if f.is_file())
        if folder.name not in class_mapping:
            excluded_folders[folder.name] = len(files)
            continue
        gt_label = class_mapping[folder.name]
        if gt_label not in target_classes:
            raise ValueError(f"Mapped label '{gt_label}' not present in model target_classes.")
        if files:
            present_targets.add(gt_label)
        for img_path in files:
            samples.append(
                {
                    "plantdoc_folder": folder.name,
                    "ground_truth_class": gt_label,
                    "crop": extract_crop_from_class_label(gt_label),
                    "file_path": str(img_path),
                    "filename": img_path.name,
                }
            )

    missing_targets = [c for c in target_classes if c not in present_targets]
    return {
        "samples": samples,
        "excluded_folders": excluded_folders,
        "present_target_classes": sorted(present_targets),
        "missing_target_classes": missing_targets,
    }


def detect_filename_noise_notes(plantdoc_folder: str, filename: str) -> List[str]:
    """Flag explicit upstream PlantDoc label anomalies observable directly in filenames."""
    low = filename.lower()
    notes: List[str] = []
    if plantdoc_folder == "Corn leaf blight":
        if "grayls" in low or "grayleaf" in low or "gray-leaf-spot" in low:
            notes.append("filename_indicates_gray_leaf_spot_mislabeled_under_corn_blight")
        if "sclb" in low or "southern" in low:
            notes.append("filename_indicates_southern_corn_leaf_blight_not_northern_blight")
    elif plantdoc_folder == "Corn rust leaf":
        if "southrust" in low or "srust" in low:
            notes.append("filename_indicates_southern_corn_rust")
        if "striprust" in low or "stripe" in low:
            notes.append("filename_indicates_stripe_rust_or_non_common_rust")
    elif plantdoc_folder == "Potato leaf early blight":
        if "phytophthora" in low:
            notes.append("filename_indicates_phytophthora_late_blight_mislabeled_under_early_blight")
        if "tomato" in low:
            notes.append("filename_indicates_tomato_not_potato")
    elif plantdoc_folder == "Apple leaf":
        if "wallpaper" in low:
            notes.append("wallpaper_stock_image")
    return notes


def _compute_overlapping_metrics(
    y_true: List[str],
    y_pred: List[str],
    y_top2: List[List[str]],
    overlapping_classes: List[str],
    all_model_classes: List[str],
) -> Dict[str, Any]:
    """Compute Top-1, Top-2, Macro-F1 (over overlapping classes), per-class stats, and confusion matrix."""
    n = len(y_true)
    if n == 0:
        return {
            "num_samples": 0,
            "top1_accuracy": 0.0,
            "top2_accuracy": 0.0,
            "macro_precision_overlap8": 0.0,
            "macro_recall_overlap8": 0.0,
            "macro_f1_overlap8": 0.0,
            "per_class": {},
            "confusion_matrix_labels": all_model_classes,
            "confusion_matrix": [],
        }

    top1_acc = float(accuracy_score(y_true, y_pred))
    top2_hits = sum(1 for yt, top2 in zip(y_true, y_top2) if yt in top2)
    top2_acc = top2_hits / n

    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=overlapping_classes,
        average=None,
        zero_division=0,
    )
    macro_p = float(np.mean(p_cls))
    macro_r = float(np.mean(r_cls))
    macro_f1 = float(np.mean(f1_cls))

    per_class: Dict[str, Any] = {}
    for idx, cls_name in enumerate(overlapping_classes):
        per_class[cls_name] = {
            "precision": round(float(p_cls[idx]), 4),
            "recall": round(float(r_cls[idx]), 4),
            "f1_score": round(float(f1_cls[idx]), 4),
            "support": int(sup_cls[idx]),
        }

    cm = confusion_matrix(y_true, y_pred, labels=all_model_classes)
    lb_recall = per_class.get("Potato___Late_blight", {}).get("recall")
    lb_fnr = round(1.0 - float(lb_recall), 4) if lb_recall is not None else None

    return {
        "num_samples": n,
        "top1_accuracy": round(top1_acc, 4),
        "top2_accuracy": round(top2_acc, 4),
        "macro_precision_overlap8": round(macro_p, 4),
        "macro_recall_overlap8": round(macro_r, 4),
        "macro_f1_overlap8": round(macro_f1, 4),
        "potato_late_blight_recall": lb_recall,
        "potato_late_blight_fnr": lb_fnr,
        "per_class": per_class,
        "confusion_matrix_labels": all_model_classes,
        "confusion_matrix": cm.tolist(),
    }


@torch.no_grad()
def run_plantdoc_zero_shot_baseline(
    plantdoc_root: Path = config.DATA_DIR / "external_plantdoc",
    checkpoint_path: Path = config.MODELS_DIR / "best_crop_model.pt",
    output_json: Path = config.EVALUATION_DIR / "plantdoc_zero_shot_report.json",
    output_md: Path = config.PROJECT_ROOT / "docs" / "PLANTDOC_ZERO_SHOT_BASELINE.md",
) -> Dict[str, Any]:
    """Run strictly read-only zero-shot PlantDoc test/ evaluation on frozen v1 weights."""
    ckpt_sha256 = hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest()
    model, class_names, _, _ = load_vision_checkpoint(
        checkpoint_path=checkpoint_path,
        device=torch.device("cpu"),
    )
    model.eval()
    ood_detector = OODDetector()
    transform = get_transforms_for_model(model)

    inventory = inspect_plantdoc_split_inventory(
        dataset_root=plantdoc_root,
        target_classes=class_names,
    )
    collected = collect_mapped_plantdoc_samples(
        split_dir=Path(plantdoc_root) / "test",
        target_classes=class_names,
    )
    samples = collected["samples"]
    overlapping_classes = collected["present_target_classes"]

    y_true_raw: List[str] = []
    y_pred_raw: List[str] = []
    y_top2_raw: List[List[str]] = []

    y_true_accepted: List[str] = []
    y_pred_accepted: List[str] = []
    y_top2_accepted: List[List[str]] = []

    quality_reject_count = 0
    ood_reject_count = 0
    crop_mismatch_count = 0
    unreadable_count = 0
    late_blight_alert_on_lb = 0
    late_blight_total = 0
    per_image_rows: List[Dict[str, Any]] = []
    noise_audit_flags: List[Dict[str, Any]] = []

    for item in samples:
        fpath = Path(item["file_path"])
        gt = item["ground_truth_class"]
        gt_crop = item["crop"]
        folder = item["plantdoc_folder"]
        fn_notes = detect_filename_noise_notes(folder, item["filename"])

        try:
            pil_img = coerce_rgb_pil(fpath)
        except Exception as err:
            unreadable_count += 1
            per_image_rows.append(
                {
                    "filename": item["filename"],
                    "plantdoc_folder": folder,
                    "ground_truth_class": gt,
                    "error": str(err),
                }
            )
            continue

        q_res = assess_image_quality(pil_img)
        if not q_res.passed:
            quality_reject_count += 1

        tensor = transform(pil_img).unsqueeze(0)
        emb_np, logits_np = extract_penultimate_and_logits(model, tensor)
        logits = logits_np[0]
        lg_s = logits - np.max(logits)
        probs = np.exp(lg_s) / np.sum(np.exp(lg_s))
        sorted_idx = np.argsort(probs)[::-1]
        top1_idx = int(sorted_idx[0])
        top2_idx = int(sorted_idx[1])

        pred_cls = class_names[top1_idx]
        top1_prob = float(probs[top1_idx])
        top2_cls = class_names[top2_idx]
        top2_prob = float(probs[top2_idx])

        ood_res = ood_detector.score_tensors(
            logits=logits,
            embedding=(emb_np[0] if emb_np is not None else None),
        )
        if not ood_res.is_in_distribution:
            ood_reject_count += 1

        mismatch = evaluate_crop_consistency(gt_crop, pred_cls)
        if mismatch is not None:
            crop_mismatch_count += 1

        pred_stub = {
            "predicted_class": pred_cls,
            "confidence": top1_prob,
            "top2_predictions": [
                {"class_name": pred_cls, "confidence": top1_prob},
                {"class_name": top2_cls, "confidence": top2_prob},
            ],
            "all_predictions": [
                {"class_name": class_names[int(i)], "confidence": float(probs[int(i)])}
                for i in sorted_idx
            ],
        }
        alerts = evaluate_asymmetric_safety_alerts(pred_stub)
        lb_alert = any(a.rule_id == "late_blight_escalation" for a in alerts)
        if gt == "Potato___Late_blight":
            late_blight_total += 1
            if lb_alert:
                late_blight_alert_on_lb += 1

        y_true_raw.append(gt)
        y_pred_raw.append(pred_cls)
        y_top2_raw.append([pred_cls, top2_cls])

        accepted = q_res.passed and ood_res.is_in_distribution and (mismatch is None)
        if accepted:
            y_true_accepted.append(gt)
            y_pred_accepted.append(pred_cls)
            y_top2_accepted.append([pred_cls, top2_cls])

        row = {
            "filename": item["filename"],
            "plantdoc_folder": folder,
            "ground_truth_class": gt,
            "width_px": pil_img.width,
            "height_px": pil_img.height,
            "quality_pass": q_res.passed,
            "quality_reasons": list(q_res.reasons),
            "predicted_class": pred_cls,
            "top1_prob": round(top1_prob, 4),
            "top2_class": top2_cls,
            "top2_prob": round(top2_prob, 4),
            "ood_in_distribution": ood_res.is_in_distribution,
            "ood_reasons": list(ood_res.reasons),
            "cos_dist": round(ood_res.min_centroid_distance, 4) if ood_res.min_centroid_distance is not None else None,
            "energy": round(ood_res.energy_score, 4),
            "crop_mismatch": mismatch is not None,
            "pipeline_accepted": accepted,
            "late_blight_alert": lb_alert,
            "filename_audit_flags": fn_notes,
        }
        per_image_rows.append(row)
        if fn_notes or not q_res.passed:
            noise_audit_flags.append(
                {
                    "filename": item["filename"],
                    "plantdoc_folder": folder,
                    "size": f"{pil_img.width}x{pil_img.height}",
                    "quality_reasons": list(q_res.reasons),
                    "filename_audit_flags": fn_notes,
                }
            )

    raw_metrics = _compute_overlapping_metrics(
        y_true_raw, y_pred_raw, y_top2_raw, overlapping_classes, class_names
    )
    # Include all 11 classes in summary per_class map (highlighting 3 missing classes clearly)
    for m_cls in collected["missing_target_classes"]:
        raw_metrics["per_class"][m_cls] = {
            "precision": None,
            "recall": None,
            "f1_score": None,
            "support": 0,
            "status": "MISSING_FROM_PLANTDOC",
        }

    gated_metrics = _compute_overlapping_metrics(
        y_true_accepted, y_pred_accepted, y_top2_accepted, overlapping_classes, class_names
    )

    n_eval = len(y_true_raw)
    gating_stats = {
        "total_overlapping_test_images": len(samples),
        "evaluated_readable_images": n_eval,
        "unreadable_images": unreadable_count,
        "quality_rejected_count": quality_reject_count,
        "quality_rejection_rate": round(quality_reject_count / n_eval, 4) if n_eval else 0.0,
        "ood_flagged_count": ood_reject_count,
        "ood_false_rejection_rate": round(ood_reject_count / n_eval, 4) if n_eval else 0.0,
        "crop_mismatch_abstained_count": crop_mismatch_count,
        "crop_mismatch_rate": round(crop_mismatch_count / n_eval, 4) if n_eval else 0.0,
        "pipeline_accepted_count": len(y_true_accepted),
        "pipeline_coverage": round(len(y_true_accepted) / n_eval, 4) if n_eval else 0.0,
        "late_blight_escalation_capture_rate_on_lb": (
            round(late_blight_alert_on_lb / late_blight_total, 4) if late_blight_total else None
        ),
    }

    report = {
        "dataset": "PlantDoc-Dataset (pratikkayal/PlantDoc-Dataset, CC BY 4.0)",
        "evaluation_mode": "zero_shot_frozen_v1_eval_only",
        "checkpoint_sha256": ckpt_sha256,
        "inventory": inventory,
        "class_mapping_used": PLANTDOC_TO_TARGET_CLASS,
        "overlapping_target_classes": overlapping_classes,
        "missing_target_classes": collected["missing_target_classes"],
        "gating_statistics": gating_stats,
        "raw_cnn_metrics": raw_metrics,
        "gated_accepted_metrics": gated_metrics,
        "upstream_noise_and_quality_flags": noise_audit_flags,
        "per_image_predictions": per_image_rows,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_plantdoc_markdown_report(report, output_md)
    return report


def _write_plantdoc_markdown_report(report: Dict[str, Any], output_md: Path) -> None:
    inv = report["inventory"]
    raw = report["raw_cnn_metrics"]
    gated = report["gated_accepted_metrics"]
    gate = report["gating_statistics"]

    lines = [
        "# PlantDoc External Zero-Shot Field Baseline (Frozen v1 Weights)",
        "",
        f"- **Dataset:** {report['dataset']}",
        f"- **Model SHA-256:** `{report['checkpoint_sha256']}` (`models/best_crop_model.pt`, frozen zero-shot — zero retraining performed)",
        f"- **Missing Target Classes (0 samples in PlantDoc train & test):** `{', '.join(report['missing_target_classes'])}`",
        "",
        "---",
        "",
        "## 1. Audited Inventory (`data/external_plantdoc/`)",
        "",
        f"- **`train/`:** `{inv['splits']['train']['total_folders']}` folders, `{inv['splits']['train']['total_images']}` total images (`{inv['splits']['train']['mapped_images']}` across 8 mapped overlapping folders)",
        f"- **`test/`:** `{inv['splits']['test']['total_folders']}` folders, `{inv['splits']['test']['total_images']}` total images (`{inv['splits']['test']['mapped_images']}` across 8 mapped overlapping folders)",
        "",
        "| PlantDoc Folder | Mapped Model Target Class | Train Count | Test Count |",
        "|---|---|---:|---:|",
    ]
    for pf, target_cls in PLANTDOC_TO_TARGET_CLASS.items():
        tr_cnt = inv["splits"]["train"]["mapped_folders"].get(pf, {}).get("count", 0)
        te_cnt = inv["splits"]["test"]["mapped_folders"].get(pf, {}).get("count", 0)
        lines.append(f"| `{pf}` | `{target_cls}` | {tr_cnt} | {te_cnt} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Aggregate Zero-Shot Metrics (`n = 71` Overlapping `test/` Images)",
            "",
            "| Evaluation View | Samples Evaluated | Top-1 Accuracy | Top-2 Accuracy | Macro-F1 (8 Overlapping Classes) | Potato Late Blight Recall / FNR |",
            "|---|---:|---:|---:|---:|---:|",
            f"| **Raw Frozen CNN (`best_crop_model.pt`)** | {raw['num_samples']} | {raw['top1_accuracy']:.4f} | {raw['top2_accuracy']:.4f} | **{raw['macro_f1_overlap8']:.4f}** | {raw['potato_late_blight_recall']:.4f} / {raw['potato_late_blight_fnr']:.4f} |",
            f"| **Quality + OOD + Crop-Gated Accepted** | {gated['num_samples']} ({gate['pipeline_coverage']:.2%} coverage) | {gated['top1_accuracy']:.4f} | {gated['top2_accuracy']:.4f} | **{gated['macro_f1_overlap8']:.4f}** | {gated['potato_late_blight_recall'] if gated['potato_late_blight_recall'] is not None else 'N/A'} / {gated['potato_late_blight_fnr'] if gated['potato_late_blight_fnr'] is not None else 'N/A'} |",
            "",
            "### Gating Breakdown on Real-World PlantDoc Overlapping Images (`n = 71`)",
            "",
            f"- **Quality Gate Rejections (`too_small` / `blurry` / exposure):** `{gate['quality_rejected_count']} / {gate['evaluated_readable_images']}` (`{gate['quality_rejection_rate']:.2%}`)",
            f"- **OOD Detector False Rejections on Overlapping Field Crops:** `{gate['ood_flagged_count']} / {gate['evaluated_readable_images']}` (`{gate['ood_false_rejection_rate']:.2%}`)",
            f"- **Crop-Consistency Mismatches Caught (`selected_crop != predicted_crop`):** `{gate['crop_mismatch_abstained_count']} / {gate['evaluated_readable_images']}` (`{gate['crop_mismatch_rate']:.2%}`)",
            f"- **Late Blight Asymmetric Escalation Alert Capture on `Potato___Late_blight`:** `{gate['late_blight_escalation_capture_rate_on_lb']:.2%}`",
            "",
            "---",
            "",
            "## 3. Per-Class Zero-Shot Performance (Raw CNN vs. 11 Target Classes)",
            "",
            "| Target Class | Support | Precision | Recall | F1-Score | Notes |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for cls_name in raw["confusion_matrix_labels"]:
        m = raw["per_class"].get(cls_name, {})
        if m.get("status") == "MISSING_FROM_PLANTDOC":
            lines.append(f"| `{cls_name}` | 0 | — | — | — | MISSING_FROM_PLANTDOC |")
        else:
            lines.append(
                f"| `{cls_name}` | {m['support']} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1_score']:.4f} | Overlapping field test |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Upstream PlantDoc Dataset Noise & Labeling Anomalies Found",
            "",
            "Inspecting `data/external_plantdoc/test/` filenames directly revealed substantive upstream label noise prior to any training (left unmodified here for an honest baseline):",
            "",
        ]
    )
    if not report["upstream_noise_and_quality_flags"]:
        lines.append("_No filename anomalies or quality flags observed._")
    else:
        for fl in report["upstream_noise_and_quality_flags"]:
            lines.append(
                f"- `{fl['plantdoc_folder']}/{fl['filename']}` ({fl['size']}): "
                f"quality={fl['quality_reasons']}, flags={fl['filename_audit_flags']}"
            )

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot PlantDoc field baseline on frozen v1 model.")
    parser.add_argument("--plantdoc-dir", type=Path, default=config.DATA_DIR / "external_plantdoc")
    parser.add_argument("--output-json", type=Path, default=config.EVALUATION_DIR / "plantdoc_zero_shot_report.json")
    parser.add_argument("--output-md", type=Path, default=config.PROJECT_ROOT / "docs" / "PLANTDOC_ZERO_SHOT_BASELINE.md")
    args = parser.parse_args()

    report = run_plantdoc_zero_shot_baseline(
        plantdoc_root=args.plantdoc_dir,
        output_json=args.output_json,
        output_md=args.output_md,
    )
    print(
        json.dumps(
            {
                "overlapping_test_images": report["gating_statistics"]["evaluated_readable_images"],
                "missing_target_classes": report["missing_target_classes"],
                "raw_cnn_metrics": {
                    k: v
                    for k, v in report["raw_cnn_metrics"].items()
                    if k != "confusion_matrix"
                },
                "gating_statistics": report["gating_statistics"],
                "gated_accepted_metrics": {
                    k: v
                    for k, v in report["gated_accepted_metrics"].items()
                    if k != "confusion_matrix"
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
