"""Real-world field image calibration probe for Phase 3 domain-shift readiness.

Walks an input directory of leaf images (optional subfolder = folder_label) through:
    upload_guard -> quality_gate -> MobileNetV3-Large -> ood_detector -> safety_rules
and saves per-image diagnostics to CSV without modifying trained checkpoint weights.

CLI Usage:
    python -m evaluation.field_probe --input_dir <folder> --output_csv evaluation/field_probe_results.csv
"""

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.security.upload_guard import validate_and_sanitize_upload, UploadValidationError
from src.vision.model import load_vision_checkpoint
from src.vision.preprocessing import get_transforms_for_model
from src.vision.quality_gate import assess_image_quality
from src.vision.ood_detector import OODDetector, extract_penultimate_and_logits
from src.vision.safety_rules import (
    build_differential_diagnosis,
    evaluate_asymmetric_safety_alerts,
)

SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

CSV_FIELDNAMES = [
    "filename",
    "relative_path",
    "folder_label",
    "upload_ok",
    "quality_pass",
    "quality_reasons",
    "blur_laplacian_var",
    "brightness",
    "predicted_class",
    "top1_prob",
    "margin",
    "energy",
    "cos_dist",
    "ood_flagged",
    "ood_reasons",
    "differential_triggered",
    "late_blight_alert_triggered",
    "healthy_monitoring_triggered",
    "cohort",
    "ground_truth_class",
    "error",
]


def load_cohort_manifest(
    cohort_csv: Optional[Path] = None,
    label_map_path: Optional[Path] = None,
) -> Dict[str, Dict[str, str]]:
    """Load optional filename/relative_path/folder_label -> {cohort, ground_truth_class} lookup."""
    records: Dict[str, Dict[str, str]] = {}
    if cohort_csv is not None:
        if not cohort_csv.exists():
            raise FileNotFoundError(f"Cohort CSV file not found: {cohort_csv}")
        with open(cohort_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = str(row.get("relative_path") or row.get("filename") or row.get("folder_label") or "").strip()
                if not key:
                    continue
                records[key] = {
                    "cohort": str(row.get("cohort", "")).strip(),
                    "ground_truth_class": str(row.get("ground_truth_class", "")).strip(),
                }
    if label_map_path is not None:
        import json

        if not label_map_path.exists():
            raise FileNotFoundError(f"Label map file not found: {label_map_path}")
        raw_txt = label_map_path.read_text(encoding="utf-8")
        if label_map_path.suffix.lower() in {".yaml", ".yml"}:
            import yaml
            data = yaml.safe_load(raw_txt) or {}
        else:
            data = json.loads(raw_txt)
        for k, v in data.items():
            key = str(k).strip()
            if isinstance(v, dict):
                records[key] = {
                    "cohort": str(v.get("cohort", "")).strip(),
                    "ground_truth_class": str(v.get("ground_truth_class", "")).strip(),
                }
            else:
                records[key] = {"cohort": str(v).strip(), "ground_truth_class": ""}
    return records


def collect_probe_images(input_dir: Path) -> List[Path]:
    """Recursively collect supported leaf photographs sorted deterministically."""
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    files = [
        p
        for p in sorted(input_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    ]
    return files


def probe_single_image(
    image_path: Path,
    input_root: Path,
    model: torch.nn.Module,
    class_names: List[str],
    ood_detector: OODDetector,
    transform: Any,
    cohort_records: Optional[Dict[str, Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Run one image through upload_guard -> quality_gate -> model -> ood_detector -> safety_rules."""
    rel_path = str(image_path.relative_to(input_root))
    folder_label = (
        image_path.parent.name if image_path.parent.resolve() != input_root.resolve() else "unlabeled"
    )
    meta_hit = {}
    if cohort_records:
        meta_hit = (
            cohort_records.get(rel_path)
            or cohort_records.get(rel_path.replace("\\", "/"))
            or cohort_records.get(image_path.name)
            or cohort_records.get(folder_label)
            or {}
        )

    row: Dict[str, Any] = {
        "filename": image_path.name,
        "relative_path": rel_path,
        "folder_label": folder_label,
        "upload_ok": False,
        "quality_pass": False,
        "quality_reasons": "",
        "blur_laplacian_var": "",
        "brightness": "",
        "predicted_class": "",
        "top1_prob": "",
        "margin": "",
        "energy": "",
        "cos_dist": "",
        "ood_flagged": "",
        "ood_reasons": "",
        "differential_triggered": False,
        "late_blight_alert_triggered": False,
        "healthy_monitoring_triggered": False,
        "cohort": meta_hit.get("cohort", ""),
        "ground_truth_class": meta_hit.get("ground_truth_class", ""),
        "error": "",
    }

    # 1. Upload guard (size, magic-byte MIME, pixel bomb, EXIF/GPS strip)
    try:
        raw_bytes = image_path.read_bytes()
        guard_res = validate_and_sanitize_upload(raw_bytes)
        sanitized_img = guard_res.image
        row["upload_ok"] = True
    except UploadValidationError as uve:
        row["error"] = f"upload_guard:{uve.code}"
        return row
    except Exception as e:
        row["error"] = f"upload_guard:{type(e).__name__}"
        return row

    # 2. Pre-inference quality gate
    q_res = assess_image_quality(sanitized_img)
    row["quality_pass"] = bool(q_res.passed)
    row["quality_reasons"] = "|".join(q_res.reasons)
    row["blur_laplacian_var"] = q_res.metrics.get("blur_laplacian_var", "")
    row["brightness"] = q_res.metrics.get("mean_brightness", "")

    # 3. Vision forward pass + penultimate features (always measured for calibration telemetry)
    tensor = transform(sanitized_img).unsqueeze(0)
    emb_np, logits_np = extract_penultimate_and_logits(model, tensor)
    logits = logits_np[0]
    logits_shifted = logits - np.max(logits)
    exp_l = np.exp(logits_shifted)
    probs = exp_l / np.sum(exp_l)

    sorted_indices = np.argsort(probs)[::-1]
    top1_idx = int(sorted_indices[0])
    top2_preds = [
        {"class_name": class_names[int(idx)], "confidence": float(probs[int(idx)])}
        for idx in sorted_indices[:2]
    ]
    all_preds = [
        {"class_name": class_names[int(idx)], "confidence": float(probs[int(idx)])}
        for idx in sorted_indices
    ]

    pred_class = class_names[top1_idx]
    top1_prob = float(probs[top1_idx])

    # 4. OOD & uncertainty detector
    emb_vec = emb_np[0] if emb_np is not None else None
    ood_res = ood_detector.score_tensors(logits=logits, embedding=emb_vec)

    row["predicted_class"] = pred_class
    row["top1_prob"] = round(top1_prob, 6)
    row["margin"] = round(ood_res.margin, 6)
    row["energy"] = round(ood_res.energy_score, 6)
    row["cos_dist"] = (
        round(ood_res.min_centroid_distance, 6)
        if ood_res.min_centroid_distance is not None
        else ""
    )
    row["ood_flagged"] = not ood_res.is_in_distribution
    row["ood_reasons"] = "|".join(ood_res.reasons)

    # 5. Clinical safety rules (differential diagnosis + asymmetric alerts)
    diff = build_differential_diagnosis(top2_preds)
    alerts = evaluate_asymmetric_safety_alerts(
        {
            "predicted_class": pred_class,
            "confidence": top1_prob,
            "top2_predictions": top2_preds,
            "all_predictions": all_preds,
        }
    )
    alert_ids = {a.rule_id for a in alerts}
    row["differential_triggered"] = diff is not None
    row["late_blight_alert_triggered"] = "late_blight_escalation" in alert_ids
    row["healthy_monitoring_triggered"] = "healthy_borderline_monitoring" in alert_ids

    return row


def run_field_probe(
    input_dir: Path,
    output_csv: Path,
    model: Optional[torch.nn.Module] = None,
    class_names: Optional[List[str]] = None,
    ood_detector: Optional[OODDetector] = None,
    cohort_csv: Optional[Path] = None,
    label_map_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Execute full field calibration probe pipeline on all images in `input_dir`."""
    image_paths = collect_probe_images(input_dir)
    if not image_paths:
        raise RuntimeError(f"No JPG/PNG/WebP images found under: {input_dir}")

    cohort_records = load_cohort_manifest(cohort_csv=cohort_csv, label_map_path=label_map_path)

    if model is None or class_names is None:
        loaded_model, loaded_classes, _, _ = load_vision_checkpoint(
            checkpoint_path=config.MODELS_DIR / "best_crop_model.pt",
            device=torch.device("cpu"),
        )
        model = loaded_model
        class_names = loaded_classes

    model.eval()
    if ood_detector is None:
        ood_detector = OODDetector()
    transform = get_transforms_for_model(model)

    rows: List[Dict[str, Any]] = []
    for img_path in image_paths:
        rows.append(
            probe_single_image(
                image_path=img_path,
                input_root=input_dir,
                model=model,
                class_names=class_names,
                ood_detector=ood_detector,
                transform=transform,
                cohort_records=cohort_records,
            )
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    return pd.DataFrame(rows, columns=CSV_FIELDNAMES)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 2/4 field calibration probe across a folder of leaf photographs."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        required=True,
        help="Path to directory (or labeled subdirectories) of leaf photos.",
    )
    parser.add_argument(
        "--output_csv",
        type=Path,
        default=config.EVALUATION_DIR / "field_probe_results.csv",
        help="Destination CSV path for probe results.",
    )
    parser.add_argument(
        "--cohort_csv",
        type=Path,
        default=None,
        help="Optional CSV mapping filename/relative_path -> cohort & ground_truth_class.",
    )
    parser.add_argument(
        "--label_map",
        type=Path,
        default=None,
        help="Optional JSON/YAML mapping filename or folder_label -> cohort.",
    )
    args = parser.parse_args()

    df = run_field_probe(
        input_dir=args.input_dir,
        output_csv=args.output_csv,
        cohort_csv=args.cohort_csv,
        label_map_path=args.label_map,
    )
    print(f"Field probe finished: {len(df)} images logged to {args.output_csv}")
    print(
        f"Summary -> upload_ok={int(df['upload_ok'].sum())}/{len(df)}, "
        f"quality_pass={int(df['quality_pass'].sum())}/{len(df)}, "
        f"ood_flagged={int(df['ood_flagged'].astype(bool).sum())}/{len(df)}"
    )


if __name__ == "__main__":
    main()
