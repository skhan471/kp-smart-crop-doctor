"""Unit and smoke tests for isolated Field-Robust Vision Pipeline v2 (src/vision/train_field_v2.py)."""

import json
from pathlib import Path

from PIL import Image
import pytest
import torchvision.transforms as transforms

from src import config
from src.vision.train_field_v2 import (
    LATE_BLIGHT_CLASS,
    RandomJPEGCompression,
    evaluate_candidate_artifact,
    evaluate_promotion_gate,
    get_field_eval_transforms_v2,
    get_field_train_transforms_v2,
    partition_field_v2_records,
    run_dry_run_synthetic,
    run_v2_training,
)


def test_aspect_preserving_resize_320_does_not_squash_wide_phone_image():
    """Resize(320) preserves aspect ratio before CenterCrop((320, 320))."""
    wide_img = Image.new("RGB", (640, 320), color=(40, 140, 40))
    resized = transforms.Resize(320)(wide_img)
    assert resized.size == (640, 320)

    eval_t = get_field_eval_transforms_v2()(wide_img)
    assert tuple(eval_t.shape) == (3, 320, 320)

    jpg_t = RandomJPEGCompression(quality_range=(45, 70), p=1.0)(wide_img)
    assert isinstance(jpg_t, Image.Image) and jpg_t.size == (640, 320)

    train_t = get_field_train_transforms_v2()(wide_img)
    assert tuple(train_t.shape) == (3, 320, 320)


def test_group_isolated_split_prevents_farm_session_leaf_leakage():
    records = []
    for cls_idx, cls_name in enumerate(["Apple___Apple_scab", LATE_BLIGHT_CLASS]):
        for grp in range(6):
            for shot in range(3):
                records.append(
                    {
                        "file_path": f"/data/{cls_idx}_{grp}_{shot}.jpg",
                        "filename": f"img_{cls_idx}_{grp}_{shot}.jpg",
                        "class_name": cls_name,
                        "farm_id": f"farm_{cls_idx}_{grp}",
                        "session_id": f"sess_{grp}",
                        "leaf_id": f"leaf_{grp}_{shot}",
                    }
                )
    tr, va, te = partition_field_v2_records(records, random_seed=42)
    assert tr and va and te

    tr_g = {r["resolved_group_id"] for r in tr}
    va_g = {r["resolved_group_id"] for r in va}
    te_g = {r["resolved_group_id"] for r in te}
    assert tr_g.isdisjoint(va_g)
    assert tr_g.isdisjoint(te_g)
    assert va_g.isdisjoint(te_g)


def test_promotion_gate_enforces_field_f1_and_late_blight_recall():
    weak_f1 = evaluate_promotion_gate(
        {"macro_f1": 0.79, "potato_late_blight_recall": 1.0, "potato_late_blight_fnr": 0.0}
    )
    assert weak_f1["passed"] is False
    assert weak_f1["recommendation"] == "rejected"
    assert weak_f1["auto_overwrite_production"] is False

    weak_lb = evaluate_promotion_gate(
        {"macro_f1": 0.92, "potato_late_blight_recall": 0.95, "potato_late_blight_fnr": 0.05}
    )
    assert weak_lb["passed"] is False
    assert "Potato Late Blight recall" in weak_lb["reasons"][0]

    strong = evaluate_promotion_gate(
        {"macro_f1": 0.85, "potato_late_blight_recall": 0.995, "potato_late_blight_fnr": 0.005}
    )
    assert strong["passed"] is True
    assert strong["recommendation"] == "eligible_for_human_review"
    assert strong["auto_overwrite_production"] is False


def test_dry_run_synthetic_and_production_overwrite_protection(tmp_path):
    # Refuses writing directly into production models/
    with pytest.raises(ValueError, match="Refusing to write candidate outputs"):
        run_dry_run_synthetic(output_dir=config.MODELS_DIR)

    out_dir = tmp_path / "candidates_run"
    report = run_dry_run_synthetic(output_dir=out_dir, random_seed=42)

    assert Path(report["checkpoint_path"]).exists()
    report_path = Path(report["report_path"])
    assert report_path.exists()
    assert report["lab_test_metrics"] is not None
    assert report["external_field_test_metrics"] is not None
    assert "expected_calibration_error" in report["external_field_test_metrics"]
    assert "confusion_matrix" in report["external_field_test_metrics"]
    assert "potato_late_blight_fnr" in report["external_field_test_metrics"]

    # Evaluate saved candidate report artifact via promotion evaluator
    gate_eval = evaluate_candidate_artifact(report_path)
    assert "promotion_gate" in gate_eval
    assert gate_eval["promotion_gate"]["auto_overwrite_production"] is False
