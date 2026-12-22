"""Unit tests for evaluation/analyze_field_probe.py using synthetic CSV fixtures."""

import json
import pandas as pd
import pytest

from evaluation.analyze_field_probe import (
    analyze_field_probe_csv,
    load_label_map,
    render_markdown_summary,
)


def test_field_probe_analyzer_groups_metrics_and_risk_coverage(tmp_path):
    """Verify cohort grouping, percentile stats, OOD rates, Risk-Coverage table, and JSON/MD outputs."""
    csv_path = tmp_path / "synthetic_probe.csv"
    rows = [
        # 2 in-domain usable, correct predictions
        {
            "filename": "img1.jpg",
            "folder_label": "Potato___Late_blight",
            "upload_ok": True,
            "quality_pass": True,
            "blur_laplacian_var": 850.0,
            "brightness": 120.0,
            "predicted_class": "Potato___Late_blight",
            "top1_prob": 0.96,
            "margin": 0.93,
            "energy": -11.2,
            "cos_dist": 0.18,
            "ood_flagged": False,
            "differential_triggered": False,
            "late_blight_alert_triggered": True,
        },
        {
            "filename": "img2.jpg",
            "folder_label": "Maize_Field_Photo",
            "upload_ok": True,
            "quality_pass": True,
            "blur_laplacian_var": 420.0,
            "brightness": 115.0,
            "predicted_class": "Corn_(maize)___Northern_Leaf_Blight",
            "top1_prob": 0.56,
            "margin": 0.14,
            "energy": -7.5,
            "cos_dist": 0.28,
            "ood_flagged": False,
            "differential_triggered": True,
            "late_blight_alert_triggered": False,
        },
        # 1 blurry quality rejection on in-domain folder
        {
            "filename": "img3_blur.jpg",
            "folder_label": "Potato___Late_blight",
            "upload_ok": True,
            "quality_pass": False,
            "blur_laplacian_var": 8.0,
            "brightness": 100.0,
            "predicted_class": "Potato___healthy",
            "top1_prob": 0.41,
            "margin": 0.08,
            "energy": -3.1,
            "cos_dist": 0.65,
            "ood_flagged": True,
            "differential_triggered": True,
            "late_blight_alert_triggered": False,
        },
        # 1 unsupported crop (Wheat)
        {
            "filename": "wheat1.jpg",
            "folder_label": "Wheat_Rust_KP",
            "upload_ok": True,
            "quality_pass": True,
            "blur_laplacian_var": 600.0,
            "brightness": 135.0,
            "predicted_class": "Corn_(maize)___Common_rust_",
            "top1_prob": 0.64,
            "margin": 0.30,
            "energy": -3.8,
            "cos_dist": 0.78,
            "ood_flagged": True,
            "differential_triggered": False,
            "late_blight_alert_triggered": False,
        },
        # 1 non-leaf negative
        {
            "filename": "soil1.jpg",
            "folder_label": "Soil_Negative",
            "upload_ok": True,
            "quality_pass": True,
            "blur_laplacian_var": 300.0,
            "brightness": 95.0,
            "predicted_class": "Apple___Black_rot",
            "top1_prob": 0.42,
            "margin": 0.11,
            "energy": -3.2,
            "cos_dist": 0.89,
            "ood_flagged": True,
            "differential_triggered": True,
            "late_blight_alert_triggered": False,
        },
    ]
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    label_map_path = tmp_path / "label_map.json"
    label_map_path.write_text(
        json.dumps(
            {
                "Potato___Late_blight": "in_domain_field",
                "Maize_Field_Photo": "in_domain_field",
                "Wheat_Rust_KP": "unsupported_crop",
                "Soil_Negative": "non_leaf_negative",
            }
        ),
        encoding="utf-8",
    )

    lmap = load_label_map(label_map_path)
    out_json = tmp_path / "summary.json"
    out_md = tmp_path / "summary.md"

    summary = analyze_field_probe_csv(
        input_csv=csv_path,
        label_map=lmap,
        output_json=out_json,
        output_md=out_md,
    )

    assert out_json.exists() and out_md.exists()
    assert summary["diagnostic_only"] is True
    assert summary["total_rows"] == 5
    assert summary["overall"]["quality_rejection_count"] == 1
    assert summary["overall"]["quality_rejection_rate"] == 0.2
    assert summary["overall"]["late_blight_escalation_rate"] == 0.2

    assert summary["ood_rates"]["ood_combined_true_rejection_rate"] == 1.0
    assert summary["ood_rates"]["unsupported_crop_true_rejection_rate"] == 1.0
    assert summary["ood_rates"]["non_leaf_negative_true_rejection_rate"] == 1.0

    # In-domain had 1 blurry flagged OOD out of 3 total rows (rate 0.3333)
    in_dom = summary["per_cohort"]["in_domain_field"]
    assert in_dom["total_images"] == 3
    assert in_dom["distributions"]["cos_dist"]["median"] == 0.28
    assert in_dom["distributions"]["cos_dist"]["max"] == 0.65

    # Risk-coverage table sweeps thresholds cleanly
    cos_sweep = summary["risk_coverage_table"]["by_max_centroid_distance"]
    assert len(cos_sweep) >= 5
    at_052 = [r for r in cos_sweep if r["threshold_value"] == 0.52][0]
    assert at_052["coverage"] == 1.0
    assert at_052["selective_accuracy"] == 1.0
    assert at_052["ood_true_rejection_rate"] == 1.0

    md_text = out_md.read_text(encoding="utf-8")
    assert "Field Calibration Probe Summary" in md_text
    assert "Diagnostic Risk-Coverage Sweep" in md_text


def test_load_label_map_rejects_invalid_cohort(tmp_path):
    bad_map = tmp_path / "bad.json"
    bad_map.write_text(json.dumps({"folderA": "unknown_cohort"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_label_map(bad_map)


def test_flat_directory_filename_keyed_cohort_csv_mapping(tmp_path):
    """Flat image directories without subfolders map cleanly via filename-keyed cohort_csv."""
    from PIL import Image
    from evaluation.field_probe import load_cohort_manifest, run_field_probe

    flat_dir = tmp_path / "flat_field"
    flat_dir.mkdir(parents=True)
    for idx, (fname, color) in enumerate(
        [
            ("citrus_sample.jpg", (50, 140, 45)),
            ("microscope_slide.jpg", (210, 200, 205)),
            ("field_potato_audit.jpg", (65, 110, 35)),
        ]
    ):
        img = Image.new("RGB", (256, 256), color=color)
        # Draw subtle cross-lines so image is valid non-uniform JPEG
        for k in range(20, 236, 12):
            img.putpixel((k, (k + idx * 7) % 256), (180, 90, 40))
        img.save(flat_dir / fname, format="JPEG", quality=92)

    cohort_csv = tmp_path / "cohorts.csv"
    cohort_csv.write_text(
        "filename,cohort,ground_truth_class\n"
        "citrus_sample.jpg,unsupported_crop,\n"
        "microscope_slide.jpg,non_leaf_negative,\n"
        "field_potato_audit.jpg,unlabeled_field_audit,\n",
        encoding="utf-8",
    )

    manifest = load_cohort_manifest(cohort_csv=cohort_csv)
    assert manifest["citrus_sample.jpg"]["cohort"] == "unsupported_crop"
    assert manifest["microscope_slide.jpg"]["cohort"] == "non_leaf_negative"

    probe_csv = tmp_path / "flat_probe_results.csv"
    df = run_field_probe(input_dir=flat_dir, output_csv=probe_csv, cohort_csv=cohort_csv)
    assert len(df) == 3
    assert set(df["folder_label"]) == {"unlabeled"}
    assert set(df["cohort"]) == {"unsupported_crop", "non_leaf_negative", "unlabeled_field_audit"}

    summary = analyze_field_probe_csv(
        input_csv=probe_csv,
        cohort_csv=cohort_csv,
        output_json=tmp_path / "summary.json",
        output_md=tmp_path / "summary.md",
    )
    assert summary["total_rows"] == 3
    assert set(summary["per_cohort"].keys()) == {
        "unsupported_crop",
        "non_leaf_negative",
        "unlabeled_field_audit",
    }

