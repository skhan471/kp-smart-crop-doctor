"""Dry-run regression tests for the Phase 2 real-world field calibration probe CLI."""

import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from src import config
from src.app.demo_samples import load_demo_image
from evaluation.field_probe import CSV_FIELDNAMES, run_field_probe


def test_field_probe_dry_run_on_demo_and_degraded_samples(tmp_path):
    """Verify field_probe.py processes clean, blurry, and OOD images to CSV without altering weights."""
    model_path = config.MODELS_DIR / "best_crop_model.pt"
    sha_before = hashlib.sha256(model_path.read_bytes()).hexdigest()

    input_dir = tmp_path / "field_photos"
    (input_dir / "Potato___Late_blight").mkdir(parents=True)
    (input_dir / "Corn_(maize)___Common_rust_").mkdir(parents=True)
    (input_dir / "OOD_Noise").mkdir(parents=True)

    # Save clean labeled demo images
    lb_img = load_demo_image("potato_late_blight")
    rust_img = load_demo_image("maize_common_rust")
    assert lb_img is not None and rust_img is not None
    lb_img.save(input_dir / "Potato___Late_blight" / "sample_lb.jpg", format="JPEG")
    rust_img.save(input_dir / "Corn_(maize)___Common_rust_" / "sample_rust.jpg", format="JPEG")

    # Save synthetic blurry image (must fail quality_pass)
    blurry_img = lb_img.filter(ImageFilter.GaussianBlur(radius=6))
    blurry_img.save(input_dir / "Potato___Late_blight" / "blurry_lb.jpg", format="JPEG")

    # Save synthetic non-leaf white-noise image (must trigger ood_flagged)
    rng = np.random.default_rng(123)
    noise_img = Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))
    noise_img.save(input_dir / "OOD_Noise" / "random_noise.png", format="PNG")

    out_csv = tmp_path / "probe_results.csv"
    df = run_field_probe(input_dir=input_dir, output_csv=out_csv)

    assert out_csv.exists()
    df_disk = pd.read_csv(out_csv)
    assert len(df_disk) == 4
    for col in CSV_FIELDNAMES:
        assert col in df_disk.columns

    clean_lb = df_disk[df_disk["filename"] == "sample_lb.jpg"].iloc[0]
    assert bool(clean_lb["upload_ok"]) is True
    assert bool(clean_lb["quality_pass"]) is True
    assert clean_lb["folder_label"] == "Potato___Late_blight"
    assert clean_lb["predicted_class"] == "Potato___Late_blight"
    assert bool(clean_lb["ood_flagged"]) is False
    assert bool(clean_lb["late_blight_alert_triggered"]) is True

    blur_row = df_disk[df_disk["filename"] == "blurry_lb.jpg"].iloc[0]
    assert bool(blur_row["quality_pass"]) is False

    noise_row = df_disk[df_disk["filename"] == "random_noise.png"].iloc[0]
    assert bool(noise_row["ood_flagged"]) is True

    sha_after = hashlib.sha256(model_path.read_bytes()).hexdigest()
    assert sha_after == sha_before
