"""Phase 5B verification tests: PlantDoc curation, zero leakage, combined manifest, Colab notebook & packer."""

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
from PIL import Image, ImageDraw

from src import config
from src.vision.build_v2_manifest import build_combined_v2_manifests
from src.vision.curate_plantdoc import check_filename_contradiction, curate_plantdoc_dataset


def test_collision_free_plantdoc_train_and_untouched_test_counts():
    pd_root = config.DATA_DIR / "external_plantdoc"
    if not pd_root.exists():
        return
    expected_train = {
        "Apple Scab Leaf": 83,
        "Apple rust leaf": 79,
        "Apple leaf": 82,
        "Corn Gray leaf spot": 64,
        "Corn leaf blight": 180,
        "Corn rust leaf": 106,
        "Potato leaf early blight": 109,
        "Potato leaf late blight": 97,
    }
    for folder, cnt in expected_train.items():
        actual = sum(1 for f in (pd_root / "train" / folder).iterdir() if f.is_file())
        assert actual == cnt, f"Expected {cnt} in train/{folder}, found {actual}"

    # Verify PlantDoc test/ remains untouched (236 total, 71 overlapping)
    test_total = sum(1 for f in (pd_root / "test").rglob("*") if f.is_file())
    assert test_total == 236


def test_curate_plantdoc_contradictions_and_zero_test_dhash_leakage(tmp_path):
    assert check_filename_contradiction("Corn leaf blight", "corn-gray-leaf-spot-f5.jpg") == "gray"
    assert check_filename_contradiction("Corn rust leaf", "corn-southern-rust-2.jpg") == "southern"
    assert check_filename_contradiction("Potato leaf early blight", "potato-phytophthora-infestans.jpg") == "phytophthora"
    assert check_filename_contradiction("Potato leaf late blight", "early_blight.jpg") == "early"
    assert check_filename_contradiction("Apple Scab Leaf", "apple_scab_early_infection.jpg") is None

    # Build synthetic train & test PlantDoc trees where one train image is a visual clone of a test image
    pd_root = tmp_path / "plantdoc"
    (pd_root / "train" / "Corn leaf blight").mkdir(parents=True)
    (pd_root / "test" / "Corn leaf blight").mkdir(parents=True)

    import numpy as np

    # Build deterministic high-texture textured leaf images so quality_gate passes cleanly
    rng = np.random.default_rng(123)
    arr1 = rng.integers(55, 115, size=(256, 256, 3), dtype=np.uint8)
    arr1[:, 128:, :] = rng.integers(120, 185, size=(256, 128, 3), dtype=np.uint8)
    img_dup = Image.fromarray(arr1)
    img_dup.save(pd_root / "test" / "Corn leaf blight" / "test_nlb_01.jpg", format="JPEG", quality=95)
    img_dup.save(pd_root / "train" / "Corn leaf blight" / "dup_of_test_01.jpg", format="JPEG", quality=95)

    # Filename contradiction inside Corn leaf blight -> must be rejected
    img_dup.save(pd_root / "train" / "Corn leaf blight" / "corn-gray-leaf-spot-02.jpg", format="JPEG", quality=95)

    # Valid unique textured NLB image with opposite horizontal gradient -> passes quality & differs in dHash
    arr2 = rng.integers(60, 120, size=(256, 256, 3), dtype=np.uint8)
    arr2[:128, :, :] = rng.integers(135, 195, size=(128, 256, 3), dtype=np.uint8)
    arr2[:, :80, :] = rng.integers(30, 80, size=(256, 80, 3), dtype=np.uint8)
    img_clean = Image.fromarray(arr2)
    img_clean.save(pd_root / "train" / "Corn leaf blight" / "valid_nlb_03.jpg", format="JPEG", quality=95)

    out_csv = tmp_path / "plantdoc_curated.csv"
    audit_md = tmp_path / "PLANTDOC_CURATION_AUDIT.md"
    summary = curate_plantdoc_dataset(
        plantdoc_root=pd_root,
        output_csv=out_csv,
        audit_md=audit_md,
        project_root=tmp_path,
    )
    assert summary["total_kept_curated"] == 1
    assert summary["reason_totals"]["excluded_contradiction"] == 1
    assert summary["reason_totals"]["excluded_test_dhash_leak"] == 1
    df = pd.read_csv(out_csv)
    assert len(df) == 1
    assert df.iloc[0]["filename"] == "valid_nlb_03.jpg"


def test_combined_v2_manifest_preserves_11_classes_and_zero_leakage():
    tr_path = config.SPLITS_DATA_DIR / "v2_combined_train.csv"
    va_path = config.SPLITS_DATA_DIR / "v2_combined_val.csv"
    assert tr_path.exists() and va_path.exists()

    df_tr = pd.read_csv(tr_path)
    df_va = pd.read_csv(va_path)
    df_test = pd.read_csv(config.SPLITS_DATA_DIR / "test.csv")

    assert set(df_tr["class_name"].unique()) == set(df_test["class_name"].unique())
    assert set(df_va["class_name"].unique()) == set(df_test["class_name"].unique())
    assert len(df_tr["class_name"].unique()) == 11

    for missing_in_plantdoc in ("Apple___Black_rot", "Corn_(maize)___healthy", "Potato___healthy"):
        assert (df_tr["class_name"] == missing_in_plantdoc).sum() > 0
        assert (df_va["class_name"] == missing_in_plantdoc).sum() > 0

    assert set(df_tr["domain_source"].unique()) == {"plantvillage", "plantdoc"}
    assert set(df_va["domain_source"].unique()) == {"plantvillage", "plantdoc"}
    assert (df_tr[df_tr["domain_source"] == "plantdoc"]["sample_weight"] == 3.0).all()

    tr_paths = set(df_tr["relative_path"].astype(str))
    va_paths = set(df_va["relative_path"].astype(str))
    test_paths = {str(p).replace("\\", "/") for p in df_test["relative_path"]}

    assert tr_paths.isdisjoint(va_paths)
    assert tr_paths.isdisjoint(test_paths)
    assert va_paths.isdisjoint(test_paths)
    assert not any("external_plantdoc/test/" in p for p in (tr_paths | va_paths))


def test_colab_notebook_valid_json_and_pack_bundle_dry_run():
    nb_path = config.PROJECT_ROOT / "notebooks" / "train_field_v2_colab.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6
    full_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "train_field_v2" in full_src
    assert "candidate_field_v2.pt" in full_src
    assert "candidate_field_v2_centroids.npz" in full_src

    proc = subprocess.run(
        [sys.executable, "-m", "scripts.pack_colab_bundle", "--dry-run"],
        cwd=str(config.PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    bundle_info = json.loads(proc.stdout)
    assert bundle_info["missing_targets"] == []
    assert bundle_info["total_files"] > 8000
    assert bundle_info["total_uncompressed_mb"] > 0
