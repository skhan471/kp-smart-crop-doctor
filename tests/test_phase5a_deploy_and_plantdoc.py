"""Phase 5A verification tests: Docker packaging, FARM_JOURNAL_DB_PATH override, and PlantDoc class-mapping audit."""

import json
from pathlib import Path

from PIL import Image
import pytest

from evaluation.plantdoc_baseline import (
    PLANTDOC_TO_TARGET_CLASS,
    collect_mapped_plantdoc_samples,
    inspect_plantdoc_split_inventory,
)
from src import config
from src.db.database import resolve_database_path
from src.db.repository import FarmJournalRepository


def test_dockerfile_and_dockerignore_structure():
    dockerfile = (config.PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    dockerignore = (config.PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")

    # Non-root user, dynamic PORT, offline model guardrails, pre-cached E5, healthcheck
    assert "USER appuser" in dockerfile
    assert "PORT=8000" in dockerfile
    assert "${PORT:-8000}" in dockerfile
    assert "FARM_JOURNAL_DB_PATH=" in dockerfile
    assert "ALLOW_MODEL_DOWNLOAD=0" in dockerfile
    assert "HF_HUB_OFFLINE=1" in dockerfile
    assert "intfloat/multilingual-e5-small" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "/v1/health" in dockerfile
    assert "models/best_crop_model.pt" in dockerfile
    assert "models/best_crop_model_centroids.npz" in dockerfile
    assert "knowledge_base/vector_store/" in dockerfile
    assert "web/" in dockerfile

    for excluded in (
        ".git/",
        "kp_real_data/",
        "social_field_images/",
        "data/external_plantdoc/",
        "data/splits/",
        "tests/",
        "*.db",
    ):
        assert excluded in dockerignore


def test_farm_journal_db_path_env_var_override(monkeypatch, tmp_path):
    custom_db = tmp_path / "container_mount" / "farm_override.db"
    monkeypatch.setenv("FARM_JOURNAL_DB_PATH", str(custom_db))

    assert config.get_database_path() == custom_db
    assert resolve_database_path() == custom_db

    repo = FarmJournalRepository()
    assert repo.db_path == custom_db
    assert custom_db.exists()
    farmer = repo.create_farmer("Container Test Farmer", "en", "mardan_swabi")
    assert repo.get_farmer(farmer["farmer_id"])["display_name"] == "Container Test Farmer"


def test_plantdoc_class_mapping_excludes_unmapped_and_reports_missing_classes(tmp_path):
    # Create synthetic PlantDoc folder structure with 2 overlapping + 2 unmapped classes
    for split in ("train", "test"):
        for folder in ("Apple Scab Leaf", "Potato leaf late blight", "Tomato leaf", "Cherry leaf"):
            d = tmp_path / split / folder
            d.mkdir(parents=True, exist_ok=True)
            img = Image.new("RGB", (256, 256), color=(60, 130, 50))
            img.save(d / "sample_01.jpg", format="JPEG")

    all_11 = sorted(
        list(set(PLANTDOC_TO_TARGET_CLASS.values()))
        + ["Apple___Black_rot", "Corn_(maize)___healthy", "Potato___healthy"]
    )
    assert len(all_11) == 11

    res = collect_mapped_plantdoc_samples(tmp_path / "test", target_classes=all_11)
    assert len(res["samples"]) == 2
    assert set(res["excluded_folders"].keys()) == {"Tomato leaf", "Cherry leaf"}
    assert res["present_target_classes"] == ["Apple___Apple_scab", "Potato___Late_blight"]
    assert len(res["missing_target_classes"]) == 9
    for must_be_missing in ("Apple___Black_rot", "Corn_(maize)___healthy", "Potato___healthy"):
        assert must_be_missing in res["missing_target_classes"]

    inv = inspect_plantdoc_split_inventory(tmp_path, target_classes=all_11)
    assert inv["splits"]["test"]["total_folders"] == 4
    assert inv["splits"]["test"]["total_images"] == 4
    assert inv["splits"]["test"]["mapped_images"] == 2


def test_plantdoc_baseline_report_generated_cleanly():
    rep_path = config.EVALUATION_DIR / "plantdoc_zero_shot_report.json"
    md_path = config.PROJECT_ROOT / "docs" / "PLANTDOC_ZERO_SHOT_BASELINE.md"
    assert rep_path.exists()
    assert md_path.exists()
    data = json.loads(rep_path.read_text(encoding="utf-8"))
    assert data["evaluation_mode"] == "zero_shot_frozen_v1_eval_only"
    assert data["missing_target_classes"] == [
        "Apple___Black_rot",
        "Corn_(maize)___healthy",
        "Potato___healthy",
    ]
    assert data["gating_statistics"]["evaluated_readable_images"] == 71
