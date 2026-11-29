"""Regression tests for Fix #1 (Phase 0): Preprocessing, label parity, and runtime alignment."""

import json
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image

from src import config
from src.vision.dataset import get_transforms
from src.vision.preprocessing import preprocess_leaf_image, coerce_rgb_pil, get_eval_transforms
from src.vision.model import (
    load_vision_checkpoint,
    resolve_and_validate_class_mapping,
    create_model,
)
from src.explainability.gradcam import preprocess_image_for_model
from src.rag.generator import GroundedAdvisoryGenerator
from src.rag.translator import AgriculturalTranslator


def test_eval_and_inference_preprocessing_pixel_parity(tmp_path):
    """Verify CropDataset eval transform and Grad-CAM/Streamlit inference produce identical tensors."""
    # Asymmetric gradient image of arbitrary resolution (400x300)
    x = np.linspace(0, 255, 300 * 400, dtype=np.uint8).reshape(300, 400)
    rgb = np.stack([x, np.flipud(x), np.fliplr(x)], axis=-1)
    img_path = tmp_path / "asymmetric_leaf.png"
    Image.fromarray(rgb).save(img_path)

    eval_tf = get_transforms("val")
    pil_input = coerce_rgb_pil(img_path)
    eval_tensor = eval_tf(pil_input).unsqueeze(0)

    infer_tensor_a, pil_crop_a = preprocess_image_for_model(img_path)
    infer_tensor_b, pil_crop_b = preprocess_leaf_image(pil_input)

    assert eval_tensor.shape == (1, 3, 224, 224)
    assert pil_crop_a.size == (224, 224)
    assert pil_crop_b.size == (224, 224)
    assert torch.allclose(eval_tensor, infer_tensor_a, atol=1e-6)
    assert torch.allclose(eval_tensor, infer_tensor_b, atol=1e-6)


def test_exif_orientation_transposed_consistently(tmp_path):
    """Verify EXIF orientation tag is transposed identically during Dataset load and inference."""
    arr = np.zeros((100, 60, 3), dtype=np.uint8)
    arr[:40, :, 0] = 255  # Distinct red top stripe
    img = Image.fromarray(arr)
    exif = Image.Exif()
    exif[274] = 6  # Orientation = 270 deg CW (90 deg CCW stored)
    jpeg_path = tmp_path / "exif_rotated.jpg"
    img.save(jpeg_path, exif=exif)

    loaded_pil = coerce_rgb_pil(jpeg_path)
    # After transposing orientation 6, dimensions flip from (60, 100) to (100, 60)
    assert loaded_pil.size == (100, 60)

    t_eval = get_eval_transforms()(loaded_pil).unsqueeze(0)
    t_infer, _ = preprocess_image_for_model(jpeg_path)
    assert torch.allclose(t_eval, t_infer, atol=1e-6)


def test_checkpoint_class_to_idx_parity_and_drift_detection(tmp_path):
    """Verify trained checkpoint class_to_idx parity and explicit error on drift."""
    ckpt_path = config.MODELS_DIR / "best_crop_model.pt"
    model, class_names, class_to_idx, checkpoint = load_vision_checkpoint(ckpt_path)

    assert len(class_names) == 11
    assert model.class_to_idx == class_to_idx
    assert model.class_names == class_names
    assert class_to_idx["Apple___Apple_scab"] == 0
    assert class_to_idx["Potato___healthy"] == 10

    # Tampered label_encoder.json must raise ValueError instead of silently drifting
    bad_le = tmp_path / "bad_label_encoder.json"
    tampered = dict(class_to_idx)
    tampered["Apple___Apple_scab"], tampered["Potato___healthy"] = 10, 0
    bad_le.write_text(json.dumps({"class_to_idx": tampered}), encoding="utf-8")

    with pytest.raises(ValueError, match="Label encoder mismatch"):
        resolve_and_validate_class_mapping(checkpoint, label_encoder_path=bad_le)


def test_synthetic_checkpoint_persists_explicit_class_to_idx(tmp_path):
    """Verify checkpoints containing custom class_to_idx preserve custom index order."""
    custom_classes = ["Zebra___B", "Alpha___A"]
    custom_c2i = {"Zebra___B": 0, "Alpha___A": 1}
    m = create_model("mobilenet_v3_large", num_classes=2, pretrained=False)
    ckpt_file = tmp_path / "custom_ckpt.pt"
    torch.save({
        "epoch": 1,
        "backbone_name": "mobilenet_v3_large",
        "model_state_dict": m.state_dict(),
        "class_names": custom_classes,
        "class_to_idx": custom_c2i,
        "num_classes": 2,
    }, ckpt_file)

    nonexistent_le = tmp_path / "no_le.json"
    loaded_m, loaded_names, loaded_c2i, _ = load_vision_checkpoint(
        ckpt_file, label_encoder_path=nonexistent_le
    )
    assert loaded_names == custom_classes
    assert loaded_c2i == custom_c2i
    assert loaded_m.class_to_idx == custom_c2i


def test_generator_runtime_and_docs_alignment():
    """Verify generator enforces deterministic local_extractive mode and docs match code."""
    gen = GroundedAdvisoryGenerator(
        translator=AgriculturalTranslator(enable_online=False),
        provider="openai",
    )
    assert gen.provider_name == "local_extractive"

    readme_text = (config.PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "LocalExtractiveSynthesizer" in readme_text
    assert "Source-Constrained LLM Synthesis" not in readme_text
    assert "Leaf Image (Wheat, Maize, Tomato, Potato, Citrus, Apple)" not in readme_text

    env_example_text = (config.PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "NUM_CLASSES=11" in env_example_text
    assert "LLM_PROVIDER=local_extractive" in env_example_text
