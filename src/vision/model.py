"""Model architectures and checkpoint-validated loaders for transfer learning vision classification.

Supports MobileNetV3-Large (primary candidate) and EfficientNet-B0 (benchmark).
"""

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Dict, Any, List, Optional, Tuple
import requests
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    EfficientNet_B0_Weights,
)

from src import config
from src.utils import get_logger
from src.vision.preprocessing import (
    get_preprocessing_metadata,
    resolve_preprocessing_spec,
)

logger = get_logger(__name__)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count trainable, non-trainable, and total parameters of a model."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {
        "trainable_parameters": trainable,
        "non_trainable_parameters": total - trainable,
        "total_parameters": total,
    }


def get_model_size_mb(file_path: Path) -> float:
    """Return model checkpoint file size in megabytes (MB)."""
    p = Path(file_path)
    if p.exists():
        return round(p.stat().st_size / (1024 * 1024), 2)
    return 0.0


def create_model(
    backbone_name: str = "mobilenet_v3_large",
    num_classes: int = 11,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Instantiate and configure transfer learning model with customized classification head.

    Args:
        backbone_name: 'mobilenet_v3_large' or 'efficientnet_b0'.
        num_classes: Number of target disease/healthy classes (default: 11).
        pretrained: Whether to load ImageNet pre-trained weights (default: True).
        dropout: Dropout probability in classification head (default: 0.2).

    Returns:
        Configured PyTorch nn.Module.
    """
    normalized_name = backbone_name.lower().replace("-", "_")

    if normalized_name == "mobilenet_v3_large":
        weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)

        # In MobileNetV3-Large, classifier is Sequential:
        # [0] Linear(960, 1024), [1] Hardswish(), [2] Dropout(p=0.2), [3] Linear(1024, 1000)
        in_features = model.classifier[3].in_features
        model.classifier[2] = nn.Dropout(p=dropout)
        model.classifier[3] = nn.Linear(in_features, num_classes)
        model.backbone_name = "mobilenet_v3_large"

    elif normalized_name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)

        # In EfficientNet-B0, classifier is Sequential:
        # [0] Dropout(p=0.2), [1] Linear(1280, 1000)
        in_features = model.classifier[1].in_features
        model.classifier[0] = nn.Dropout(p=dropout)
        model.classifier[1] = nn.Linear(in_features, num_classes)
        model.backbone_name = "efficientnet_b0"

    else:
        raise ValueError(
            f"Unsupported backbone: '{backbone_name}'. "
            f"Supported options: ['mobilenet_v3_large', 'efficientnet_b0']."
        )

    logger.info(
        f"Initialized {model.backbone_name} with {num_classes} classes. "
        f"Parameters: {count_parameters(model)['total_parameters']:,} total."
    )
    return model


def _compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a binary file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def ensure_vision_checkpoint(
    checkpoint_path: Path = config.MODELS_DIR / "best_crop_model.pt",
    metadata_path: Optional[Path] = None,
    download_url: Optional[str] = None,
    expected_sha256: Optional[str] = None,
    timeout_seconds: int = 120,
) -> Path:
    """Ensure the vision checkpoint exists locally, downloading atomically with SHA-256 verification if missing.

    No network request is ever made when `checkpoint_path` already exists on disk.
    Downloads only when the file is missing AND a release asset URL is explicitly provided
    or available via `MODEL_DOWNLOAD_URL` / companion metadata `release_asset_url` alongside
    a known expected SHA-256 digest.
    """
    ckpt_path = Path(checkpoint_path)
    if ckpt_path.exists():
        return ckpt_path

    meta_path = (
        Path(metadata_path)
        if metadata_path is not None
        else ckpt_path.with_name(f"{ckpt_path.stem}_metadata.json")
    )
    meta: Dict[str, Any] = {}
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

    exp_sha = expected_sha256 or meta.get("checkpoint_sha256")
    is_default_prod_target = ckpt_path.resolve() == (config.MODELS_DIR / "best_crop_model.pt").resolve()
    env_url = os.getenv("MODEL_DOWNLOAD_URL") if (meta_path.exists() or is_default_prod_target or metadata_path is not None) else None
    url = download_url or env_url or meta.get("release_asset_url")

    if not url:
        raise FileNotFoundError(
            f"Model checkpoint not found at {ckpt_path} and no MODEL_DOWNLOAD_URL or "
            f"release_asset_url in {meta_path} is configured."
        )
    if not exp_sha:
        raise ValueError(
            f"Refusing unverified checkpoint download for {ckpt_path}: expected SHA-256 is missing."
        )

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        logger.info(f"Checkpoint '{ckpt_path.name}' missing locally; downloading from release asset...")
        hasher = hashlib.sha256()
        with tempfile.NamedTemporaryFile(
            dir=str(ckpt_path.parent),
            prefix=f".{ckpt_path.stem}_",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            with requests.get(str(url), stream=True, timeout=timeout_seconds) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        tmp_file.write(chunk)
                        hasher.update(chunk)

        actual_sha = hasher.hexdigest()
        if actual_sha.lower() != str(exp_sha).strip().lower():
            tmp_path.unlink(missing_ok=True)
            raise ValueError(
                f"Downloaded checkpoint SHA-256 mismatch for {ckpt_path}: "
                f"expected {exp_sha}, got {actual_sha}."
            )

        os.replace(str(tmp_path), str(ckpt_path))
        logger.info(f"Verified and staged checkpoint '{ckpt_path.name}' (sha256={actual_sha[:12]}).")
        return ckpt_path
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def resolve_and_validate_class_mapping(
    checkpoint: Dict[str, Any],
    label_encoder_path: Optional[Path] = None,
    companion_metadata_path: Optional[Path] = None,
) -> Tuple[List[str], Dict[str, int]]:
    """Extract class_names and class_to_idx directly from checkpoint metadata and prevent drift.

    Args:
        checkpoint: Loaded PyTorch checkpoint dictionary.
        label_encoder_path: Optional path to external label_encoder.json to cross-check.
        companion_metadata_path: Optional companion metadata JSON path to cross-check.

    Returns:
        Tuple of (ordered class_names list, class_to_idx dict).

    Raises:
        ValueError: If checkpoint lacks class metadata or external label mappings contradict it.
    """
    if "class_to_idx" in checkpoint and checkpoint["class_to_idx"]:
        ckpt_class_to_idx = {str(k): int(v) for k, v in checkpoint["class_to_idx"].items()}
        expected_indices = list(range(len(ckpt_class_to_idx)))
        if sorted(ckpt_class_to_idx.values()) != expected_indices:
            raise ValueError(
                f"Invalid contiguous indices in checkpoint class_to_idx: {ckpt_class_to_idx}"
            )
        class_names = [
            name for name, _ in sorted(ckpt_class_to_idx.items(), key=lambda kv: kv[1])
        ]
    elif "class_names" in checkpoint and checkpoint["class_names"]:
        class_names = list(checkpoint["class_names"])
        ckpt_class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    else:
        raise ValueError(
            "Checkpoint is missing both 'class_to_idx' and 'class_names' metadata. "
            "Refusing to guess class indices."
        )

    num_classes = int(checkpoint.get("num_classes", len(class_names)))
    if num_classes != len(class_names):
        raise ValueError(
            f"Checkpoint num_classes ({num_classes}) does not match class_names length ({len(class_names)})."
        )

    # Cross-check companion metadata JSON if provided and present
    if companion_metadata_path and companion_metadata_path.exists():
        with open(companion_metadata_path, "r", encoding="utf-8") as f:
            comp = json.load(f)
        comp_c2i = comp.get("class_to_idx")
        if comp_c2i is not None and comp_c2i != ckpt_class_to_idx:
            raise ValueError(
                f"Companion model metadata mismatch at {companion_metadata_path}: "
                f"expected {ckpt_class_to_idx}, found {comp_c2i}."
            )

    # Cross-check external label_encoder.json to detect silent index drift
    le_path = label_encoder_path if label_encoder_path is not None else (config.MODELS_DIR / "label_encoder.json")
    if le_path.exists():
        with open(le_path, "r", encoding="utf-8") as f:
            le_data = json.load(f)
        le_c2i = le_data.get("class_to_idx")
        if le_c2i is not None and le_c2i != ckpt_class_to_idx:
            raise ValueError(
                f"Label encoder mismatch between checkpoint and {le_path}! "
                f"Checkpoint mapping={ckpt_class_to_idx}, label_encoder={le_c2i}."
            )

    return class_names, ckpt_class_to_idx


def load_vision_checkpoint(
    checkpoint_path: Path = config.MODELS_DIR / "best_crop_model.pt",
    device: Optional[torch.device] = None,
    label_encoder_path: Optional[Path] = None,
) -> Tuple[nn.Module, List[str], Dict[str, int], Dict[str, Any]]:
    """Load trained vision model along with validated class mapping and preprocessing metadata.

    Never modifies checkpoint weights on disk. Validates output head dimension,
    class_to_idx parity, and companion metadata hashes when available.
    """
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        companion_candidate = ckpt_path.with_name(f"{ckpt_path.stem}_metadata.json")
        if companion_candidate.exists() or ckpt_path.resolve() == (config.MODELS_DIR / "best_crop_model.pt").resolve():
            ensure_vision_checkpoint(ckpt_path, metadata_path=companion_candidate)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at: {ckpt_path}")

    dev = device or torch.device("cpu")
    checkpoint = torch.load(ckpt_path, map_location=dev, weights_only=False)

    companion_path = ckpt_path.with_name(f"{ckpt_path.stem}_metadata.json")
    class_names, class_to_idx = resolve_and_validate_class_mapping(
        checkpoint,
        label_encoder_path=label_encoder_path,
        companion_metadata_path=companion_path,
    )

    companion_meta: Optional[Dict[str, Any]] = None
    if companion_path.exists():
        with open(companion_path, "r", encoding="utf-8") as f:
            companion_meta = json.load(f)
        expected_hash = companion_meta.get("checkpoint_sha256")
        if expected_hash:
            actual_hash = _compute_sha256(ckpt_path)
            if actual_hash != expected_hash:
                raise ValueError(
                    f"Checkpoint SHA-256 mismatch for {ckpt_path}: expected {expected_hash}, got {actual_hash}."
                )

    backbone = checkpoint.get("backbone_name", config.DEFAULT_BACKBONE)
    num_classes = len(class_names)

    model = create_model(backbone_name=backbone, num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Verify classifier head output dimension matches validated class count
    last_linear = model.classifier[-1]
    if hasattr(last_linear, "out_features") and last_linear.out_features != num_classes:
        raise ValueError(
            f"Model classifier head out_features ({last_linear.out_features}) != num_classes ({num_classes})."
        )

    raw_pre = checkpoint.get("preprocessing") or (
        companion_meta.get("preprocessing") if companion_meta else None
    )
    if raw_pre:
        norm_resize, norm_crop = resolve_preprocessing_spec(raw_pre)
        merged_pre = get_preprocessing_metadata(
            resize_size=norm_resize,
            crop_size=norm_crop,
            aspect_preserving=bool(raw_pre.get("aspect_preserving", False)),
        )
        merged_pre.update(raw_pre)
        model.preprocessing_meta = merged_pre
    else:
        model.preprocessing_meta = get_preprocessing_metadata()

    model.class_to_idx = class_to_idx
    model.class_names = class_names
    model.to(dev)
    model.eval()

    logger.info(
        f"Loaded validated checkpoint '{ckpt_path.name}' ({backbone}, {num_classes} classes, "
        f"epoch {checkpoint.get('epoch')})."
    )
    return model, class_names, class_to_idx, checkpoint
