"""Computer Vision modules for leaf disease classification with transfer learning."""

from src.vision.model import (
    create_model,
    count_parameters,
    get_model_size_mb,
    ensure_vision_checkpoint,
    load_vision_checkpoint,
    resolve_and_validate_class_mapping,
)
from src.vision.dataset import CropDataset, get_transforms, compute_class_weights
from src.vision.preprocessing import (
    PREPROCESS_RESIZE_SIZE,
    PREPROCESS_CROP_SIZE,
    coerce_rgb_pil,
    crop_and_resize_pil,
    get_eval_transforms,
    get_transforms_for_model,
    preprocess_leaf_image,
    get_preprocessing_metadata,
    get_v2_preprocessing_metadata,
    resolve_preprocessing_spec,
)

_LAZY_TRAINING_EXPORTS = {"run_training_experiment", "evaluate_model"}


def __getattr__(name: str):
    """Lazily expose training/eval helpers so inference/RAG containers do not require `evaluation/`."""
    if name in _LAZY_TRAINING_EXPORTS:
        from src.vision import train as _train_mod

        value = getattr(_train_mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "create_model",
    "count_parameters",
    "get_model_size_mb",
    "ensure_vision_checkpoint",
    "load_vision_checkpoint",
    "resolve_and_validate_class_mapping",
    "CropDataset",
    "get_transforms",
    "compute_class_weights",
    "PREPROCESS_RESIZE_SIZE",
    "PREPROCESS_CROP_SIZE",
    "coerce_rgb_pil",
    "crop_and_resize_pil",
    "get_eval_transforms",
    "get_transforms_for_model",
    "preprocess_leaf_image",
    "get_preprocessing_metadata",
    "get_v2_preprocessing_metadata",
    "resolve_preprocessing_spec",
    "run_training_experiment",
    "evaluate_model",
]
