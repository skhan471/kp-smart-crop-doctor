"""Shared, parity-verified image preprocessing utilities for vision training and inference.

Ensures training/validation/test DataLoaders and live Streamlit/Grad-CAM inference
execute identical RGB coercion, EXIF orientation normalization, resizing,
cropping, and ImageNet tensor normalization.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
from PIL import Image, ImageOps
import torch
import torchvision.transforms as transforms

from src import config

PREPROCESS_RESIZE_SIZE: Tuple[int, int] = (256, 256)
PREPROCESS_CROP_SIZE: Tuple[int, int] = config.DEFAULT_IMAGE_SIZE  # (224, 224)


def get_preprocessing_metadata(
    resize_size: Union[int, Tuple[int, int]] = PREPROCESS_RESIZE_SIZE,
    crop_size: Tuple[int, int] = PREPROCESS_CROP_SIZE,
    aspect_preserving: bool = False,
) -> Dict[str, Any]:
    """Return canonical preprocessing configuration for checkpoint metadata parity."""
    base: Dict[str, Any] = {
        "crop_size": list(crop_size),
        "aspect_preserving": bool(aspect_preserving),
        "exif_transpose": True,
        "color_mode": "RGB",
        "interpolation": "bilinear",
        "imagenet_mean": list(config.IMAGENET_MEAN),
        "imagenet_std": list(config.IMAGENET_STD),
    }
    if aspect_preserving or isinstance(resize_size, int):
        shortest = int(resize_size) if isinstance(resize_size, int) else int(resize_size[0])
        base["resize_shortest_side"] = shortest
    else:
        base["resize_size"] = list(resize_size)
    return base


def get_v2_preprocessing_metadata(
    shortest_side: int = config.DEFAULT_V2_SHORTEST_SIDE,
    crop_size: Tuple[int, int] = config.DEFAULT_V2_IMAGE_SIZE,
) -> Dict[str, Any]:
    """Return canonical aspect-preserving v2 preprocessing metadata (320 -> 320x320)."""
    return get_preprocessing_metadata(
        resize_size=int(shortest_side),
        crop_size=crop_size,
        aspect_preserving=True,
    )


def resolve_preprocessing_spec(
    model_or_meta: Optional[Any] = None,
) -> Tuple[Union[int, Tuple[int, int]], Tuple[int, int]]:
    """Resolve (resize_size, crop_size) from a loaded model, metadata dict, or legacy defaults.

    Returns an integer shortest-side size when `aspect_preserving` / `resize_shortest_side`
    is configured (field v2: `320 -> (320, 320)`), or `(H, W)` tuple for legacy `v1` checkpoints
    (`(256, 256) -> (224, 224)`) and undecorated dummy models.
    """
    if model_or_meta is None:
        return PREPROCESS_RESIZE_SIZE, PREPROCESS_CROP_SIZE

    if isinstance(model_or_meta, dict):
        meta: Optional[Dict[str, Any]] = model_or_meta
    else:
        meta = getattr(model_or_meta, "preprocessing_meta", None)

    if not meta:
        return PREPROCESS_RESIZE_SIZE, PREPROCESS_CROP_SIZE

    crop_raw = meta.get("crop_size")
    if isinstance(crop_raw, int):
        crop_size: Tuple[int, int] = (int(crop_raw), int(crop_raw))
    elif isinstance(crop_raw, (list, tuple)) and len(crop_raw) == 2:
        crop_size = (int(crop_raw[0]), int(crop_raw[1]))
    elif meta.get("input_size") is not None:
        s = int(meta["input_size"])
        crop_size = (s, s)
    else:
        crop_size = PREPROCESS_CROP_SIZE

    aspect_preserving = bool(meta.get("aspect_preserving", False))
    if meta.get("resize_shortest_side") is not None:
        resize_arg: Union[int, Tuple[int, int]] = int(meta["resize_shortest_side"])
    elif meta.get("resize_size") is not None:
        rs = meta["resize_size"]
        if isinstance(rs, int):
            resize_arg = int(rs)
        elif isinstance(rs, (list, tuple)) and len(rs) == 1:
            resize_arg = int(rs[0])
        elif isinstance(rs, (list, tuple)) and len(rs) == 2:
            if aspect_preserving and int(rs[0]) == int(rs[1]):
                resize_arg = int(rs[0])
            else:
                resize_arg = (int(rs[0]), int(rs[1]))
        else:
            resize_arg = PREPROCESS_RESIZE_SIZE
    elif aspect_preserving:
        resize_arg = int(crop_size[0])
    else:
        resize_arg = PREPROCESS_RESIZE_SIZE

    return resize_arg, crop_size


def coerce_rgb_pil(image: Union[Image.Image, np.ndarray, Path, str]) -> Image.Image:
    """Load and normalize an image input into an upright RGB PIL.Image.

    Applies EXIF orientation transposition so mobile portrait/rotated photos align
    identically to canonical imagery, without mutating caller objects.
    """
    if isinstance(image, (str, Path)):
        with Image.open(image) as img:
            transposed = ImageOps.exif_transpose(img)
            return transposed.convert("RGB")
    elif isinstance(image, np.ndarray):
        return Image.fromarray(image).convert("RGB")
    elif isinstance(image, Image.Image):
        transposed = ImageOps.exif_transpose(image)
        return transposed.convert("RGB")
    else:
        raise TypeError(f"Unsupported image type: {type(image)}")


def get_eval_transforms(
    img_size: Tuple[int, int] = PREPROCESS_CROP_SIZE,
    resize_size: Union[int, Tuple[int, int]] = PREPROCESS_RESIZE_SIZE,
    preprocessing_meta: Optional[Dict[str, Any]] = None,
) -> transforms.Compose:
    """Return deterministic evaluation & inference torchvision transforms."""
    if preprocessing_meta is not None:
        resize_size, img_size = resolve_preprocessing_spec(preprocessing_meta)
    return transforms.Compose([
        transforms.Resize(resize_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config.IMAGENET_MEAN,
            std=config.IMAGENET_STD,
        ),
    ])


def get_transforms_for_model(model_or_meta: Optional[Any] = None) -> transforms.Compose:
    """Return exact evaluation/inference transforms matching `model_or_meta` preprocessing."""
    resize_size, crop_size = resolve_preprocessing_spec(model_or_meta)
    return get_eval_transforms(img_size=crop_size, resize_size=resize_size)


def crop_and_resize_pil(
    image: Union[Image.Image, np.ndarray, Path, str],
    crop_size: Tuple[int, int] = PREPROCESS_CROP_SIZE,
    resize_size: Union[int, Tuple[int, int]] = PREPROCESS_RESIZE_SIZE,
    preprocessing_meta: Optional[Dict[str, Any]] = None,
) -> Image.Image:
    """Apply the geometric portion (EXIF transpose, RGB, Resize, CenterCrop)."""
    if preprocessing_meta is not None:
        resize_size, crop_size = resolve_preprocessing_spec(preprocessing_meta)
    pil_rgb = coerce_rgb_pil(image)
    geom_transform = transforms.Compose([
        transforms.Resize(resize_size),
        transforms.CenterCrop(crop_size),
    ])
    return geom_transform(pil_rgb)


def preprocess_leaf_image(
    image: Union[Image.Image, np.ndarray, Path, str],
    target_size: Optional[Tuple[int, int]] = None,
    resize_size: Optional[Union[int, Tuple[int, int]]] = None,
    model: Optional[Any] = None,
    preprocessing_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[torch.Tensor, Image.Image]:
    """Unified inference preprocessor matching get_eval_transforms pixel-for-pixel.

    Returns:
        Tuple of (normalized 4D tensor shape (1, 3, H, W), cropped RGB PIL Image (H, W)).
    """
    spec_source = preprocessing_meta if preprocessing_meta is not None else model
    spec_resize, spec_crop = resolve_preprocessing_spec(spec_source)
    eff_crop = target_size if target_size is not None else spec_crop
    eff_resize = resize_size if resize_size is not None else spec_resize

    pil_cropped = crop_and_resize_pil(
        image,
        crop_size=eff_crop,
        resize_size=eff_resize,
    )
    tensor_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])
    tensor = tensor_transform(pil_cropped).unsqueeze(0)
    return tensor, pil_cropped
