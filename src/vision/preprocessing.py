"""Shared, parity-verified image preprocessing utilities for vision training and inference.

Ensures training/validation/test DataLoaders and live Streamlit/Grad-CAM inference
execute identical RGB coercion, EXIF orientation normalization, resizing,
cropping, and ImageNet tensor normalization.
"""

from pathlib import Path
from typing import Dict, Any, Tuple, Union
import numpy as np
from PIL import Image, ImageOps
import torch
import torchvision.transforms as transforms

from src import config

PREPROCESS_RESIZE_SIZE: Tuple[int, int] = (256, 256)
PREPROCESS_CROP_SIZE: Tuple[int, int] = config.DEFAULT_IMAGE_SIZE  # (224, 224)


def get_preprocessing_metadata(
    resize_size: Tuple[int, int] = PREPROCESS_RESIZE_SIZE,
    crop_size: Tuple[int, int] = PREPROCESS_CROP_SIZE,
) -> Dict[str, Any]:
    """Return canonical preprocessing configuration for checkpoint metadata parity."""
    return {
        "resize_size": list(resize_size),
        "crop_size": list(crop_size),
        "exif_transpose": True,
        "color_mode": "RGB",
        "interpolation": "bilinear",
        "imagenet_mean": list(config.IMAGENET_MEAN),
        "imagenet_std": list(config.IMAGENET_STD),
    }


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
    resize_size: Tuple[int, int] = PREPROCESS_RESIZE_SIZE,
) -> transforms.Compose:
    """Return deterministic evaluation & inference torchvision transforms."""
    return transforms.Compose([
        transforms.Resize(resize_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config.IMAGENET_MEAN,
            std=config.IMAGENET_STD,
        ),
    ])


def crop_and_resize_pil(
    image: Union[Image.Image, np.ndarray, Path, str],
    crop_size: Tuple[int, int] = PREPROCESS_CROP_SIZE,
    resize_size: Tuple[int, int] = PREPROCESS_RESIZE_SIZE,
) -> Image.Image:
    """Apply the geometric portion (EXIF transpose, RGB, Resize 256, CenterCrop 224)."""
    pil_rgb = coerce_rgb_pil(image)
    geom_transform = transforms.Compose([
        transforms.Resize(resize_size),
        transforms.CenterCrop(crop_size),
    ])
    return geom_transform(pil_rgb)


def preprocess_leaf_image(
    image: Union[Image.Image, np.ndarray, Path, str],
    target_size: Tuple[int, int] = PREPROCESS_CROP_SIZE,
    resize_size: Tuple[int, int] = PREPROCESS_RESIZE_SIZE,
) -> Tuple[torch.Tensor, Image.Image]:
    """Unified inference preprocessor matching get_eval_transforms pixel-for-pixel.

    Returns:
        Tuple of (normalized 4D tensor shape (1, 3, H, W), cropped RGB PIL Image (H, W)).
    """
    pil_cropped = crop_and_resize_pil(
        image,
        crop_size=target_size,
        resize_size=resize_size,
    )
    tensor_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
    ])
    tensor = tensor_transform(pil_cropped).unsqueeze(0)
    return tensor, pil_cropped
