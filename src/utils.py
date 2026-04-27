"""Utility helpers for CycleGAN training and inference."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import tensorflow as tf
from PIL import Image


AUTOTUNE = tf.data.AUTOTUNE


@dataclass
class PathsConfig:
    """Container for commonly used project paths."""

    project_root: Path
    data_dir: Path
    model_dir: Path
    output_dir: Path


def ensure_dir(path: os.PathLike | str) -> Path:
    """Create directory if it does not exist and return it."""
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def set_seed(seed: int = 42) -> None:
    """Set seeds for reproducible training behavior."""
    tf.random.set_seed(seed)
    np.random.seed(seed)


def denormalize(image: tf.Tensor) -> tf.Tensor:
    """Convert image range from [-1, 1] to [0, 1]."""
    return (image + 1.0) / 2.0


def save_tensor_image(image: tf.Tensor, output_path: os.PathLike | str) -> None:
    """Save tensor image in [-1,1] or [0,1] range to disk."""
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    image = tf.convert_to_tensor(image)

    if tf.reduce_min(image) < 0.0:
        image = denormalize(image)

    image = tf.clip_by_value(image, 0.0, 1.0)
    image = tf.cast(image * 255.0, tf.uint8).numpy()
    Image.fromarray(image).save(output_path)


def load_image_for_inference(
    image_path: os.PathLike | str, image_size: int = 256
) -> Tuple[tf.Tensor, Tuple[int, int]]:
    """Load and preprocess image for generator inference."""
    image_path = Path(image_path)
    pil = Image.open(image_path).convert("RGB")
    orig_size = pil.size
    pil = pil.resize((image_size, image_size), Image.Resampling.BICUBIC)
    arr = np.asarray(pil).astype(np.float32)
    arr = (arr / 127.5) - 1.0
    tensor = tf.convert_to_tensor(arr)
    return tensor, orig_size


def parse_gpu(prefer_gpu: bool = True) -> None:
    """Configure TensorFlow memory growth when GPU is available."""
    if not prefer_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        return

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            # Memory growth must be set before GPUs are initialized.
            pass
