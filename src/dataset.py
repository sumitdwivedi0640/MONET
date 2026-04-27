"""Dataset pipeline for CycleGAN Monet style transfer."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import tensorflow as tf


AUTOTUNE = tf.data.AUTOTUNE


def _read_image(file_path: tf.Tensor, image_size: int, augment: bool) -> tf.Tensor:
    """Read image file, preprocess and optionally augment."""
    image = tf.io.read_file(file_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [image_size + 30, image_size + 30])

    if augment:
        image = tf.image.random_crop(image, size=[image_size, image_size, 3])
        image = tf.image.random_flip_left_right(image)
    else:
        image = tf.image.resize(image, [image_size, image_size])

    image = (image / 127.5) - 1.0
    return image


def _build_single_domain_ds(
    data_dir: str | Path,
    image_size: int,
    batch_size: int,
    augment: bool,
    shuffle: bool,
) -> tf.data.Dataset:
    """Build a tf.data dataset for one domain (A or B)."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    files = tf.data.Dataset.list_files(str(data_dir / "*"), shuffle=shuffle)
    ds = files.map(
        lambda p: _read_image(p, image_size=image_size, augment=augment),
        num_parallel_calls=AUTOTUNE,
    )
    if shuffle:
        ds = ds.shuffle(1024)
    ds = ds.batch(batch_size, drop_remainder=True).prefetch(AUTOTUNE)
    return ds


def build_cyclegan_datasets(
    train_a_dir: str | Path,
    train_b_dir: str | Path,
    image_size: int = 256,
    batch_size: int = 1,
    augment: bool = True,
) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    """Create datasets for photo domain (A) and Monet domain (B)."""
    ds_a = _build_single_domain_ds(
        data_dir=train_a_dir,
        image_size=image_size,
        batch_size=batch_size,
        augment=augment,
        shuffle=True,
    )
    ds_b = _build_single_domain_ds(
        data_dir=train_b_dir,
        image_size=image_size,
        batch_size=batch_size,
        augment=augment,
        shuffle=True,
    )
    return ds_a, ds_b
