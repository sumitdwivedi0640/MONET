"""Inference script for Monet style transfer."""

from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

from model import ReflectionPadding2D
from utils import ensure_dir, load_image_for_inference, parse_gpu, save_tensor_image


def parse_args() -> argparse.Namespace:
    """Parse CLI args for inference."""
    parser = argparse.ArgumentParser(description="Monet style transfer inference")
    parser.add_argument("--input", type=str, required=True, help="Input image path")
    parser.add_argument(
        "--generator_path",
        type=str,
        default="models/generator_ab.keras",
        help="Path to trained generator model",
    )
    parser.add_argument("--output_dir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--image_size", type=int, default=256, help="Input size expected by model")
    parser.add_argument("--no_gpu", action="store_true", help="Force CPU inference")
    return parser.parse_args()


def run_inference(args: argparse.Namespace) -> Path:
    """Load model, stylize one image, and return output path."""
    parse_gpu(prefer_gpu=not args.no_gpu)

    generator = tf.keras.models.load_model(
        args.generator_path,
        compile=False,
        custom_objects={"ReflectionPadding2D": ReflectionPadding2D},
    )
    image, _ = load_image_for_inference(args.input, image_size=args.image_size)

    pred = generator(tf.expand_dims(image, axis=0), training=False)[0]
    output_dir = ensure_dir(args.output_dir)
    output_path = output_dir / f"monet_{Path(args.input).stem}.jpg"
    save_tensor_image(pred, output_path)

    print(f"Saved stylized image to: {output_path}")
    return output_path


if __name__ == "__main__":
    run_inference(parse_args())
