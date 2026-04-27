"""Streamlit demo app for Monet style transfer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from src.model import ReflectionPadding2D


MODEL_PATH = Path("models/generator_ab.keras")


@st.cache_resource
def load_generator() -> tf.keras.Model:
    """Load and cache the trained generator."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
        custom_objects={"ReflectionPadding2D": ReflectionPadding2D},
    )


def preprocess(pil_image: Image.Image, size: int = 256) -> tf.Tensor:
    """Resize and normalize image to [-1, 1]."""
    pil_image = pil_image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
    arr = np.array(pil_image).astype(np.float32)
    arr = (arr / 127.5) - 1.0
    return tf.convert_to_tensor(arr)


def postprocess(tensor: tf.Tensor) -> Image.Image:
    """Convert generated tensor to displayable PIL image."""
    tensor = (tensor + 1.0) / 2.0
    tensor = tf.clip_by_value(tensor, 0.0, 1.0)
    arr = (tensor.numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr)


def main() -> None:
    """Render Streamlit UI."""
    st.title("Monet Style Transfer (CycleGAN)")
    st.write("Upload a real-world image to generate Monet-style artwork.")

    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
    if not uploaded:
        return

    image = Image.open(uploaded).convert("RGB")
    st.subheader("Original")
    st.image(image, use_container_width=True)

    if st.button("Generate Monet Style"):
        generator = load_generator()
        input_tensor = preprocess(image)
        output_tensor = generator(tf.expand_dims(input_tensor, axis=0), training=False)[0]
        output_image = postprocess(output_tensor)

        st.subheader("Monet Style Output")
        st.image(output_image, use_container_width=True)


if __name__ == "__main__":
    main()
