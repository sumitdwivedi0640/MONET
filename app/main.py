"""FastAPI service for Monet style transfer generation."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.model import ReflectionPadding2D
from src.utils import ensure_dir, load_image_for_inference, save_tensor_image


app = FastAPI(title="Monet CycleGAN API", version="1.0.0")
MODEL_PATH = Path("models/generator_ab.keras")
OUTPUT_DIR = ensure_dir("outputs/api")
FRONTEND_DIR = Path(__file__).parent / "frontend"
app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR), name="frontend")

_generator: tf.keras.Model | None = None


def get_generator() -> tf.keras.Model:
    """Lazy-load generator model used by API requests."""
    global _generator
    if _generator is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Generator model not found at {MODEL_PATH}")
        _generator = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False,
            custom_objects={"ReflectionPadding2D": ReflectionPadding2D},
        )
    return _generator


@app.get("/health")
async def health() -> dict[str, str]:
    """Health endpoint for service checks."""
    return {"status": "ok"}


@app.get("/")
async def index() -> FileResponse:
    """Serve interactive frontend."""
    return FileResponse(FRONTEND_DIR / "index.html")


@app.post("/generate")
async def generate(file: UploadFile = File(...)) -> FileResponse:
    """Generate Monet-style image from uploaded file."""
    suffix = Path(file.filename or "input.jpg").suffix or ".jpg"
    try:
        with NamedTemporaryFile(delete=False, suffix=suffix) as temp:
            content = await file.read()
            temp.write(content)
            temp_path = Path(temp.name)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read uploaded file: {exc}") from exc

    try:
        image, _ = load_image_for_inference(temp_path, image_size=256)
        generator = get_generator()
        output_tensor = generator(tf.expand_dims(image, axis=0), training=False)[0]
        output_path = OUTPUT_DIR / f"monet_{temp_path.stem}.jpg"
        save_tensor_image(output_tensor, output_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    finally:
        temp_path.unlink(missing_ok=True)

    return FileResponse(path=output_path, media_type="image/jpeg", filename=output_path.name)
