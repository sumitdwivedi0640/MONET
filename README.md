# Monet Style Transfer using CycleGAN

End-to-end TensorFlow/Keras project for image-to-image translation from real photos to Monet-style paintings using CycleGAN.

## Project Structure

```text
monet-cyclegan/
│── data/
│   ├── trainA/           # real photos (domain A)
│   ├── trainB/           # Monet paintings (domain B)
│── models/               # checkpoints and exported models
│── outputs/              # generated samples and inference outputs
│── notebooks/            # optional experiments
│── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── inference.py
│   ├── utils.py
│── app/
│   ├── main.py           # FastAPI app
│   ├── streamlit_app.py  # optional UI
│   ├── frontend/         # interactive HTML/CSS/JS frontend
│── requirements.txt
│── README.md
```

## Architecture

CycleGAN contains:

- `G_AB`: Generator mapping Photo -> Monet
- `G_BA`: Generator mapping Monet -> Photo
- `D_A`: Discriminator for photo domain
- `D_B`: Discriminator for Monet domain

Implemented losses:

- Adversarial loss (LSGAN with MSE)
- Cycle consistency loss
- Identity loss (enabled by default)

## Dataset

Use Kaggle dataset: **"I'm Something of a Painter Myself"**

1. Download and extract dataset.
2. Copy real photos to `data/trainA/`.
3. Copy Monet images to `data/trainB/`.

The pipeline applies:

- Resize + random crop to `256x256`
- Random horizontal flip
- Normalization to `[-1, 1]`

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

## Training

Run from project root (`monet-cyclegan/`):

```bash
python src/train.py --train_a_dir data/trainA --train_b_dir data/trainB --epochs 100 --batch_size 1
```

Useful options:

- `--max_steps_per_epoch 100` for quick smoke test
- `--no_gpu` to force CPU mode
- `--lambda_cycle`, `--lambda_identity` to tune losses

Training outputs:

- Checkpoints: `models/checkpoints/`
- Exported models: `models/generator_ab.keras`, etc.
- Epoch samples: `outputs/samples/`
- Loss history: `outputs/training_history.json`

## Inference

Stylize one image:

```bash
python src/inference.py --input path/to/photo.jpg --generator_path models/generator_ab.keras --output_dir outputs
```

Generated image will be written to `outputs/monet_<input_name>.jpg`.

## FastAPI Service

Start API:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Endpoints:

- `GET /` -> interactive browser frontend
- `GET /health` -> service health
- `POST /generate` -> upload image and receive Monet-style output

Test `POST /generate` using curl:

```bash
curl -X POST "http://127.0.0.1:8000/generate" -F "file=@path/to/photo.jpg" --output monet_result.jpg
```

Open interactive frontend in browser:

```text
http://127.0.0.1:8000/
```

## Streamlit UI (Optional)

```bash
streamlit run app/streamlit_app.py
```

Upload an image and click **Generate Monet Style** for before/after preview.

## Pretrained Weights Option

You can skip training if you already have weights:

1. Place `generator_ab.keras` in `models/`.
2. Run inference/API/UI directly.

## Notes on Evaluation

- This repo is ready for adding FID evaluation in a notebook under `notebooks/`.
- For reproducibility, training script supports seed setting.

## Sample Commands

```bash
# Quick training smoke test
python src/train.py --train_a_dir data/trainA --train_b_dir data/trainB --epochs 2 --max_steps_per_epoch 50

# Full inference
python src/inference.py --input data/trainA/example.jpg

# Run API
uvicorn app.main:app --reload
```
