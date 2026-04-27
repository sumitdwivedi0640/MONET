"""Training script for Monet CycleGAN."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tensorflow as tf
from tqdm import tqdm

from dataset import build_cyclegan_datasets
from model import CycleGan, CycleGanConfig, build_discriminator, build_generator
from utils import ensure_dir, parse_gpu, save_tensor_image, set_seed


def parse_args() -> argparse.Namespace:
    """Parse CLI args for training."""
    parser = argparse.ArgumentParser(description="Train CycleGAN for Monet transfer")
    parser.add_argument("--train_a_dir", type=str, default="data/trainA", help="Photo images path")
    parser.add_argument("--train_b_dir", type=str, default="data/trainB", help="Monet images path")
    parser.add_argument("--model_dir", type=str, default="models", help="Where checkpoints are stored")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Where sample outputs are stored")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size (CycleGAN often uses 1)")
    parser.add_argument("--image_size", type=int, default=256, help="Image side length")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--beta_1", type=float, default=0.5, help="Adam beta_1")
    parser.add_argument("--lambda_cycle", type=float, default=10.0, help="Cycle loss weight")
    parser.add_argument("--lambda_identity", type=float, default=0.5, help="Identity loss weight")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no_gpu", action="store_true", help="Force CPU training")
    parser.add_argument("--max_steps_per_epoch", type=int, default=0, help="Cap steps per epoch for quick runs")
    return parser.parse_args()


def build_model(args: argparse.Namespace) -> CycleGan:
    """Create CycleGAN model and compile optimizers."""
    gen_ab = build_generator(image_size=args.image_size)
    gen_ba = build_generator(image_size=args.image_size)
    disc_a = build_discriminator(image_size=args.image_size)
    disc_b = build_discriminator(image_size=args.image_size)

    cyclegan = CycleGan(
        generator_ab=gen_ab,
        generator_ba=gen_ba,
        discriminator_a=disc_a,
        discriminator_b=disc_b,
        config=CycleGanConfig(
            lambda_cycle=args.lambda_cycle,
            lambda_identity=args.lambda_identity,
        ),
    )

    gen_opt = tf.keras.optimizers.Adam(args.lr, beta_1=args.beta_1)
    disc_opt = tf.keras.optimizers.Adam(args.lr, beta_1=args.beta_1)
    cyclegan.compile(
        gen_ab_optimizer=gen_opt,
        gen_ba_optimizer=tf.keras.optimizers.Adam(args.lr, beta_1=args.beta_1),
        disc_a_optimizer=disc_opt,
        disc_b_optimizer=tf.keras.optimizers.Adam(args.lr, beta_1=args.beta_1),
    )
    return cyclegan


def sample_translation(
    cyclegan: CycleGan, sample_a: tf.Tensor, epoch: int, output_dir: Path
) -> None:
    """Save a generated Monet-style sample for each epoch."""
    fake_b = cyclegan.gen_ab(sample_a, training=False)[0]
    save_tensor_image(fake_b, output_dir / f"epoch_{epoch:03d}_sample_monet.jpg")


def train(args: argparse.Namespace) -> None:
    """Run custom training loop and save checkpoints/metrics."""
    parse_gpu(prefer_gpu=not args.no_gpu)
    set_seed(args.seed)

    model_dir = ensure_dir(args.model_dir)
    output_dir = ensure_dir(args.output_dir)
    sample_dir = ensure_dir(output_dir / "samples")

    ds_a, ds_b = build_cyclegan_datasets(
        train_a_dir=args.train_a_dir,
        train_b_dir=args.train_b_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        augment=True,
    )

    cyclegan = build_model(args)
    ckpt = tf.train.Checkpoint(
        gen_ab=cyclegan.gen_ab,
        gen_ba=cyclegan.gen_ba,
        disc_a=cyclegan.disc_a,
        disc_b=cyclegan.disc_b,
        gen_ab_optimizer=cyclegan.gen_ab_optimizer,
        gen_ba_optimizer=cyclegan.gen_ba_optimizer,
        disc_a_optimizer=cyclegan.disc_a_optimizer,
        disc_b_optimizer=cyclegan.disc_b_optimizer,
    )
    manager = tf.train.CheckpointManager(
        ckpt, directory=str(model_dir / "checkpoints"), max_to_keep=5
    )

    if manager.latest_checkpoint:
        ckpt.restore(manager.latest_checkpoint)
        print(f"Restored checkpoint: {manager.latest_checkpoint}")

    sample_a = next(iter(ds_a))
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        step_losses = []
        zipped_ds = tf.data.Dataset.zip((ds_a, ds_b))
        if args.max_steps_per_epoch > 0:
            zipped_ds = zipped_ds.take(args.max_steps_per_epoch)

        for real_a, real_b in tqdm(zipped_ds, desc=f"Epoch {epoch}/{args.epochs}"):
            losses = cyclegan.train_step((real_a, real_b))
            step_losses.append({k: float(v.numpy()) for k, v in losses.items()})

        if not step_losses:
            raise ValueError(
                "No training steps were run. Check dataset paths and ensure images exist."
            )

        epoch_metrics = {
            k: float(sum(step[k] for step in step_losses) / max(len(step_losses), 1))
            for k in step_losses[0].keys()
        }
        epoch_metrics["epoch"] = epoch
        history.append(epoch_metrics)
        print(f"Epoch {epoch} metrics: {epoch_metrics}")

        sample_translation(cyclegan, sample_a, epoch, sample_dir)

        ckpt_path = manager.save(checkpoint_number=epoch)
        print(f"Checkpoint saved: {ckpt_path}")

    cyclegan.gen_ab.save(model_dir / "generator_ab.keras")
    cyclegan.gen_ba.save(model_dir / "generator_ba.keras")
    cyclegan.disc_a.save(model_dir / "discriminator_a.keras")
    cyclegan.disc_b.save(model_dir / "discriminator_b.keras")

    with open(output_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print("Training complete.")


if __name__ == "__main__":
    train(parse_args())
