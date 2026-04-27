"""CycleGAN model definitions and losses."""

from __future__ import annotations

from dataclasses import dataclass

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def reflection_pad_2d(x: tf.Tensor, padding: int = 1) -> tf.Tensor:
    """Apply 2D reflection padding."""
    return tf.pad(
        x,
        [[0, 0], [padding, padding], [padding, padding], [0, 0]],
        mode="REFLECT",
    )


class ReflectionPadding2D(layers.Layer):
    """Keras layer for reflection padding."""

    def __init__(self, padding: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.padding = padding

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        return reflection_pad_2d(inputs, self.padding)


def residual_block(x: tf.Tensor, filters: int, name: str) -> tf.Tensor:
    """Residual block used in ResNet generator."""
    input_tensor = x
    x = ReflectionPadding2D(1, name=f"{name}_pad1")(x)
    x = layers.Conv2D(filters, kernel_size=3, strides=1, padding="valid", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = ReflectionPadding2D(1, name=f"{name}_pad2")(x)
    x = layers.Conv2D(filters, kernel_size=3, strides=1, padding="valid", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Add()([input_tensor, x])
    return x


def build_generator(image_size: int = 256, channels: int = 3, residual_blocks: int = 9) -> keras.Model:
    """Build ResNet-based generator."""
    inputs = layers.Input(shape=(image_size, image_size, channels))

    x = ReflectionPadding2D(3)(inputs)
    x = layers.Conv2D(64, kernel_size=7, strides=1, padding="valid", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    filters = 64
    for _ in range(2):
        filters *= 2
        x = layers.Conv2D(filters, kernel_size=3, strides=2, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)

    for i in range(residual_blocks):
        x = residual_block(x, filters=filters, name=f"residual_{i}")

    for _ in range(2):
        filters //= 2
        x = layers.Conv2DTranspose(filters, kernel_size=3, strides=2, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)

    x = ReflectionPadding2D(3)(x)
    x = layers.Conv2D(channels, kernel_size=7, strides=1, padding="valid")(x)
    outputs = layers.Activation("tanh")(x)

    return keras.Model(inputs, outputs, name="generator")


def discriminator_block(
    x: tf.Tensor, filters: int, strides: int = 2, use_bn: bool = True
) -> tf.Tensor:
    """PatchGAN discriminator block."""
    x = layers.Conv2D(filters, kernel_size=4, strides=strides, padding="same")(x)
    if use_bn:
        x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.2)(x)
    return x


def build_discriminator(image_size: int = 256, channels: int = 3) -> keras.Model:
    """Build PatchGAN discriminator."""
    inputs = layers.Input(shape=(image_size, image_size, channels))
    x = discriminator_block(inputs, 64, use_bn=False)
    x = discriminator_block(x, 128)
    x = discriminator_block(x, 256)
    x = discriminator_block(x, 512, strides=1)
    outputs = layers.Conv2D(1, kernel_size=4, strides=1, padding="same")(x)
    return keras.Model(inputs, outputs, name="discriminator")


@dataclass
class CycleGanConfig:
    """Hyperparameters for CycleGAN losses."""

    lambda_cycle: float = 10.0
    lambda_identity: float = 5.0


class CycleGan(keras.Model):
    """Custom training model wrapping two generators and two discriminators."""

    def __init__(
        self,
        generator_ab: keras.Model,
        generator_ba: keras.Model,
        discriminator_a: keras.Model,
        discriminator_b: keras.Model,
        config: CycleGanConfig,
    ):
        super().__init__()
        self.gen_ab = generator_ab
        self.gen_ba = generator_ba
        self.disc_a = discriminator_a
        self.disc_b = discriminator_b
        self.config = config
        self.loss_obj = keras.losses.MeanSquaredError()
        self.cycle_loss_obj = keras.losses.MeanAbsoluteError()

    def compile(
        self,
        gen_ab_optimizer: keras.optimizers.Optimizer,
        gen_ba_optimizer: keras.optimizers.Optimizer,
        disc_a_optimizer: keras.optimizers.Optimizer,
        disc_b_optimizer: keras.optimizers.Optimizer,
    ) -> None:
        """Compile with optimizers for all four networks."""
        super().compile()
        self.gen_ab_optimizer = gen_ab_optimizer
        self.gen_ba_optimizer = gen_ba_optimizer
        self.disc_a_optimizer = disc_a_optimizer
        self.disc_b_optimizer = disc_b_optimizer

    def generator_loss(self, disc_generated_output: tf.Tensor) -> tf.Tensor:
        """Adversarial generator loss."""
        return self.loss_obj(tf.ones_like(disc_generated_output), disc_generated_output)

    def discriminator_loss(
        self, disc_real_output: tf.Tensor, disc_generated_output: tf.Tensor
    ) -> tf.Tensor:
        """Adversarial discriminator loss."""
        real_loss = self.loss_obj(tf.ones_like(disc_real_output), disc_real_output)
        generated_loss = self.loss_obj(tf.zeros_like(disc_generated_output), disc_generated_output)
        return (real_loss + generated_loss) * 0.5

    def cycle_loss(self, real_image: tf.Tensor, cycled_image: tf.Tensor) -> tf.Tensor:
        """Cycle consistency loss."""
        return self.cycle_loss_obj(real_image, cycled_image) * self.config.lambda_cycle

    def identity_loss(self, real_image: tf.Tensor, same_image: tf.Tensor) -> tf.Tensor:
        """Identity loss keeps content/color closer for mapped domain."""
        return (
            self.cycle_loss_obj(real_image, same_image)
            * self.config.lambda_identity
            * self.config.lambda_cycle
        )

    @tf.function
    def train_step(self, batch_data: tuple[tf.Tensor, tf.Tensor]) -> dict[str, tf.Tensor]:
        """One CycleGAN train step for both generators and discriminators."""
        real_a, real_b = batch_data

        with tf.GradientTape(persistent=True) as tape:
            fake_b = self.gen_ab(real_a, training=True)
            cycled_a = self.gen_ba(fake_b, training=True)

            fake_a = self.gen_ba(real_b, training=True)
            cycled_b = self.gen_ab(fake_a, training=True)

            same_a = self.gen_ba(real_a, training=True)
            same_b = self.gen_ab(real_b, training=True)

            disc_real_a = self.disc_a(real_a, training=True)
            disc_fake_a = self.disc_a(fake_a, training=True)
            disc_real_b = self.disc_b(real_b, training=True)
            disc_fake_b = self.disc_b(fake_b, training=True)

            gen_ab_adv_loss = self.generator_loss(disc_fake_b)
            gen_ba_adv_loss = self.generator_loss(disc_fake_a)

            cycle_a_loss = self.cycle_loss(real_a, cycled_a)
            cycle_b_loss = self.cycle_loss(real_b, cycled_b)
            total_cycle_loss = cycle_a_loss + cycle_b_loss

            id_a_loss = self.identity_loss(real_a, same_a)
            id_b_loss = self.identity_loss(real_b, same_b)

            total_gen_ab_loss = gen_ab_adv_loss + total_cycle_loss + id_b_loss
            total_gen_ba_loss = gen_ba_adv_loss + total_cycle_loss + id_a_loss

            disc_a_loss = self.discriminator_loss(disc_real_a, disc_fake_a)
            disc_b_loss = self.discriminator_loss(disc_real_b, disc_fake_b)

        grads_gen_ab = tape.gradient(total_gen_ab_loss, self.gen_ab.trainable_variables)
        grads_gen_ba = tape.gradient(total_gen_ba_loss, self.gen_ba.trainable_variables)
        grads_disc_a = tape.gradient(disc_a_loss, self.disc_a.trainable_variables)
        grads_disc_b = tape.gradient(disc_b_loss, self.disc_b.trainable_variables)

        self.gen_ab_optimizer.apply_gradients(zip(grads_gen_ab, self.gen_ab.trainable_variables))
        self.gen_ba_optimizer.apply_gradients(zip(grads_gen_ba, self.gen_ba.trainable_variables))
        self.disc_a_optimizer.apply_gradients(zip(grads_disc_a, self.disc_a.trainable_variables))
        self.disc_b_optimizer.apply_gradients(zip(grads_disc_b, self.disc_b.trainable_variables))

        return {
            "gen_ab_loss": total_gen_ab_loss,
            "gen_ba_loss": total_gen_ba_loss,
            "disc_a_loss": disc_a_loss,
            "disc_b_loss": disc_b_loss,
            "cycle_loss": total_cycle_loss,
        }
