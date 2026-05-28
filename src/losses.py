"""
Funciones de pérdida para Pix2Pix.

Generador:    L_G = BCE_adv(D(G(x)), 1) + λ · L1(G(x), y)
Discriminador: L_D = BCE(D(x, y), 1) + BCE(D(x, G(x)), 0)

donde λ = 100 (LAMBDA_L1) según el paper original (Isola et al., 2017).
"""
from __future__ import annotations

import tensorflow as tf

from .config import LAMBDA_L1


loss_bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)


def generator_loss(disc_generated_output: tf.Tensor,
                   gen_output: tf.Tensor,
                   target: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """Pérdida del generador: adversarial + λ·L1.

    Devuelve (total_loss, gan_loss, l1_loss) para poder loguear cada
    componente por separado.
    """
    gan_loss = loss_bce(tf.ones_like(disc_generated_output), disc_generated_output)
    l1_loss = tf.reduce_mean(tf.abs(target - gen_output))
    total = gan_loss + LAMBDA_L1 * l1_loss
    return total, gan_loss, l1_loss


def discriminator_loss(disc_real_output: tf.Tensor,
                       disc_generated_output: tf.Tensor) -> tf.Tensor:
    """Pérdida del discriminador: BCE para reales y BCE para falsos."""
    real_loss = loss_bce(tf.ones_like(disc_real_output), disc_real_output)
    fake_loss = loss_bce(tf.zeros_like(disc_generated_output), disc_generated_output)
    return real_loss + fake_loss
