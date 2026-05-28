"""
Arquitecturas del Generador (U-Net) y del Discriminador (PatchGAN).

Sigue la formulación original de Pix2Pix (Isola et al., 2017) extendida con
condicionamiento por canales one-hot para soportar tres tareas en un solo
modelo.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import Model, layers

from .config import IMG_HEIGHT, IMG_WIDTH, TOTAL_INPUT_CHANNELS


# =============================================================================
# BLOQUES BÁSICOS
# =============================================================================
def downsample_block(filters: int, size: int, apply_batchnorm: bool = True) -> tf.keras.Sequential:
    """Bloque del encoder: Conv2D stride 2 + (BN) + LeakyReLU."""
    initializer = tf.random_normal_initializer(0.0, 0.02)
    block = tf.keras.Sequential()
    block.add(layers.Conv2D(
        filters, size, strides=2, padding="same",
        kernel_initializer=initializer, use_bias=False,
    ))
    if apply_batchnorm:
        block.add(layers.BatchNormalization())
    block.add(layers.LeakyReLU(0.2))
    return block


def upsample_block(filters: int, size: int, apply_dropout: bool = False) -> tf.keras.Sequential:
    """Bloque del decoder: Conv2DTranspose stride 2 + BN + (Dropout) + ReLU."""
    initializer = tf.random_normal_initializer(0.0, 0.02)
    block = tf.keras.Sequential()
    block.add(layers.Conv2DTranspose(
        filters, size, strides=2, padding="same",
        kernel_initializer=initializer, use_bias=False,
    ))
    block.add(layers.BatchNormalization())
    if apply_dropout:
        block.add(layers.Dropout(0.5))
    block.add(layers.ReLU())
    return block


# =============================================================================
# GENERADOR — U-Net
# -----------------------------------------------------------------------------
# 8 bloques de downsampling -> bottleneck (1,1,512) -> 7 bloques de upsampling
# con skip connections que preservan información espacial fina entre encoder
# y decoder. Activación final tanh para producir imágenes en [-1, 1].
# =============================================================================
def build_generator() -> Model:
    """Construye y devuelve el Generador U-Net condicional."""
    inputs = layers.Input(shape=[IMG_HEIGHT, IMG_WIDTH, TOTAL_INPUT_CHANNELS])

    down_stack = [
        downsample_block(64, 4, apply_batchnorm=False),    # (128,128, 64)
        downsample_block(128, 4),                          # ( 64, 64,128)
        downsample_block(256, 4),                          # ( 32, 32,256)
        downsample_block(512, 4),                          # ( 16, 16,512)
        downsample_block(512, 4),                          # (  8,  8,512)
        downsample_block(512, 4),                          # (  4,  4,512)
        downsample_block(512, 4),                          # (  2,  2,512)
        downsample_block(512, 4),                          # (  1,  1,512) bottleneck
    ]

    up_stack = [
        upsample_block(512, 4, apply_dropout=True),        # (  2,  2,1024)
        upsample_block(512, 4, apply_dropout=True),        # (  4,  4,1024)
        upsample_block(512, 4, apply_dropout=True),        # (  8,  8,1024)
        upsample_block(512, 4),                            # ( 16, 16,1024)
        upsample_block(256, 4),                            # ( 32, 32, 512)
        upsample_block(128, 4),                            # ( 64, 64, 256)
        upsample_block(64, 4),                             # (128,128, 128)
    ]

    initializer = tf.random_normal_initializer(0.0, 0.02)
    # dtype="float32" en la última capa es requisito de mixed precision
    # para producir la salida final en precisión completa.
    last = layers.Conv2DTranspose(
        3, 4, strides=2, padding="same",
        kernel_initializer=initializer,
        activation="tanh", dtype="float32",
    )

    x = inputs
    skips = []
    for down in down_stack:
        x = down(x)
        skips.append(x)
    skips = list(reversed(skips[:-1]))   # excluimos el bottleneck

    for up, skip in zip(up_stack, skips):
        x = up(x)
        x = layers.Concatenate()([x, skip])
    x = last(x)

    return Model(inputs=inputs, outputs=x, name="Generator_UNet")


# =============================================================================
# DISCRIMINADOR — PatchGAN 70x70
# -----------------------------------------------------------------------------
# Recibe el par (input_concat, target_o_generada) y juzga parches locales.
# Salida: tensor (30, 30, 1) con un logit por cada parche de ~70x70 px.
# =============================================================================
def build_discriminator() -> Model:
    """Construye y devuelve el Discriminador PatchGAN."""
    initializer = tf.random_normal_initializer(0.0, 0.02)
    inp = layers.Input(shape=[IMG_HEIGHT, IMG_WIDTH, TOTAL_INPUT_CHANNELS], name="input_image")
    tar = layers.Input(shape=[IMG_HEIGHT, IMG_WIDTH, 3], name="target_image")
    x = layers.Concatenate()([inp, tar])                                # (256,256,9)

    x = downsample_block(64, 4, apply_batchnorm=False)(x)               # (128,128, 64)
    x = downsample_block(128, 4)(x)                                     # ( 64, 64,128)
    x = downsample_block(256, 4)(x)                                     # ( 32, 32,256)

    x = layers.ZeroPadding2D()(x)                                       # ( 34, 34,256)
    x = layers.Conv2D(512, 4, strides=1,
                      kernel_initializer=initializer, use_bias=False)(x)  # (31,31,512)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.ZeroPadding2D()(x)                                       # ( 33, 33,512)
    last = layers.Conv2D(1, 4, strides=1,
                         kernel_initializer=initializer,
                         dtype="float32")(x)                            # ( 30, 30,  1)

    return Model(inputs=[inp, tar], outputs=last, name="Discriminator_PatchGAN")
