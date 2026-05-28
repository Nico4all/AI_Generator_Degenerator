"""
Bucle de entrenamiento Pix2Pix multitarea.

Encapsula:
    - train_step (tf.function) que entrena G y D en cada batch.
    - fit() loop completo con logging, checkpoints y muestras de progreso.
    - save_models() para persistir el modelo final.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from .config import (
    BETA_1,
    CHECKPOINT_DIR,
    CHECKPOINT_EVERY_N_EPOCHS,
    DISCRIMINATOR_FILENAME,
    EPOCHS,
    GENERATOR_FILENAME,
    LEARNING_RATE,
    LOSS_PLOT_FILENAME,
    MODELS_DIR,
    NUM_TASKS,
    OUTPUTS_DIR,
    TASK_NAMES,
)
from .losses import discriminator_loss, generator_loss


# =============================================================================
# CONSTRUCCIÓN DE OPTIMIZADORES (con mixed precision)
# =============================================================================
def build_optimizers() -> tuple[tf.keras.optimizers.Optimizer, tf.keras.optimizers.Optimizer]:
    """Optimizadores Adam envueltos en LossScaleOptimizer para mixed precision."""
    gen_opt = tf.keras.optimizers.Adam(LEARNING_RATE, beta_1=BETA_1)
    disc_opt = tf.keras.optimizers.Adam(LEARNING_RATE, beta_1=BETA_1)
    # LossScaleOptimizer hace dynamic loss scaling, necesario en float16.
    if tf.keras.mixed_precision.global_policy().name == "mixed_float16":
        gen_opt = tf.keras.mixed_precision.LossScaleOptimizer(gen_opt)
        disc_opt = tf.keras.mixed_precision.LossScaleOptimizer(disc_opt)
    return gen_opt, disc_opt


# =============================================================================
# TRAIN STEP
# =============================================================================
def make_train_step(generator, discriminator, gen_opt, disc_opt):
    """Devuelve una función @tf.function de un paso de entrenamiento.

    Se usa una factory function porque @tf.function no puede capturar
    optimizadores creados después de definir la función a nivel de módulo.
    """
    mixed = tf.keras.mixed_precision.global_policy().name == "mixed_float16"

    @tf.function
    def train_step(input_image, target):
        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
            gen_output = generator(input_image, training=True)
            disc_real = discriminator([input_image, target], training=True)
            disc_fake = discriminator([input_image, gen_output], training=True)

            gen_total, gen_gan, gen_l1 = generator_loss(disc_fake, gen_output, target)
            disc_loss = discriminator_loss(disc_real, disc_fake)

            if mixed:
                scaled_gen = gen_opt.get_scaled_loss(gen_total)
                scaled_disc = disc_opt.get_scaled_loss(disc_loss)
            else:
                scaled_gen, scaled_disc = gen_total, disc_loss

        scaled_gen_grads = gen_tape.gradient(scaled_gen, generator.trainable_variables)
        scaled_disc_grads = disc_tape.gradient(scaled_disc, discriminator.trainable_variables)

        if mixed:
            gen_grads = gen_opt.get_unscaled_gradients(scaled_gen_grads)
            disc_grads = disc_opt.get_unscaled_gradients(scaled_disc_grads)
        else:
            gen_grads, disc_grads = scaled_gen_grads, scaled_disc_grads

        gen_opt.apply_gradients(zip(gen_grads, generator.trainable_variables))
        disc_opt.apply_gradients(zip(disc_grads, discriminator.trainable_variables))
        return gen_total, gen_gan, gen_l1, disc_loss

    return train_step


# =============================================================================
# SAMPLES DE PROGRESO POR EPOCH
# =============================================================================
def save_progress_samples(generator, val_ds, epoch: int) -> None:
    """Guarda una grilla input/generada/target con una muestra por tarea."""
    seen = set()
    samples = []
    for input_image, target, task_id in val_ds.unbatch().take(128):
        tid = int(task_id.numpy())
        if tid in seen:
            continue
        seen.add(tid)
        samples.append((input_image, target, tid))
        if len(seen) == NUM_TASKS:
            break
    if not samples:
        return

    fig, axes = plt.subplots(len(samples), 3, figsize=(9, 3 * len(samples)))
    if len(samples) == 1:
        axes = np.array([axes])
    for i, (inp, tgt, tid) in enumerate(samples):
        gen = generator(tf.expand_dims(inp, 0), training=False)[0]
        triplet = [(inp[..., :3], "Input"), (gen, "Generated"), (tgt, "Target")]
        for j, (img, name) in enumerate(triplet):
            img_np = (img.numpy() + 1) / 2.0
            axes[i, j].imshow(np.clip(img_np, 0, 1))
            axes[i, j].set_title(f"{TASK_NAMES[tid]} - {name}")
            axes[i, j].axis("off")
    fig.tight_layout()
    progress_dir = OUTPUTS_DIR / "progress"
    progress_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(progress_dir / f"epoch_{epoch+1:03d}.png", dpi=110)
    plt.close(fig)


# =============================================================================
# LOOP DE ENTRENAMIENTO
# =============================================================================
def fit(generator, discriminator, train_ds, val_ds, epochs: int = EPOCHS):
    """Entrena el modelo y persiste checkpoints, muestras y curvas de pérdida."""
    gen_opt, disc_opt = build_optimizers()
    train_step = make_train_step(generator, discriminator, gen_opt, disc_opt)

    checkpoint = tf.train.Checkpoint(
        generator_optimizer=gen_opt,
        discriminator_optimizer=disc_opt,
        generator=generator,
        discriminator=discriminator,
    )
    checkpoint_prefix = str(CHECKPOINT_DIR / "ckpt")

    history = {"gen_total": [], "gen_l1": [], "disc": []}

    for epoch in range(epochs):
        start = time.time()
        gt_sum = gl_sum = dl_sum = 0.0
        n = 0
        for step, (input_image, target, _task_id) in enumerate(train_ds):
            gen_total, _gen_gan, gen_l1, disc = train_step(input_image, target)
            gt_sum += float(gen_total); gl_sum += float(gen_l1); dl_sum += float(disc); n += 1
            if step % 50 == 0:
                print(f"  Epoch {epoch+1} | step {step:4d} | "
                      f"G_total={float(gen_total):.3f} L1={float(gen_l1):.3f} D={float(disc):.3f}")

        history["gen_total"].append(gt_sum / n)
        history["gen_l1"].append(gl_sum / n)
        history["disc"].append(dl_sum / n)

        save_progress_samples(generator, val_ds, epoch)

        if (epoch + 1) % CHECKPOINT_EVERY_N_EPOCHS == 0:
            checkpoint.save(file_prefix=checkpoint_prefix)
            print(f"[train] Checkpoint guardado tras epoch {epoch+1}")

        print(f"Epoch {epoch+1}/{epochs} terminada en {time.time()-start:.1f}s "
              f"| G_total_avg={history['gen_total'][-1]:.3f} "
              f"| L1_avg={history['gen_l1'][-1]:.3f} "
              f"| D_avg={history['disc'][-1]:.3f}")

    plot_history(history)
    save_history_json(history)
    return history


# =============================================================================
# PLOT DE CURVAS Y PERSISTENCIA
# =============================================================================
def plot_history(history: dict) -> None:
    """Guarda la gráfica de evolución de pérdidas en outputs/."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(history["gen_total"], label="G total")
    ax[0].plot(history["disc"], label="D")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Loss")
    ax[0].set_title("Pérdidas G y D")
    ax[0].legend()
    ax[1].plot(history["gen_l1"], label="G L1")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("L1 loss")
    ax[1].set_title("Componente L1 del Generador")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / LOSS_PLOT_FILENAME, dpi=120)
    plt.close(fig)


def save_history_json(history: dict) -> None:
    path = OUTPUTS_DIR / "training_history.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def save_models(generator, discriminator) -> None:
    """Persiste los modelos en formato .keras nativo."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    g_path = MODELS_DIR / GENERATOR_FILENAME
    d_path = MODELS_DIR / DISCRIMINATOR_FILENAME
    generator.save(str(g_path))
    discriminator.save(str(d_path))
    print(f"[train] Modelos guardados en {MODELS_DIR}")
    return g_path, d_path
