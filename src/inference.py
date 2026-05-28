"""
Inferencia y visualización comparativa.

Carga el generador entrenado y genera grillas (entrada, generada, target) para
ejemplos del split de test, persistiendo la figura en outputs/.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from .config import (
    EXAMPLES_FILENAME,
    GENERATOR_FILENAME,
    MODELS_DIR,
    NUM_TASKS,
    OUTPUTS_DIR,
    TASK_NAMES,
)


def load_generator() -> tf.keras.Model:
    """Carga el modelo generador entrenado desde models/."""
    g_path = MODELS_DIR / GENERATOR_FILENAME
    if not g_path.exists():
        raise FileNotFoundError(
            f"No se encontró el generador en {g_path}. "
            "Ejecuta primero scripts/train_model.py."
        )
    return tf.keras.models.load_model(str(g_path))


def show_examples(generator, test_ds, n_per_task: int = 3,
                  output_name: str | None = None) -> None:
    """Genera y guarda una grilla con n_per_task ejemplos por cada tarea."""
    collected = {tid: [] for tid in TASK_NAMES}

    for input_image, target, task_id in test_ds.unbatch().take(400):
        tid = int(task_id.numpy())
        if len(collected[tid]) < n_per_task:
            collected[tid].append((input_image, target))
        if all(len(v) >= n_per_task for v in collected.values()):
            break

    rows = NUM_TASKS * n_per_task
    fig, axes = plt.subplots(rows, 3, figsize=(9, 3 * rows))
    if rows == 1:
        axes = np.array([axes])
    r = 0
    for tid, name in TASK_NAMES.items():
        for inp, tgt in collected[tid]:
            gen = generator(tf.expand_dims(inp, 0), training=False)[0]
            triplet = [(inp[..., :3], "Input"), (gen, "Generated"), (tgt, "Target")]
            for j, (img, title) in enumerate(triplet):
                img_np = (img.numpy() + 1) / 2.0
                axes[r, j].imshow(np.clip(img_np, 0, 1))
                axes[r, j].set_title(f"{name} - {title}")
                axes[r, j].axis("off")
            r += 1
    fig.tight_layout()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUTS_DIR / (output_name or EXAMPLES_FILENAME)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[inference] Ejemplos guardados en {out_path}")
