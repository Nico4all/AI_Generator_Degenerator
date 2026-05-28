"""
Evaluación cuantitativa por tarea.

Calcula PSNR, SSIM y MAE sobre el split de test, separando los resultados por
cada una de las tres tareas. Persiste un JSON con los promedios y dibuja una
tabla en PNG para incluir directamente en el informe.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from .config import (
    CONFUSION_TASK_FILENAME,
    METRICS_FILENAME,
    OUTPUTS_DIR,
    TASK_NAMES,
)


def _denorm(img_tensor: tf.Tensor) -> tf.Tensor:
    """Lleva tensores de [-1, 1] a [0, 1]."""
    return tf.clip_by_value((img_tensor + 1.0) / 2.0, 0.0, 1.0)


def evaluate_per_task(generator, test_ds) -> dict:
    """Calcula métricas por tarea y devuelve un dict con promedios y std."""
    raw = {tid: {"psnr": [], "ssim": [], "mae": []} for tid in TASK_NAMES}

    for input_image, target, task_id in test_ds.unbatch().batch(1):
        gen = generator(input_image, training=False)
        gen_d = _denorm(gen)
        tgt_d = _denorm(target)
        psnr = tf.image.psnr(gen_d, tgt_d, max_val=1.0).numpy()[0]
        ssim = tf.image.ssim(gen_d, tgt_d, max_val=1.0).numpy()[0]
        mae = tf.reduce_mean(tf.abs(gen_d - tgt_d)).numpy()
        tid = int(task_id.numpy()[0])
        raw[tid]["psnr"].append(float(psnr))
        raw[tid]["ssim"].append(float(ssim))
        raw[tid]["mae"].append(float(mae))

    summary = {}
    print("\n=========== RESULTADOS POR TAREA ===========")
    print(f"{'Tarea':<22}{'PSNR':>10}{'SSIM':>10}{'MAE':>10}")
    print("-" * 52)
    for tid, name in TASK_NAMES.items():
        psnr_mean = float(np.mean(raw[tid]["psnr"])) if raw[tid]["psnr"] else float("nan")
        ssim_mean = float(np.mean(raw[tid]["ssim"])) if raw[tid]["ssim"] else float("nan")
        mae_mean = float(np.mean(raw[tid]["mae"])) if raw[tid]["mae"] else float("nan")
        psnr_std = float(np.std(raw[tid]["psnr"])) if raw[tid]["psnr"] else 0.0
        ssim_std = float(np.std(raw[tid]["ssim"])) if raw[tid]["ssim"] else 0.0
        mae_std = float(np.std(raw[tid]["mae"])) if raw[tid]["mae"] else 0.0
        summary[name] = {
            "psnr_mean": psnr_mean, "psnr_std": psnr_std,
            "ssim_mean": ssim_mean, "ssim_std": ssim_std,
            "mae_mean": mae_mean, "mae_std": mae_std,
            "n": len(raw[tid]["psnr"]),
        }
        print(f"{name:<22}{psnr_mean:>10.3f}{ssim_mean:>10.4f}{mae_mean:>10.4f}")
    print("=" * 52)

    # Persistir métricas
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS_DIR / METRICS_FILENAME, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    _plot_metrics_table(summary)
    return summary


def _plot_metrics_table(summary: dict) -> None:
    """Dibuja la tabla de métricas como figura para incluir en el informe."""
    rows = []
    for name, m in summary.items():
        rows.append([
            name,
            f"{m['psnr_mean']:.3f} ± {m['psnr_std']:.3f}",
            f"{m['ssim_mean']:.4f} ± {m['ssim_std']:.4f}",
            f"{m['mae_mean']:.4f} ± {m['mae_std']:.4f}",
        ])
    fig, ax = plt.subplots(figsize=(9, 2 + 0.4 * len(rows)))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=["Tarea", "PSNR (dB)", "SSIM", "MAE"],
        loc="center",
        cellLoc="center",
        colColours=["#D5E8F0"] * 4,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.0, 1.6)
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / CONFUSION_TASK_FILENAME, dpi=130, bbox_inches="tight")
    plt.close(fig)
