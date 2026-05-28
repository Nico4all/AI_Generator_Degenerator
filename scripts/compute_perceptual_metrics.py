"""
Cálculo de métricas perceptuales (FID y VGG perceptual distance) sobre el
split de test, separadas por tarea.

Uso desde Docker:

    docker run --rm -it --gpus all -v ${PWD}:/app pix2pix-multitask \
        python scripts/compute_perceptual_metrics.py

Salidas (en outputs/):
    - perceptual_metrics.json        métricas crudas
    - perceptual_metrics_table.png   tabla lista para el informe
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.config import OUTPUTS_DIR, TASK_NAMES, ensure_directories
from src.data_pipeline import make_dataset
from src.inference import load_generator
from src.metrics_perceptual import FIDCalculator, VGGPerceptualDistance
from src.utils import setup_environment


def denorm_clip(x: np.ndarray) -> np.ndarray:
    """De [-1, 1] a [-1, 1] con clipping (las redes preentrenadas aceptan ese rango)."""
    return np.clip(x, -1.0, 1.0)


def collect_images_per_task(generator, test_ds) -> dict:
    """Genera y agrupa las imágenes reales y generadas por tarea."""
    by_task = {tid: {"real": [], "gen": []} for tid in TASK_NAMES}
    print("[metrics] Generando imágenes y recolectando por tarea...")

    for input_image, target, task_id in test_ds.unbatch().batch(1):
        gen = generator(input_image, training=False)
        tid = int(task_id.numpy()[0])
        # Cast a float32 para los pasos posteriores (los outputs vienen en float32
        # gracias a la última capa, pero los targets pueden venir en float16 si
        # mixed precision está activo)
        by_task[tid]["real"].append(target.numpy()[0].astype(np.float32))
        by_task[tid]["gen"].append(gen.numpy()[0].astype(np.float32))

    for tid in by_task:
        by_task[tid]["real"] = denorm_clip(np.stack(by_task[tid]["real"]))
        by_task[tid]["gen"] = denorm_clip(np.stack(by_task[tid]["gen"]))
        print(f"[metrics]   {TASK_NAMES[tid]}: {len(by_task[tid]['real'])} imágenes")

    return by_task


def plot_metrics_table(summary: dict) -> None:
    """Tabla en imagen con las métricas perceptuales."""
    rows = []
    for name, m in summary.items():
        rows.append([
            name,
            f"{m['fid']:.3f}",
            f"{m['vgg_perceptual_mean']:.4f} ± {m['vgg_perceptual_std']:.4f}",
            str(m["n_images"]),
        ])
    fig, ax = plt.subplots(figsize=(10, 2 + 0.4 * len(rows)))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=["Tarea", "FID ↓", "VGG Perceptual Distance ↓", "n"],
        loc="center",
        cellLoc="center",
        colColours=["#D5E8F0"] * 4,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.0, 1.6)
    fig.tight_layout()
    out_path = OUTPUTS_DIR / "perceptual_metrics_table.png"
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[metrics] Tabla guardada en {out_path}")


def main():
    # Importante: usamos precisión completa para las redes preentrenadas
    setup_environment(enable_mixed_precision=False)
    ensure_directories()

    print("[metrics] Cargando generador entrenado...")
    generator = load_generator()
    print("[metrics] Cargando dataset de test...")
    test_ds = make_dataset("test", training=False)

    # 1. Generar todas las imágenes una vez
    by_task = collect_images_per_task(generator, test_ds)

    # 2. Liberar memoria del generador antes de cargar Inception y VGG
    print("[metrics] Liberando memoria del generador...")
    del generator
    tf.keras.backend.clear_session()

    # 3. Calcular FID
    print("\n[metrics] Inicializando InceptionV3 para FID...")
    print("[metrics] (la primera vez descarga ~90 MB de pesos)")
    fid_calc = FIDCalculator()

    results = {}
    for tid, task_name in TASK_NAMES.items():
        real = by_task[tid]["real"]
        gen = by_task[tid]["gen"]
        print(f"\n[metrics] === Tarea: {task_name} ({len(real)} imágenes) ===")
        t0 = time.time()
        print("[metrics]   Calculando FID...")
        fid_score = fid_calc.compute(real, gen)
        t_fid = time.time() - t0
        print(f"[metrics]   FID = {fid_score:.3f}  (en {t_fid:.1f}s)")
        results[task_name] = {"fid": fid_score, "n_images": len(real)}

    # 4. Liberar Inception y cargar VGG
    print("\n[metrics] Liberando InceptionV3...")
    del fid_calc
    tf.keras.backend.clear_session()

    print("[metrics] Inicializando VGG16 para distancia perceptual...")
    print("[metrics] (la primera vez descarga ~530 MB de pesos)")
    vgg_calc = VGGPerceptualDistance()

    for tid, task_name in TASK_NAMES.items():
        real = by_task[tid]["real"]
        gen = by_task[tid]["gen"]
        t0 = time.time()
        print(f"[metrics] Calculando VGG perceptual distance para '{task_name}'...")
        vgg_mean, vgg_std = vgg_calc.compute_batch(real, gen)
        t_vgg = time.time() - t0
        print(f"[metrics]   VGG distance = {vgg_mean:.4f} ± {vgg_std:.4f}  (en {t_vgg:.1f}s)")
        results[task_name]["vgg_perceptual_mean"] = vgg_mean
        results[task_name]["vgg_perceptual_std"] = vgg_std

    # 5. Resumen e impresión
    print("\n" + "=" * 60)
    print("RESUMEN MÉTRICAS PERCEPTUALES (más bajo = mejor)")
    print("=" * 60)
    print(f"{'Tarea':<22}{'FID':>12}{'VGG Dist':>18}")
    print("-" * 60)
    for name, m in results.items():
        print(f"{name:<22}{m['fid']:>12.3f}"
              f"{m['vgg_perceptual_mean']:>12.4f} ± {m['vgg_perceptual_std']:.4f}")
    print("=" * 60)

    # 6. Persistencia
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUTS_DIR / "perceptual_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[metrics] JSON guardado en {json_path}")

    plot_metrics_table(results)
    print("[metrics] Listo.")


if __name__ == "__main__":
    main()