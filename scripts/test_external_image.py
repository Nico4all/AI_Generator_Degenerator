"""
Prueba del modelo con imágenes fuera del dataset de entrenamiento.

Este script demuestra la generalización del modelo a imágenes que NO formaron
parte del dataset DIV2K usado para entrenar/evaluar. Soporta cuatro modos:

    demo     -> Toma una imagen limpia cualquiera, le aplica las tres
                degradaciones sintéticas en el script y muestra cómo el modelo
                recupera en cada tarea. Genera un grid 3x3.
                Caso de uso: cualquier foto tuya. Es el modo más demostrativo
                para la defensa porque muestra las tres tareas con la misma
                imagen.

    restore  -> La imagen YA es una foto antigua real (escaneada, foto de
                archivo familiar, etc.). El modelo intenta restaurarla
                directamente.
                Caso de uso: foto antigua real, sin degradación sintética.

    upscale  -> La imagen es de baja resolución (o se fuerza a serlo). El
                modelo intenta aumentar su resolución.

    sketch   -> La imagen es un sketch real (dibujo a mano) o se genera con
                Canny desde una foto. El modelo intenta colorearlo.

Uso desde Docker:

    # Coloca tu imagen en la carpeta del proyecto, por ejemplo:
    # ./external_images/foto.jpg

    # Modo demo (3 tareas con la misma imagen):
    docker run --rm -it --gpus all -v ${PWD}:/app pix2pix-multitask `
    python scripts/test_external_image.py `
    --image external_images/DM3.jpg --mode demo --measure-time

    # Modo restauración (foto antigua real):
    docker run --rm -it --gpus all -v ${PWD}:/app pix2pix-multitask `
    python scripts/test_external_image.py `
    --image external_images/AT.jpg --mode restore
    
    # Modo super-resolución:
    docker run --rm -it --gpus all -v ${PWD}:/app pix2pix-multitask `
    python scripts/test_external_image.py `
    --image external_images/LR.jpg --mode upscale

    # Modo sketch (dibujo a mano):
    docker run --rm -it --gpus all -v ${PWD}:/app pix2pix-multitask `
    python scripts/test_external_image.py `
    --image external_images/DR.jpg --mode sketch
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.config import (
    GENERATOR_FILENAME,
    IMG_HEIGHT,
    IMG_WIDTH,
    MODELS_DIR,
    NUM_TASKS,
    OUTPUTS_DIR,
    TASK_EDGES,
    TASK_NAMES,
    TASK_RESTORATION,
    TASK_SUPER_RES,
    ensure_directories,
)
from src.dataset import degrade_old_photo, downscale_for_sr, generate_sketch
from src.utils import setup_environment


# =============================================================================
# UTILIDADES
# =============================================================================
def load_image(path: str, size: int = IMG_HEIGHT) -> np.ndarray:
    """Carga una imagen del disco y la redimensiona a size x size RGB uint8."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"No se encontró la imagen: {path}")
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"No se pudo decodificar la imagen: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # Crop central cuadrado para evitar deformaciones
    h, w = img.shape[:2]
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    img = img[top:top + side, left:left + side]
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def prepare_input(img_rgb_uint8: np.ndarray, task_id: int) -> tf.Tensor:
    """Construye el tensor de input (1, H, W, 6) listo para el generador."""
    img_norm = (img_rgb_uint8.astype(np.float32) / 127.5) - 1.0

    task_oh = tf.one_hot(task_id, NUM_TASKS, dtype=tf.float32)
    task_map = tf.reshape(task_oh, [1, 1, NUM_TASKS])
    task_map = tf.tile(task_map, [IMG_HEIGHT, IMG_WIDTH, 1])

    input_concat = tf.concat([tf.constant(img_norm), task_map], axis=-1)
    return tf.expand_dims(input_concat, 0)


def denorm(img: np.ndarray | tf.Tensor) -> np.ndarray:
    """De [-1, 1] a [0, 1] en numpy."""
    arr = img.numpy() if hasattr(img, "numpy") else img
    return np.clip((arr + 1.0) / 2.0, 0.0, 1.0)


def measure_inference_time(generator, input_tensor, n_runs: int = 10) -> float:
    """Mide tiempo promedio de inferencia tras un warmup."""
    # Warmup: la primera llamada compila el grafo
    _ = generator(input_tensor, training=False)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = generator(input_tensor, training=False)
        times.append(time.perf_counter() - t0)
    return float(np.mean(times) * 1000)  # ms


# =============================================================================
# MODOS DE PRUEBA
# =============================================================================
def run_demo(generator, image_path: str, output_name: str | None) -> None:
    """
    Modo demo: imagen limpia -> aplicar las 3 degradaciones -> recuperar.
    Genera un grid 3x3 (filas=tareas, columnas=Original/Degradada/Generada).
    """
    print(f"[demo] Cargando imagen: {image_path}")
    img = load_image(image_path)

    # Generar las tres entradas degradadas
    print("[demo] Aplicando degradaciones sintéticas...")
    degraded = degrade_old_photo(img)
    lr = downscale_for_sr(img)
    sketch = generate_sketch(img)

    pairs = [
        (degraded, TASK_RESTORATION, "restoration"),
        (lr, TASK_SUPER_RES, "super_resolution"),
        (sketch, TASK_EDGES, "edges_to_image"),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    for i, (deg, task_id, name) in enumerate(pairs):
        print(f"[demo] Generando para tarea: {name}")
        input_tensor = prepare_input(deg, task_id)
        gen = generator(input_tensor, training=False)[0]
        gen_img = denorm(gen)

        axes[i, 0].imshow(img); axes[i, 0].set_title(f"{name} - Original")
        axes[i, 1].imshow(deg); axes[i, 1].set_title(f"{name} - Degradada (input)")
        axes[i, 2].imshow(gen_img); axes[i, 2].set_title(f"{name} - Generada (output)")
        for j in range(3):
            axes[i, j].axis("off")
    fig.tight_layout()

    out_path = OUTPUTS_DIR / (output_name or "external_demo.png")
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[demo] Resultado guardado en: {out_path}")


def run_single_task(generator, image_path: str, task_id: int, mode_name: str,
                    output_name: str | None,
                    degrade_first: bool = False) -> None:
    """
    Modo de tarea única: la imagen YA viene degradada (caso real) o se le
    aplica la degradación correspondiente (degrade_first=True).
    """
    print(f"[{mode_name}] Cargando imagen: {image_path}")
    img = load_image(image_path)

    if degrade_first:
        if task_id == TASK_RESTORATION:
            input_img = degrade_old_photo(img)
            input_title = "Degradada artificialmente"
        elif task_id == TASK_SUPER_RES:
            input_img = downscale_for_sr(img)
            input_title = "Baja resolución artificial"
        else:
            input_img = generate_sketch(img)
            input_title = "Sketch desde Canny"
    else:
        input_img = img
        input_title = "Input real"

    print(f"[{mode_name}] Ejecutando inferencia...")
    input_tensor = prepare_input(input_img, task_id)
    gen = generator(input_tensor, training=False)[0]
    gen_img = denorm(gen)

    # Si tenemos referencia (imagen limpia), mostramos 3 paneles; si no, solo 2
    if degrade_first:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(input_img); axes[0].set_title(input_title)
        axes[1].imshow(gen_img); axes[1].set_title("Generada (output)")
        axes[2].imshow(img); axes[2].set_title("Imagen limpia (referencia)")
        for ax in axes:
            ax.axis("off")
    else:
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(input_img); axes[0].set_title(input_title)
        axes[1].imshow(gen_img); axes[1].set_title("Generada (output)")
        for ax in axes:
            ax.axis("off")

    fig.tight_layout()
    out_path = OUTPUTS_DIR / (output_name or f"external_{mode_name}.png")
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[{mode_name}] Resultado guardado en: {out_path}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Prueba del modelo Pix2Pix multitarea con imágenes fuera del dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--image", required=True,
                        help="Ruta a la imagen de prueba.")
    parser.add_argument("--mode", required=True,
                        choices=["demo", "restore", "upscale", "sketch"],
                        help="Modo de prueba. 'demo' es el más demostrativo.")
    parser.add_argument("--output-name", default=None,
                        help="Nombre del archivo PNG de salida (en outputs/).")
    parser.add_argument("--force-degrade", action="store_true",
                        help="En modos restore/upscale/sketch: si la imagen es "
                             "limpia, aplica la degradación correspondiente "
                             "antes de pasarla al modelo.")
    parser.add_argument("--measure-time", action="store_true",
                        help="Mide y reporta el tiempo de inferencia.")
    args = parser.parse_args()

    setup_environment(enable_mixed_precision=True)
    ensure_directories()

    # Cargar modelo
    g_path = MODELS_DIR / GENERATOR_FILENAME
    if not g_path.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo en {g_path}. "
            "Entrena primero con scripts/train_model.py."
        )
    print(f"[main] Cargando generador desde {g_path}...")
    generator = tf.keras.models.load_model(str(g_path))
    print("[main] Modelo cargado.")

    # Medir tiempo de inferencia si se solicita
    if args.measure_time:
        print("[main] Midiendo tiempo de inferencia (10 corridas tras warmup)...")
        dummy_img = load_image(args.image)
        dummy_input = prepare_input(dummy_img, TASK_RESTORATION)
        ms = measure_inference_time(generator, dummy_input)
        print(f"[main] Tiempo medio de inferencia: {ms:.2f} ms por imagen")

    # Ejecutar el modo elegido
    if args.mode == "demo":
        run_demo(generator, args.image, args.output_name)
    elif args.mode == "restore":
        run_single_task(generator, args.image, TASK_RESTORATION, "restore",
                        args.output_name, degrade_first=args.force_degrade)
    elif args.mode == "upscale":
        run_single_task(generator, args.image, TASK_SUPER_RES, "upscale",
                        args.output_name, degrade_first=args.force_degrade)
    elif args.mode == "sketch":
        run_single_task(generator, args.image, TASK_EDGES, "sketch",
                        args.output_name, degrade_first=args.force_degrade)

    print("[main] Listo.")


if __name__ == "__main__":
    main()