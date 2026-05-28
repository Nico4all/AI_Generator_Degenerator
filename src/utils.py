"""
Utilidades transversales: configuración de semillas, GPU y mixed precision.

Esta capa aisla las llamadas a TF/CUDA del resto del código para que los
módulos de modelo y datos se mantengan limpios.
"""
from __future__ import annotations

import os
import random

import numpy as np
import tensorflow as tf

from .config import SEED


def set_seeds(seed: int = SEED) -> None:
    """Fija las semillas en NumPy, Python y TensorFlow para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def configure_gpu(enable_mixed_precision: bool = True) -> list:
    """
    Configura la GPU: crecimiento dinámico de memoria y mixed precision.

    Mixed precision usa float16 para operaciones internas y float32 para
    acumular, reduciendo VRAM y aprovechando los Tensor Cores de la 4070 Ti.
    """
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as exc:  # pragma: no cover
            print(f"[warning] No se pudo activar memory growth en {gpu}: {exc}")

    if enable_mixed_precision and gpus:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        print("[utils] Mixed precision activado: mixed_float16")
    else:
        tf.keras.mixed_precision.set_global_policy("float32")
        print("[utils] Mixed precision desactivado: float32")
    return gpus


def setup_environment(enable_mixed_precision: bool = True) -> None:
    """Atajo que aplica semillas + configuración GPU de una sola vez."""
    set_seeds()
    gpus = configure_gpu(enable_mixed_precision)
    print(f"[utils] TensorFlow {tf.__version__} | GPUs detectadas: {gpus}")
