"""
Pipeline de datos con tf.data.

Lee los pares input/target desde disco, normaliza al rango [-1, 1] (compatible
con la activación tanh del generador) y concatena tres canales one-hot que
codifican la tarea. El tensor resultante tiene forma (H, W, 6).
"""
from __future__ import annotations

import tensorflow as tf

from .config import (
    BATCH_SIZE,
    BUFFER_SIZE,
    DATASET_DIR,
    IMG_HEIGHT,
    IMG_WIDTH,
    NUM_TASKS,
    SEED,
    TASK_NAMES,
)


def list_pairs(split_name: str) -> tuple[list[str], list[str], list[int]]:
    """Lista los pares (input_path, target_path, task_id) de un split."""
    inputs, targets, task_ids = [], [], []
    for task_id, task_name in TASK_NAMES.items():
        in_dir = DATASET_DIR / split_name / task_name / "input"
        for p in sorted(in_dir.glob("*.png")):
            inputs.append(str(p))
            targets.append(str(DATASET_DIR / split_name / task_name / "target" / p.name))
            task_ids.append(task_id)
    return inputs, targets, task_ids


def _read_normalized(path: tf.Tensor) -> tf.Tensor:
    """Lee un PNG y normaliza al rango [-1, 1]."""
    img = tf.io.read_file(path)
    img = tf.image.decode_png(img, channels=3)
    img = tf.image.resize(img, [IMG_HEIGHT, IMG_WIDTH], method="bilinear")
    img = tf.cast(img, tf.float32)
    return (img / 127.5) - 1.0


def load_image_pair(input_path: tf.Tensor, target_path: tf.Tensor,
                    task_id: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """Construye los tensores input_concat (6 canales) y target (3 canales)."""
    input_img = _read_normalized(input_path)
    target_img = _read_normalized(target_path)

    # Canales one-hot replicados espacialmente
    task_oh = tf.one_hot(task_id, NUM_TASKS, dtype=tf.float32)        # (3,)
    task_map = tf.reshape(task_oh, [1, 1, NUM_TASKS])
    task_map = tf.tile(task_map, [IMG_HEIGHT, IMG_WIDTH, 1])          # (H, W, 3)

    input_concat = tf.concat([input_img, task_map], axis=-1)          # (H, W, 6)
    return input_concat, target_img, task_id


def augment(input_concat: tf.Tensor, target_img: tf.Tensor,
            task_id: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """Augmentación ligera: flip horizontal aleatorio aplicado al par."""
    if tf.random.uniform([]) > 0.5:
        input_concat = tf.image.flip_left_right(input_concat)
        target_img = tf.image.flip_left_right(target_img)
    return input_concat, target_img, task_id


def make_dataset(split_name: str, training: bool) -> tf.data.Dataset:
    """Pipeline completo con shuffle/batch/prefetch."""
    inputs, targets, task_ids = list_pairs(split_name)
    print(f"[data] Split '{split_name}': {len(inputs)} pares totales.")
    ds = tf.data.Dataset.from_tensor_slices((inputs, targets, task_ids))
    ds = ds.map(load_image_pair, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.shuffle(BUFFER_SIZE, seed=SEED)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds
