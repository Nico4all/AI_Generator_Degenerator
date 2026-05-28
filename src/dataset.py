"""
Construcción del dataset personalizado multitarea.

Este módulo encapsula:
    1. La descarga del dataset base DIV2K (800 train + 100 val).
    2. Las funciones de degradación que generan las entradas sintéticas:
            - degrade_old_photo()    -> tarea de restauración.
            - downscale_for_sr()     -> tarea de super-resolución.
            - generate_sketch()      -> tarea de bordes/sketch a imagen.
    3. La función `prepare_full_dataset` que itera DIV2K, hace crops y
       guarda los pares input/target en la estructura de carpetas requerida.
"""
from __future__ import annotations

import random
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .config import (
    DIV2K_TRAIN_URL,
    DIV2K_VALID_URL,
    DATASET_DIR,
    IMG_HEIGHT,
    MAX_TEST_IMAGES,
    MAX_TRAIN_IMAGES,
    MAX_VAL_IMAGES,
    RAW_DIR,
    SR_DOWNSCALE_FACTOR,
    TASK_NAMES,
    TEST_CROPS_PER_IMAGE,
    TRAIN_CROPS_PER_IMAGE,
    VAL_CROPS_PER_IMAGE,
)


# =============================================================================
# 1. DESCARGA DE DIV2K
# -----------------------------------------------------------------------------
# DIV2K (DIVerse 2K) es el dataset estándar de super-resolución del ETH Zürich.
# 800 imágenes de entrenamiento + 100 de validación en alta resolución (2K).
# Licencia académica permite su uso en proyectos universitarios.
# =============================================================================
def _download_and_extract(url: str, dest_zip: Path, extract_to: Path) -> None:
    """Descarga un ZIP si no existe y extrae todas las imágenes PNG."""
    if not dest_zip.exists():
        print(f"[dataset] Descargando {url} ...")
        urllib.request.urlretrieve(url, dest_zip)
        print(f"[dataset]   -> guardado en {dest_zip}")

    if not any(extract_to.glob("*.png")):
        print(f"[dataset] Extrayendo {dest_zip} ...")
        with zipfile.ZipFile(dest_zip, "r") as z:
            z.extractall(extract_to)
        # DIV2K extrae en subcarpeta; aplanamos al directorio destino
        for sub in extract_to.iterdir():
            if sub.is_dir():
                for img in sub.glob("*.png"):
                    img.rename(extract_to / img.name)
                sub.rmdir()
        print(f"[dataset]   -> extraído en {extract_to}")


def ensure_div2k() -> tuple[Path, Path]:
    """Descarga DIV2K si es necesario y devuelve los paths train/val."""
    train_dir = RAW_DIR / "train"
    val_dir = RAW_DIR / "val"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(exist_ok=True)
    val_dir.mkdir(exist_ok=True)
    _download_and_extract(DIV2K_TRAIN_URL, RAW_DIR / "DIV2K_train_HR.zip", train_dir)
    _download_and_extract(DIV2K_VALID_URL, RAW_DIR / "DIV2K_valid_HR.zip", val_dir)
    return train_dir, val_dir


# =============================================================================
# 2. FUNCIONES DE DEGRADACIÓN
# -----------------------------------------------------------------------------
# Trabajan sobre arrays NumPy uint8 RGB y devuelven NumPy uint8 RGB.
# Se ejecutan en CPU, solo una vez al construir el dataset en disco.
# =============================================================================
def degrade_old_photo(img: np.ndarray) -> np.ndarray:
    """Simula una fotografía antigua.

    Aplica una combinación aleatoria de:
        - virado sepia (matriz clásica de virado),
        - reducción de saturación y brillo,
        - desenfoque gaussiano,
        - ruido gaussiano,
        - rasguños (scratches) blancos sintéticos,
        - manchas oscuras puntuales.
    """
    h, w = img.shape[:2]
    out = img.astype(np.float32)

    # Mezcla con sepia
    sepia_filter = np.array(
        [[0.272, 0.534, 0.131],
         [0.349, 0.686, 0.168],
         [0.393, 0.769, 0.189]]
    )
    sepia = cv2.transform(out, sepia_filter)
    alpha = np.random.uniform(0.4, 0.8)
    out = (1 - alpha) * out + alpha * sepia
    out = np.clip(out, 0, 255)

    # Saturación y brillo reducidos
    hsv = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] *= np.random.uniform(0.3, 0.6)
    hsv[..., 2] *= np.random.uniform(0.7, 0.95)
    hsv = np.clip(hsv, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    # Desenfoque
    k = random.choice([3, 5])
    out = cv2.GaussianBlur(out, (k, k), 0)

    # Ruido gaussiano
    sigma = np.random.uniform(5, 20)
    noise = np.random.normal(0, sigma, out.shape).astype(np.float32)
    out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Rasguños
    n_scratches = np.random.randint(2, 6)
    for _ in range(n_scratches):
        x1, y1 = np.random.randint(0, w), np.random.randint(0, h)
        x2, y2 = np.random.randint(0, w), np.random.randint(0, h)
        thickness = int(np.random.choice([1, 1, 2]))
        color = tuple(int(c) for c in np.random.randint(200, 256, 3))
        cv2.line(out, (x1, y1), (x2, y2), color, thickness)

    # Manchas
    n_stains = np.random.randint(1, 4)
    for _ in range(n_stains):
        cx, cy = np.random.randint(0, w), np.random.randint(0, h)
        r = np.random.randint(10, 30)
        overlay = out.copy()
        cv2.circle(overlay, (cx, cy), r, (40, 30, 20), -1)
        out = cv2.addWeighted(overlay, 0.25, out, 0.75, 0)

    return out


def downscale_for_sr(img: np.ndarray, scale: int = SR_DOWNSCALE_FACTOR) -> np.ndarray:
    """Versión de baja resolución para super-resolución.

    Downsample bicúbico al factor `scale` y upsample bilineal de vuelta al
    tamaño original, de forma que la entrada y el target tienen la misma
    dimensión y el modelo aprende a recuperar la pérdida de detalle.
    """
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // scale, h // scale), interpolation=cv2.INTER_CUBIC)
    up = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return up


def generate_sketch(img: np.ndarray) -> np.ndarray:
    """Genera una versión tipo boceto usando Canny edge detection.

    Devuelve una imagen RGB de 3 canales replicados con líneas oscuras sobre
    fondo blanco, similar a un sketch a lápiz.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    v = float(np.median(blurred))
    lower = int(max(0, 0.66 * v))
    upper = int(min(255, 1.33 * v))
    edges = cv2.Canny(blurred, lower, upper)
    sketch = 255 - edges
    sketch_rgb = cv2.cvtColor(sketch, cv2.COLOR_GRAY2RGB)
    return sketch_rgb


# =============================================================================
# 3. CONSTRUCCIÓN DEL DATASET EN DISCO
# =============================================================================
def _random_crop(img: np.ndarray, size: int = IMG_HEIGHT) -> np.ndarray:
    """Crop aleatorio cuadrado. Si la imagen es menor, primero la upsamplea."""
    h, w = img.shape[:2]
    if h < size or w < size:
        img = cv2.resize(img, (max(size, w), max(size, h)))
        h, w = img.shape[:2]
    top = np.random.randint(0, h - size + 1)
    left = np.random.randint(0, w - size + 1)
    return img[top:top + size, left:left + size]


def _build_split(src_dir: Path, split_name: str,
                 crops_per_image: int, max_images: int | None) -> int:
    """Procesa todas las imágenes de un split y genera los pares por tarea."""
    image_paths = sorted(src_dir.glob("*.png"))
    if max_images is not None:
        image_paths = image_paths[:max_images]

    for task_name in TASK_NAMES.values():
        (DATASET_DIR / split_name / task_name / "input").mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / split_name / task_name / "target").mkdir(parents=True, exist_ok=True)

    print(f"\n[dataset] Procesando split '{split_name}' con {len(image_paths)} imágenes base...")
    counter = 0
    for idx, img_path in enumerate(image_paths):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        for c in range(crops_per_image):
            crop = _random_crop(img_rgb, IMG_HEIGHT)
            name = f"{idx:04d}_{c}.png"

            # TASK 0 - restoration
            degraded = degrade_old_photo(crop)
            cv2.imwrite(str(DATASET_DIR / split_name / "restoration" / "input" / name),
                        cv2.cvtColor(degraded, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(DATASET_DIR / split_name / "restoration" / "target" / name),
                        cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))

            # TASK 1 - super_resolution
            lr = downscale_for_sr(crop)
            cv2.imwrite(str(DATASET_DIR / split_name / "super_resolution" / "input" / name),
                        cv2.cvtColor(lr, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(DATASET_DIR / split_name / "super_resolution" / "target" / name),
                        cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))

            # TASK 2 - edges_to_image
            sketch = generate_sketch(crop)
            cv2.imwrite(str(DATASET_DIR / split_name / "edges_to_image" / "input" / name),
                        cv2.cvtColor(sketch, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(DATASET_DIR / split_name / "edges_to_image" / "target" / name),
                        cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
            counter += 1

        if (idx + 1) % 50 == 0:
            print(f"[dataset]   {idx + 1}/{len(image_paths)} imágenes procesadas...")

    print(f"[dataset]   -> {counter} crops generados en split '{split_name}'.")
    return counter


def prepare_full_dataset(force_rebuild: bool = False) -> None:
    """Punto de entrada para construir el dataset multitarea completo."""
    sentinel = DATASET_DIR / ".built"
    if sentinel.exists() and not force_rebuild:
        print("[dataset] Dataset ya construido (sentinel encontrado). Use force_rebuild=True para reconstruir.")
        return

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    train_dir, val_dir = ensure_div2k()

    # Reservamos las últimas 100 imágenes del train como conjunto de test,
    # ya que DIV2K no provee split de test público con ground-truth.
    train_paths = sorted(train_dir.glob("*.png"))
    test_paths = train_paths[-100:]
    test_subset_dir = RAW_DIR / "test_subset"
    test_subset_dir.mkdir(exist_ok=True)
    for p in test_paths:
        tgt = test_subset_dir / p.name
        if not tgt.exists():
            tgt.write_bytes(p.read_bytes())

    # Quitamos las 100 reservadas de la lista de train respetando el límite
    train_paths_effective = train_paths[:-100]
    # Construimos split de train usando solo el subconjunto efectivo
    # (re-pointamos el src_dir a una carpeta virtual sería overkill; usamos
    #  el directorio original y limitamos con max_images).
    _build_split(train_dir, "train",
                 crops_per_image=TRAIN_CROPS_PER_IMAGE,
                 max_images=min(MAX_TRAIN_IMAGES, len(train_paths_effective)))
    _build_split(val_dir, "val",
                 crops_per_image=VAL_CROPS_PER_IMAGE,
                 max_images=MAX_VAL_IMAGES)
    _build_split(test_subset_dir, "test",
                 crops_per_image=TEST_CROPS_PER_IMAGE,
                 max_images=MAX_TEST_IMAGES)

    sentinel.touch()
    print("\n[dataset] Dataset multitarea construido correctamente.")
