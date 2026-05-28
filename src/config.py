"""
Configuración global del proyecto.

Centraliza hiperparámetros, rutas y constantes para facilitar la experimentación
sin tener que tocar la lógica de cada módulo. Cualquier cambio debe hacerse
preferiblemente aquí.
"""
from pathlib import Path

# =============================================================================
# REPRODUCIBILIDAD
# =============================================================================
SEED = 42

# =============================================================================
# DIMENSIONES Y CANALES
# =============================================================================
IMG_HEIGHT = 256
IMG_WIDTH = 256
INPUT_CHANNELS = 3                              # RGB de la imagen degradada
TASK_CHANNELS = 3                               # one-hot de la tarea (3 tareas)
TOTAL_INPUT_CHANNELS = INPUT_CHANNELS + TASK_CHANNELS   # 6 canales al generador

# =============================================================================
# HIPERPARÁMETROS DE ENTRENAMIENTO
# -----------------------------------------------------------------------------
# Ajustados para RTX 4070 Ti (12 GB VRAM) con mixed precision activado.
# =============================================================================
BATCH_SIZE = 4
BUFFER_SIZE = 1000
EPOCHS = 60
LAMBDA_L1 = 100                                 # peso L1 (valor del paper Pix2Pix)
LEARNING_RATE = 2e-4
BETA_1 = 0.5                                    # Adam beta1 estándar en GANs

CHECKPOINT_EVERY_N_EPOCHS = 10
SAMPLE_EVERY_EPOCH = True

# =============================================================================
# DEFINICIÓN DE TAREAS
# =============================================================================
NUM_TASKS = 3
TASK_RESTORATION = 0
TASK_SUPER_RES = 1
TASK_EDGES = 2
TASK_NAMES = {
    TASK_RESTORATION: "restoration",
    TASK_SUPER_RES: "super_resolution",
    TASK_EDGES: "edges_to_image",
}

# =============================================================================
# CONFIGURACIÓN DEL DATASET
# =============================================================================
DIV2K_TRAIN_URL = "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip"
DIV2K_VALID_URL = "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"

# Cuántos crops aleatorios por imagen base
TRAIN_CROPS_PER_IMAGE = 4
VAL_CROPS_PER_IMAGE = 2
TEST_CROPS_PER_IMAGE = 1

# Subset máximo de imágenes base (None = todas).
MAX_TRAIN_IMAGES = 700
MAX_VAL_IMAGES = 100
MAX_TEST_IMAGES = 100

# Factor de downscale para la tarea de super-resolución
SR_DOWNSCALE_FACTOR = 4

# =============================================================================
# RUTAS DEL PROYECTO
# -----------------------------------------------------------------------------
# Todas relativas a la raíz del repositorio (carpeta padre de src/).
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DIR = PROJECT_ROOT / "raw_div2k"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def ensure_directories() -> None:
    """Crea las carpetas del proyecto si no existen."""
    for d in [DATASET_DIR, RAW_DIR, CHECKPOINT_DIR, MODELS_DIR, OUTPUTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)


# =============================================================================
# NOMBRES DE ARCHIVOS DE SALIDA
# =============================================================================
GENERATOR_FILENAME = "generator_final.keras"
DISCRIMINATOR_FILENAME = "discriminator_final.keras"
METRICS_FILENAME = "metrics_per_task.json"
LOSS_PLOT_FILENAME = "training_losses.png"
EXAMPLES_FILENAME = "final_examples.png"
CONFUSION_TASK_FILENAME = "metrics_table.png"
