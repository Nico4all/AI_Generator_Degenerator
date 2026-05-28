"""Punto de entrada: evalúa el modelo entrenado y persiste métricas."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ensure_directories
from src.data_pipeline import make_dataset
from src.evaluate import evaluate_per_task
from src.inference import load_generator
from src.utils import setup_environment


def main():
    setup_environment(enable_mixed_precision=True)
    ensure_directories()
    test_ds = make_dataset("test", training=False)
    generator = load_generator()
    evaluate_per_task(generator, test_ds)


if __name__ == "__main__":
    main()
