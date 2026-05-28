"""Punto de entrada: genera grillas comparativas con el modelo entrenado."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ensure_directories
from src.data_pipeline import make_dataset
from src.inference import load_generator, show_examples
from src.utils import setup_environment


def main():
    parser = argparse.ArgumentParser(description="Genera ejemplos visuales del modelo.")
    parser.add_argument("--n-per-task", type=int, default=3,
                        help="Número de ejemplos por cada tarea.")
    parser.add_argument("--split", choices=["test", "val", "train"], default="test")
    parser.add_argument("--output-name", default=None,
                        help="Nombre del archivo PNG de salida (en outputs/).")
    args = parser.parse_args()

    setup_environment(enable_mixed_precision=True)
    ensure_directories()
    ds = make_dataset(args.split, training=False)
    generator = load_generator()
    show_examples(generator, ds, n_per_task=args.n_per_task, output_name=args.output_name)


if __name__ == "__main__":
    main()
