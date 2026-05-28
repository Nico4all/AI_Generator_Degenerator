"""Punto de entrada: descarga DIV2K y construye el dataset multitarea."""
import argparse
import sys
from pathlib import Path

# Permite ejecutar el script desde la raíz del repo.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ensure_directories
from src.dataset import prepare_full_dataset


def main():
    parser = argparse.ArgumentParser(description="Prepara el dataset multitarea Pix2Pix.")
    parser.add_argument("--force-rebuild", action="store_true",
                        help="Reconstruye el dataset aunque ya exista la marca sentinel.")
    args = parser.parse_args()

    ensure_directories()
    prepare_full_dataset(force_rebuild=args.force_rebuild)


if __name__ == "__main__":
    main()
