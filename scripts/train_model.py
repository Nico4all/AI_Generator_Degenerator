"""Punto de entrada: entrena el Pix2Pix multitarea y guarda el modelo final."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import EPOCHS, ensure_directories
from src.data_pipeline import make_dataset
from src.dataset import prepare_full_dataset
from src.models import build_discriminator, build_generator
from src.train import fit, save_models
from src.utils import setup_environment


def main():
    parser = argparse.ArgumentParser(description="Entrena el Pix2Pix multitarea.")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help="Número de epochs a entrenar.")
    parser.add_argument("--no-mixed-precision", action="store_true",
                        help="Desactiva mixed precision (útil para depuración).")
    args = parser.parse_args()

    setup_environment(enable_mixed_precision=not args.no_mixed_precision)
    ensure_directories()

    # 1) Asegurar dataset
    prepare_full_dataset(force_rebuild=False)

    # 2) Datasets tf.data
    train_ds = make_dataset("train", training=True)
    val_ds = make_dataset("val", training=False)

    # 3) Construir modelos
    generator = build_generator()
    discriminator = build_discriminator()
    print("\n----- GENERATOR -----")
    generator.summary()
    print("\n----- DISCRIMINATOR -----")
    discriminator.summary()

    # 4) Entrenamiento
    print(f"\n[main] Iniciando entrenamiento durante {args.epochs} epochs...")
    fit(generator, discriminator, train_ds, val_ds, epochs=args.epochs)

    # 5) Guardado final
    save_models(generator, discriminator)
    print("[main] Entrenamiento completado.")


if __name__ == "__main__":
    main()
