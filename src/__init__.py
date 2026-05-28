"""
Pix2Pix Multitarea — Paquete principal.

Un solo modelo Conditional GAN (cGAN) basado en U-Net + PatchGAN capaz de
ejecutar tres tareas de traducción imagen-a-imagen mediante condicionamiento
por canales one-hot:

    TASK_0 = Restauración        (foto degradada -> foto limpia)
    TASK_1 = Super-Resolución    (baja resolución -> alta resolución)
    TASK_2 = Sketch-to-Image     (bordes/sketch  -> imagen real)
"""

__version__ = "1.0.0"
