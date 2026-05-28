# Pix2Pix Multitarea: Restauración + Super-Resolución + Sketch-to-Image

Mini Proyecto 3 — Redes Neuronales y Deep Learning
Universidad Autónoma de Occidente | Facultad de Ingeniería

Un único modelo **Conditional GAN (cGAN)** basado en **U-Net + PatchGAN** capaz
de ejecutar tres tareas de traducción imagen-a-imagen mediante un
condicionamiento por canales one-hot:

| ID | Tarea | Entrada | Objetivo |
|----|-------|---------|----------|
| TASK_0 | Restauración | foto sepia + ruido + scratches | foto limpia |
| TASK_1 | Super-Resolución | imagen down/up-sampleada 4× | imagen nítida |
| TASK_2 | Sketch-to-Image | bordes Canny invertidos | imagen real |

---

## 1. Estructura del proyecto

```
.
├── checkpoints/                   # checkpoints intermedios de entrenamiento
├── models/                        # modelos finales (generator.keras, discriminator.keras)
├── outputs/                       # métricas, gráficas y muestras visuales
│   ├── progress/                  # samples por epoch (se crea al entrenar)
│   ├── training_losses.png        # curva de pérdidas G y D
│   ├── metrics_table.png          # tabla PSNR/SSIM/MAE por tarea
│   └── final_examples.png         # grilla input/generated/target
├── src/                           # código fuente modular
│   ├── __init__.py
│   ├── config.py                  # hiperparámetros y rutas
│   ├── utils.py                   # setup de semillas, GPU, mixed precision
│   ├── dataset.py                 # descarga DIV2K + degradaciones + build_split
│   ├── data_pipeline.py           # tf.data pipeline con condicionamiento one-hot
│   ├── models.py                  # Generador U-Net y Discriminador PatchGAN
│   ├── losses.py                  # pérdidas adversarial + L1
│   ├── train.py                   # train_step, fit, save_models
│   ├── evaluate.py                # métricas PSNR/SSIM/MAE por tarea
│   └── inference.py               # carga del modelo y visualización
├── scripts/                       # puntos de entrada CLI
│   ├── prepare_dataset.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── run_inference.py
├── .dockerignore
├── .gitignore
├── Dockerfile
├── README.md
└── requirements.txt
```

## 2. Requisitos de hardware y software

- **GPU recomendada:** NVIDIA RTX 4070 Ti (12 GB VRAM). También sirven 3070/3080/4060 Ti/4080.
- **CUDA + cuDNN** compatibles con TensorFlow 2.15 (CUDA 12.x + cuDNN 8.9).
- **Sistema operativo:** Linux (Ubuntu 22.04 recomendado) o Windows 11 con WSL2.
- **Python 3.10+**.
- **~10 GB de disco** entre dataset crudo (~4 GB) y dataset procesado (~5 GB).

## 3. Instalación

```bash
# 1) Clonar/descomprimir el proyecto
cd pix2pix_multitask

# 2) Crear entorno virtual
python -m venv .venv
source .venv/bin/activate          # Linux/Mac
# .venv\Scripts\activate           # Windows

# 3) Instalar dependencias
pip install --upgrade pip
pip install -r requirements.txt
```

Verificación rápida de GPU:

```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

## 4. Pipeline de ejecución

### Paso 1 — Construir el dataset (solo la primera vez)

```bash
python scripts/prepare_dataset.py
```

Esto descarga DIV2K (~4 GB) desde el servidor oficial de ETH Zürich y construye
el dataset multitarea en disco (`dataset/train`, `dataset/val`, `dataset/test`).

### Paso 2 — Entrenar el modelo

```bash
python scripts/train_model.py --epochs 60
```

Tiempos esperados en RTX 4070 Ti con mixed precision:
- ~12–15 min por epoch.
- ~12–15 h totales para 60 epochs.

Durante el entrenamiento se generan:
- `outputs/progress/epoch_XXX.png` con una muestra por tarea por epoch.
- `checkpoints/ckpt-*` cada 10 epochs.
- `models/generator_final.keras` y `models/discriminator_final.keras` al finalizar.
- `outputs/training_losses.png` con la evolución de las pérdidas.

### Paso 3 — Evaluar métricas

```bash
python scripts/evaluate_model.py
```

Persiste:
- `outputs/metrics_per_task.json` con PSNR, SSIM y MAE por tarea.
- `outputs/metrics_table.png` con la tabla en imagen.

### Paso 4 — Generar ejemplos visuales

```bash
python scripts/run_inference.py --n-per-task 3
```

Persiste `outputs/final_examples.png`.

## 5. Hiperparámetros clave

Editables en `src/config.py`:

| Parámetro | Valor | Descripción |
|-----------|-------|-------------|
| `IMG_HEIGHT`, `IMG_WIDTH` | 256 | Resolución de trabajo |
| `BATCH_SIZE` | 4 | Ajustar a 2 si hay OOM |
| `EPOCHS` | 60 | 30 basta para validar el pipeline |
| `LAMBDA_L1` | 100 | Peso de la pérdida L1 (Pix2Pix paper) |
| `LEARNING_RATE` | 2e-4 | Adam, estándar de cGAN |
| `SR_DOWNSCALE_FACTOR` | 4 | Factor de downsample para super-resolución |
| `TRAIN_CROPS_PER_IMAGE` | 4 | Crops aleatorios por imagen base |

## 6. Modo Docker (opcional)

```bash
docker build -t pix2pix-multitask .
docker run --gpus all -v $(pwd):/app pix2pix-multitask \
    python scripts/train_model.py --epochs 60
```

Requiere [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

## 7. Métricas esperadas (orientativas)

| Tarea | PSNR (dB) | SSIM | MAE | Observación |
|-------|-----------|------|-----|-------------|
| Restauración | 22 – 26 | 0.75 – 0.85 | 0.05 – 0.09 | Reduce scratches, recupera color |
| Super-resolución 4× | 24 – 28 | 0.78 – 0.88 | 0.04 – 0.07 | Recupera bordes, suaviza texturas finas |
| Sketch-to-image | 16 – 20 | 0.55 – 0.70 | 0.10 – 0.16 | Reconstrucción plausible pero parcialmente "inventada" |

PSNR bajo en sketch-to-image no implica baja calidad perceptual: existen
múltiples soluciones válidas porque el sketch no contiene color.

## 8. Decisiones técnicas (defensa académica)

- **¿Por qué un solo modelo para tres tareas?** Las tres son funciones inversas
  de degradaciones aplicadas sobre la misma distribución de imágenes naturales.
  El target es siempre una imagen RGB limpia, por lo que comparten dominio de
  salida y espacio latente subyacente. El condicionamiento one-hot permite que
  la red opere en tres "modos" distintos sin duplicar parámetros.
- **¿Por qué U-Net?** Las skip connections preservan la estructura espacial
  entre entrada y salida, esencial cuando ambas comparten composición.
- **¿Por qué PatchGAN?** Fuerza realismo local en cada parche de ~70×70 px,
  con menos parámetros que un discriminador global y mejor captura de texturas.
- **¿Por qué L1 y no L2?** L1 produce salidas menos borrosas porque no penaliza
  cuadráticamente errores grandes; L2 promedia y suaviza.

## 9. Limitaciones conocidas

1. Las degradaciones son sintéticas; el modelo puede no generalizar a fotos
   antiguas reales (decoloración química, pliegues, daño físico).
2. Factor de super-resolución fijo en 4×.
3. Los sketches generados por Canny no son sketches humanos reales.
4. Mode collapse posible con datasets pequeños (mitigado con λ=100).
5. Sin pérdida perceptual (VGG/LPIPS): mejoraría realismo a costa de complejidad.

## 10. Referencias

1. P. Isola, J. Zhu, T. Zhou, A. Efros, "Image-to-Image Translation with
   Conditional Adversarial Networks," CVPR 2017. https://arxiv.org/abs/1611.07004
2. O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for
   Biomedical Image Segmentation," MICCAI 2015. https://arxiv.org/abs/1505.04597
3. R. Timofte et al., "NTIRE 2017 Challenge on Single Image Super-Resolution:
   Dataset and Study," CVPRW 2017.
4. I. Goodfellow et al., "Generative Adversarial Nets," NeurIPS 2014.
5. M. Mirza, S. Osindero, "Conditional Generative Adversarial Nets,"
   arXiv:1411.1784, 2014.

---

**Autor:** [Alejandro Munoz Franco, Esteban Nicolas Sanchez Tobar, ] | **Curso:** Redes Neuronales y Deep Learning |
