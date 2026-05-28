# Imagen base oficial de TensorFlow con soporte GPU (CUDA 12.x)
FROM tensorflow/tensorflow:2.15.0-gpu

# Evita prompts interactivos de apt
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Dependencias de sistema (OpenCV requiere libGL y otras libs gráficas)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        wget \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Instalación de dependencias Python (cacheable)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copia del proyecto
COPY . .

# Por defecto solo abre un shell; los scripts se ejecutan con docker run ...
CMD ["bash"]
