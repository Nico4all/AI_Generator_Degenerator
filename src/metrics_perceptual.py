"""
Métricas perceptuales: FID y distancia perceptual VGG.

Este módulo implementa dos métricas que complementan las clásicas PSNR/SSIM/MAE
con evaluaciones basadas en redes preentrenadas, mejor correlacionadas con
juicios perceptuales humanos.

FID (Fréchet Inception Distance) — Heusel et al., NeurIPS 2017
    Estándar de facto en literatura de modelos generativos. Mide la distancia
    entre las distribuciones de features de InceptionV3 (pool layer, 2048-dim)
    extraídas sobre las imágenes reales y generadas. Valores más bajos indican
    mayor similitud entre las distribuciones. Para Pix2Pix los valores típicos
    están en el rango 50–200.

Distancia perceptual VGG (variante de LPIPS)
    Métrica perceptual basada en features de VGG16 preentrenada en ImageNet.
    El LPIPS original (Zhang et al., 2018) usa pesos lineales calibrados con
    juicios humanos sobre AlexNet, pero su implementación oficial es solo
    PyTorch. Esta versión TF reproduce los principios fundamentales del LPIPS
    (normalización L2 por canal, promedio multi-capa) pero sin la calibración
    learned. Valores más bajos indican mayor similitud perceptual. Rango
    típico [0, 1].

    Referencia: Zhang et al., "The Unreasonable Effectiveness of Deep Features
    as a Perceptual Metric," CVPR 2018.

Implementación sin scipy: el FID requiere calcular tr(sqrt(C1 @ C2)) sobre
las matrices de covarianza. En lugar de usar scipy.linalg.sqrtm, calculamos
la traza directamente mediante eigendecomposition del producto simétrico
C1^(1/2) C2 C1^(1/2), aprovechando que para matrices PSD:
    tr(sqrt(C1 @ C2)) = sum(sqrt(eigenvalues(C1^(1/2) C2 C1^(1/2))))
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf


# =============================================================================
# FID
# =============================================================================
class FIDCalculator:
    """Calcula Fréchet Inception Distance usando InceptionV3 preentrenado."""

    def __init__(self):
        # InceptionV3 sin top, con global average pooling: output 2048-dim
        self.model = tf.keras.applications.InceptionV3(
            include_top=False,
            pooling="avg",
            input_shape=(299, 299, 3),
            weights="imagenet",
        )
        self.model.trainable = False

    def _preprocess(self, images_minus1_to_1: tf.Tensor) -> tf.Tensor:
        """Prepara imágenes en [-1, 1] para InceptionV3."""
        # [-1, 1] -> [0, 255]
        imgs_0_255 = (images_minus1_to_1 + 1.0) * 127.5
        # Resize a 299x299 (input nativo de InceptionV3)
        imgs_resized = tf.image.resize(imgs_0_255, [299, 299], method="bilinear")
        # preprocess_input vuelve a llevar a [-1, 1] internamente
        return tf.keras.applications.inception_v3.preprocess_input(imgs_resized)

    def extract_features(self, images: np.ndarray, batch_size: int = 8) -> np.ndarray:
        """Extrae features 2048-dim de un conjunto de imágenes."""
        features_list = []
        n = len(images)
        for i in range(0, n, batch_size):
            batch = tf.constant(images[i:i + batch_size], dtype=tf.float32)
            batch_processed = self._preprocess(batch)
            features = self.model(batch_processed, training=False)
            features_list.append(features.numpy())
        return np.concatenate(features_list, axis=0)

    @staticmethod
    def compute_statistics(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Media y covarianza de un conjunto de features."""
        mu = np.mean(features, axis=0)
        sigma = np.cov(features, rowvar=False)
        return mu, sigma

    @staticmethod
    def _trace_sqrt_matrix_product(sigma1: np.ndarray, sigma2: np.ndarray,
                                   eps: float = 1e-6) -> float:
        """
        Calcula tr(sqrt(sigma1 @ sigma2)) sin scipy.

        Identidad usada: para matrices PSD, los autovalores de
        sigma1^(1/2) @ sigma2 @ sigma1^(1/2) coinciden con los de sigma1@sigma2,
        y como esa matriz simétrica es PSD, sqrt es bien definido.
        """
        # Regularización
        sigma1 = sigma1 + np.eye(sigma1.shape[0]) * eps
        sigma2 = sigma2 + np.eye(sigma2.shape[0]) * eps

        # sigma1^(1/2) vía eigendecomposition (sigma1 es PSD simétrica)
        eig_s1, V_s1 = np.linalg.eigh(sigma1)
        eig_s1 = np.maximum(eig_s1, 0.0)
        sigma1_sqrt = (V_s1 * np.sqrt(eig_s1)) @ V_s1.T

        # M = sigma1^(1/2) @ sigma2 @ sigma1^(1/2) (PSD simétrica)
        M = sigma1_sqrt @ sigma2 @ sigma1_sqrt
        # Forzar simetría numérica
        M = (M + M.T) / 2.0

        # tr(sqrt(M)) = sum(sqrt(eigenvalues(M)))
        eig_M = np.linalg.eigvalsh(M)
        eig_M = np.maximum(eig_M, 0.0)
        return float(np.sum(np.sqrt(eig_M)))

    def compute_fid_from_statistics(self, mu1, sigma1, mu2, sigma2) -> float:
        """FID = ||mu1-mu2||² + tr(sigma1) + tr(sigma2) - 2 tr(sqrt(sigma1 sigma2))."""
        diff = mu1 - mu2
        trace_term = self._trace_sqrt_matrix_product(sigma1, sigma2)
        fid = diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2 * trace_term
        return float(fid)

    def compute(self, real_images: np.ndarray, gen_images: np.ndarray) -> float:
        """FID entre dos sets de imágenes en formato (N, H, W, 3) en [-1, 1]."""
        feat_real = self.extract_features(real_images)
        feat_gen = self.extract_features(gen_images)
        mu_r, sig_r = self.compute_statistics(feat_real)
        mu_g, sig_g = self.compute_statistics(feat_gen)
        return self.compute_fid_from_statistics(mu_r, sig_r, mu_g, sig_g)


# =============================================================================
# VGG PERCEPTUAL DISTANCE (variante de LPIPS)
# =============================================================================
class VGGPerceptualDistance:
    """
    Distancia perceptual basada en VGG16 preentrenada (variante de LPIPS).

    Para cada par (real, generada):
        1. Pasa ambas por VGG16 preentrenada.
        2. Extrae features de 5 capas convolucionales clave.
        3. Normaliza features L2 por canal.
        4. Calcula distancia L2 cuadrada entre features normalizadas.
        5. Promedia sobre todas las capas.
    """

    LAYER_NAMES = [
        "block1_conv2",  # features de bajo nivel: bordes, colores
        "block2_conv2",  # texturas finas
        "block3_conv3",  # patrones medios
        "block4_conv3",  # estructura semántica baja
        "block5_conv3",  # estructura semántica alta
    ]

    def __init__(self):
        base = tf.keras.applications.VGG16(
            weights="imagenet",
            include_top=False,
            input_shape=(224, 224, 3),
        )
        base.trainable = False
        outputs = [base.get_layer(name).output for name in self.LAYER_NAMES]
        self.model = tf.keras.Model(inputs=base.input, outputs=outputs)
        self.model.trainable = False

    @staticmethod
    def _preprocess(images_minus1_to_1: tf.Tensor) -> tf.Tensor:
        """Prepara imágenes en [-1, 1] para VGG16."""
        imgs_0_255 = (images_minus1_to_1 + 1.0) * 127.5
        imgs_resized = tf.image.resize(imgs_0_255, [224, 224], method="bilinear")
        return tf.keras.applications.vgg16.preprocess_input(imgs_resized)

    @staticmethod
    def _normalize_features(feat: tf.Tensor) -> tf.Tensor:
        """Normalización L2 por canal (como en LPIPS)."""
        norm = tf.sqrt(tf.reduce_sum(feat ** 2, axis=-1, keepdims=True) + 1e-10)
        return feat / norm

    def _distance_pair(self, real_feats, gen_feats) -> float:
        """Promedia distancias L2 normalizadas sobre todas las capas."""
        layer_distances = []
        for f_r, f_g in zip(real_feats, gen_feats):
            f_r_n = self._normalize_features(f_r)
            f_g_n = self._normalize_features(f_g)
            diff_sq = (f_r_n - f_g_n) ** 2
            d = tf.reduce_mean(diff_sq)
            layer_distances.append(float(d.numpy()))
        return float(np.mean(layer_distances))

    def compute_batch(self, real_images: np.ndarray, gen_images: np.ndarray,
                      batch_size: int = 8) -> tuple[float, float]:
        """
        Distancia perceptual promedio sobre N pares.

        Devuelve (media, desviación estándar).
        """
        n = len(real_images)
        distances = []
        for i in range(0, n, batch_size):
            real_batch = tf.constant(real_images[i:i + batch_size], dtype=tf.float32)
            gen_batch = tf.constant(gen_images[i:i + batch_size], dtype=tf.float32)
            real_processed = self._preprocess(real_batch)
            gen_processed = self._preprocess(gen_batch)
            real_feats = self.model(real_processed, training=False)
            gen_feats = self.model(gen_processed, training=False)

            # Procesar imagen por imagen para tener distancia por par
            actual_batch_size = real_batch.shape[0]
            for k in range(actual_batch_size):
                feats_r_k = [f[k:k + 1] for f in real_feats]
                feats_g_k = [f[k:k + 1] for f in gen_feats]
                d = self._distance_pair(feats_r_k, feats_g_k)
                distances.append(d)

        return float(np.mean(distances)), float(np.std(distances))