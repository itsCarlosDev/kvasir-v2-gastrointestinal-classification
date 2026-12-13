import numpy as np
from PIL import Image
from skimage.feature import local_binary_pattern

# Parámetros LBP
P = 8 # Número de vecinos
R = 1 # Radio de distancia

def extract_lbp_features(image_path):

    # Abrimos la imagen y la convertimos a escala de grises
    with Image.open(image_path) as img:
        gris = np.array(img.convert("L"))

    # Calculamos los patrones binarios locales
    lbp = local_binary_pattern(gris, P, R, method="uniform")

    # Calculamos el histograma de frecuencias de los patrones
    hist = np.bincount(lbp.astype(np.int64).ravel(), minlength=P+2).astype(float)

    # Normalizamos el histograma para obtener proporciones
    hist /= hist.sum()

    # Devolvemos las 10 características de textura
    return {f"lbp_{i}": float(v) for i, v in enumerate(hist)}