import numpy as np
from PIL import Image

def extract_rgb_features(image_path):

    with Image.open(image_path) as img:
        imagen = np.array(img.convert("RGB"))

    # Separamos los tres canales de color
    rojo = imagen[:, :, 0]
    verde = imagen[:, :, 1]
    azul = imagen[:, :, 2]

    rojo_medio = rojo.mean()
    verde_medio = verde.mean()
    azul_medio = azul.mean()

    rojo_std = rojo.std()
    verde_std = verde.std()
    azul_std = azul.std()

    # Guardamos las características en un diccionario
    features = {
        "rojo_medio": float(rojo_medio),
        "verde_medio": float(verde_medio),
        "azul_medio": float(azul_medio),
        "rojo_std": float(rojo_std),
        "verde_std": float(verde_std),
        "azul_std": float(azul_std)
    }

    return features