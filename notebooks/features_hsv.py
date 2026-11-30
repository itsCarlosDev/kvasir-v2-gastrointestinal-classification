import cv2
import numpy as np
from PIL import Image

def extract_hsv_features(image_path):

    # Abrimos la imagen igual que en HLS
    with Image.open(image_path) as img:
        rgb = np.array(img.convert("RGB"))

        # Convertimos RGB a HSV
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

        # Separamos los canales
        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]

        # Saturación y valor normalizados entre 0 y 1
        s_mean = s.mean() / 255
        s_std = s.std() / 255

        v_mean = v.mean() / 255
        v_std = v.std() / 255

        # El tono H es circular
        angulos = h.astype(float) * 2 * np.pi / 180

        h_sin_mean = np.sin(angulos).mean()
        h_cos_mean = np.cos(angulos).mean()

        h_concentration = np.sqrt(
            h_sin_mean ** 2 + h_cos_mean ** 2
        )

        return {
            "h_sin_mean": float(h_sin_mean),
            "h_cos_mean": float(h_cos_mean),
            "h_concentration": float(h_concentration),
            "s_mean": float(s_mean),
            "s_std": float(s_std),
            "v_mean": float(v_mean),
            "v_std": float(v_std)
        }