
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog

def extract_hog_features(image_path):

    with Image.open(image_path) as img:
        gris = img.convert("L")

        gris = ImageOps.contain(
            gris, (128, 128),
            Image.Resampling.BILINEAR
        )

        gris = np.asarray(gris)

    # Completamos el tamaño sin deformar la imagen
    h, w = gris.shape
    gris = np.pad(
        gris,
        (
            ((128 - h) // 2, (129 - h) // 2),
            ((128 - w) // 2, (129 - w) // 2)
        ),
        mode="edge"
    )

    caracteristicas = hog(
        gris,
        orientations=9,
        pixels_per_cell=(32, 32),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    return {
        f"hog_{i}": float(v)
        for i, v in enumerate(caracteristicas)
    }
