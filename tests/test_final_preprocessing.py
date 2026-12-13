import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from preProcessing import preprocess_image


def main():

    width = 576
    height = 576

    test_folder = "tests"
    images = []

    # Carregar totes les fotografies
    for file in sorted(os.listdir(test_folder)):

        if file.lower().endswith((".jpg", ".jpeg", ".png")):

            path = os.path.join(test_folder, file)
            image = cv2.imread(path)

            if image is not None:
                images.append([file, image])

    number_images = len(images)

    if number_images == 0:
        print("No test images found")
        return

    # Crear una figura amb tres columnes
    figure, axes = plt.subplots(
        number_images, 3,
        figsize=(12, number_images * 3),
        squeeze=False
    )

    for i in range(number_images):

        file = images[i][0]
        image = images[i][1]

        print("\nProcessing:", file)

        # Aplicar tot el preprocessament
        processed_image, valid_mask = preprocess_image(
            image, width, height
        )

        # Imatge original
        axes[i, 0].imshow(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        )
        axes[i, 0].set_title(file + " - Original")

        # Imatge preprocessada
        axes[i, 1].imshow(
            cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)
        )
        axes[i, 1].set_title("Processed image")

        # Màscara dels píxels vàlids
        axes[i, 2].imshow(
            valid_mask, cmap="gray", vmin=0, vmax=255
        )
        axes[i, 2].set_title("Valid mask")

        # Amagar els eixos
        for column in range(3):
            axes[i, column].axis("off")

        # Comprovar les dimensions
        assert processed_image.shape == (height, width, 3)
        assert valid_mask.shape == (height, width)

        # Comprovar els valors de la màscara
        assert np.all(
            (valid_mask == 0) | (valid_mask == 255)
        )

        # Comprovar que hi ha píxels vàlids
        valid_pixels = cv2.countNonZero(valid_mask)
        assert valid_pixels > 0

        # Calcular el percentatge de píxels vàlids
        valid_percentage = valid_pixels / valid_mask.size * 100

        print("Original shape:", image.shape)
        print("Processed shape:", processed_image.shape)
        print("Mask shape:", valid_mask.shape)
        print("Valid area:", round(valid_percentage, 2), "%")

    figure.suptitle("Kvasir - Final preprocessing")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


if __name__ == "__main__":
    main()