import os
import cv2
import matplotlib.pyplot as plt

from preProcessing import minSize_image, image_resize
from preProcessing import create_text_mask, remove_text
from preProcessing import create_green_mask, remove_green_box
from preProcessing import detect_tissue
from preProcessing import create_valid_mask, apply_valid_mask


def main():

    width, height = minSize_image()

    test_folder = "tests"
    images = []

    # Carregar totes les fotografies
    for file in sorted(os.listdir(test_folder)):

        if file.lower().endswith((".jpg", ".jpeg", ".png")):

            path = os.path.join(test_folder, file)
            image = cv2.imread(path)

            if image is not None:
                images.append([file, image])
            else:
                print("Could not load:", path)

    number_images = len(images)

    if number_images == 0:
        print("No test images found")
        return

    # Crear una figura amb nou columnes
    figure, axes = plt.subplots(
        number_images, 9,
        figsize=(26, number_images * 2.8),
        squeeze=False
    )

    for i in range(number_images):

        file = images[i][0]
        image = images[i][1]

        print("\nProcessing:", file)

        # Detectar el camp de visió
        tissue_mask = detect_tissue(image)

        # Detectar i eliminar el text
        text_mask = create_text_mask(image)

        image_without_text = remove_text(
            image, text_mask
        )

        # Detectar i eliminar el rectangle verd
        green_mask = create_green_mask(image)

        image_without_green = remove_green_box(
            image_without_text, green_mask
        )

        # Combinar totes les màscares
        valid_mask = create_valid_mask(
            tissue_mask,
            text_mask,
            green_mask
        )

        # Conservar només els píxels originals vàlids
        image_valid = apply_valid_mask(
            image, valid_mask
        )

        # Redimensionar la imatge final
        image_resized = image_resize(
            image_valid, width, height
        )

        # Imatge original
        axes[i, 0].imshow(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        )
        axes[i, 0].set_title(file + " - Original")

        # Màscara del text
        axes[i, 1].imshow(
            text_mask, cmap="gray", vmin=0, vmax=255
        )
        axes[i, 1].set_title("Text mask")

        # Imatge sense text
        axes[i, 2].imshow(
            cv2.cvtColor(image_without_text, cv2.COLOR_BGR2RGB)
        )
        axes[i, 2].set_title("Without text")

        # Màscara del rectangle verd
        axes[i, 3].imshow(
            green_mask, cmap="gray", vmin=0, vmax=255
        )
        axes[i, 3].set_title("Green mask")

        # Imatge sense el rectangle verd
        axes[i, 4].imshow(
            cv2.cvtColor(image_without_green, cv2.COLOR_BGR2RGB)
        )
        axes[i, 4].set_title("Without green")

        # Màscara del camp de visió
        axes[i, 5].imshow(
            tissue_mask, cmap="gray", vmin=0, vmax=255
        )
        axes[i, 5].set_title("Tissue mask")

        # Màscara dels píxels vàlids
        axes[i, 6].imshow(
            valid_mask, cmap="gray", vmin=0, vmax=255
        )
        axes[i, 6].set_title("Valid mask")

        # Imatge amb els píxels originals vàlids
        axes[i, 7].imshow(
            cv2.cvtColor(image_valid, cv2.COLOR_BGR2RGB)
        )
        axes[i, 7].set_title("Valid image")

        # Imatge final redimensionada
        axes[i, 8].imshow(
            cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
        )
        axes[i, 8].set_title("Resized")

        # Amagar els eixos
        for column in range(9):
            axes[i, column].axis("off")

        # Comptar els píxels de cada màscara
        total_pixels = text_mask.size

        text_pixels = cv2.countNonZero(text_mask)
        green_pixels = cv2.countNonZero(green_mask)
        tissue_pixels = cv2.countNonZero(tissue_mask)
        valid_pixels = cv2.countNonZero(valid_mask)

        # Calcular els percentatges
        text_percentage = text_pixels / total_pixels * 100
        green_percentage = green_pixels / total_pixels * 100
        tissue_percentage = tissue_pixels / total_pixels * 100
        valid_percentage = valid_pixels / total_pixels * 100

        print("Text area:", round(text_percentage, 2), "%")
        print("Green area:", round(green_percentage, 2), "%")
        print("Tissue area:", round(tissue_percentage, 2), "%")
        print("Valid area:", round(valid_percentage, 2), "%")

    figure.suptitle("Kvasir - Preprocessing tests")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


if __name__ == "__main__":
    main()