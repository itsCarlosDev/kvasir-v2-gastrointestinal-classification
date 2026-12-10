import cv2
import numpy as np
import easyocr
import matplotlib.pyplot as plt
import os

reader = easyocr.Reader(['en'], gpu=True, recognizer=False)

def minSize_image():
    min_width = float("inf")
    min_height = float("inf")

    max_width = 0
    max_height = 0

    for root, dirs, files in os.walk("data"):

        for file in files:

            if file.endswith(".jpg"):

                path = os.path.join(root, file)

                image = cv2.imread(path)

                if image is not None:

                    height = image.shape[0]
                    width = image.shape[1]

                    if width < min_width:
                        min_width = width

                    if height < min_height:
                        min_height = height

                    if width > max_width:
                        max_width = width

                    if height > max_height:
                        max_height = height

    print("Minimum width:", min_width)
    print("Minimum height:", min_height)

    print("Maximum width:", max_width)
    print("Maximum height:", max_height)
    
    return min_width, min_height

def image_resize(image, width, height):
    
    image = cv2.resize(image, (width, height))

    return image

def remove_text(image):

    horizontal_list, free_list = reader.detect(
        image,
        min_size=5,
        mag_ratio=2,
        text_threshold=0.5
    )

    height = image.shape[0]
    width = image.shape[1]

    mask = np.zeros((height, width), dtype=np.uint8)

    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    for text in horizontal_list[0]:

        x_min = text[0]
        x_max = text[1]
        y_min = text[2]
        y_max = text[3]

        region = gray_image[y_min:y_max, x_min:x_max]

        _, white_pixels = cv2.threshold(
            region, 180, 255, cv2.THRESH_BINARY
        )

        mask[y_min:y_max, x_min:x_max] = white_pixels

    # Ampliar los bordes de las letras
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)

    plt.imshow(mask, cmap="gray")
    plt.title("Text mask")
    plt.show()

    # Reconstruir la imagen
    image = cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)

    return image