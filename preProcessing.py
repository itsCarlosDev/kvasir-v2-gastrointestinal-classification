import cv2
import numpy as np
import easyocr
import matplotlib.pyplot as plt
import os

reader = easyocr.Reader(['en'], gpu=True, recognizer=True)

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

def validate_text(candidate, candidates, width, height):

    x_min = candidate[0]
    x_max = candidate[1]
    y_min = candidate[2]
    y_max = candidate[3]
    text = candidate[4]
    confidence = candidate[5]

    if len(text) < 2:
        return False

    if confidence >= 0.7:
        return True

    if confidence < 0.1:
        return False

    for other in candidates:

        if other is candidate:
            continue

        if other[5] < 0.1 or len(other[4]) < 2:
            continue

        other_x_min = other[0]
        other_x_max = other[1]
        other_y_min = other[2]
        other_y_max = other[3]

        distance_x = abs(x_min - other_x_min)
        distance_y = abs(y_min - other_y_min)

        # Comprovar si els textos estan separats
        separated_x = x_max <= other_x_min or other_x_max <= x_min
        separated_y = y_max <= other_y_min or other_y_max <= y_min

        # Alineació vertical
        if separated_y:
            if distance_x < width * 0.035:
                if distance_y < height * 0.15:
                    return True

        # Alineació horitzontal
        if separated_x:
            if distance_y < height * 0.015:
                if distance_x < width * 0.15:
                    return True

    return False

# dividir el text en 4 seccions per aconseguir que EasyOCR sigui mes precis i OpenCV elimini el text
def detect_text(image):

    height = image.shape[0]
    width = image.shape[1]

    middle_x = width // 2
    middle_y = height // 2

    overlap_x = int(width * 0.1)
    overlap_y = int(height * 0.1)

    regions = [
        [0, middle_x + overlap_x, 0, middle_y + overlap_y],
        [middle_x - overlap_x, width, 0, middle_y + overlap_y],
        [0, middle_x + overlap_x, middle_y - overlap_y, height],
        [middle_x - overlap_x, width, middle_y - overlap_y, height]
    ]

    detected_texts = []

    for region in regions:

        x_start = region[0]
        x_end = region[1]
        y_start = region[2]
        y_end = region[3]

        part = image[y_start:y_end, x_start:x_end]

        # Ampliar temporalment la imatge
        part_resized = cv2.resize(
            part, None,
            fx=2,
            fy=2,
            interpolation=cv2.INTER_CUBIC
        )

        results = reader.readtext(
            part_resized,
            min_size=6,
            mag_ratio=1.5,
            text_threshold=0.5
        )

        for result in results:

            box = result[0]
            text = result[1]
            confidence = result[2]

            print("Text:", text, "Confidence:", confidence)

            if confidence >= 0.7:

                points = np.array(box, dtype=np.int32)

                x, y, w, h = cv2.boundingRect(points)

                # Recuperar les coordenades originals
                x_min = max(0, x // 2 + x_start)
                x_max = min(width, (x + w + 1) // 2 + x_start)

                y_min = max(0, y // 2 + y_start)
                y_max = min(height, (y + h + 1) // 2 + y_start)

                if x_max > x_min and y_max > y_min:

                    detected_texts.append(
                        [x_min, x_max, y_min, y_max]
                    )

    return detected_texts

def detect_tissue(image):

    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, mask = cv2.threshold(
        gray_image, 25, 255, cv2.THRESH_BINARY
    )

    plt.imshow(mask, cmap="gray")
    plt.title("Tissue mask")
    plt.show()

    return mask

def remove_text(image):

    detected_texts = detect_text(image)

    height = image.shape[0]
    width = image.shape[1]

    mask = np.zeros((height, width), dtype=np.uint8)

    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    for text in detected_texts:

        x_min = text[0]
        x_max = text[1]
        y_min = text[2]
        y_max = text[3]

        region = gray_image[y_min:y_max, x_min:x_max]

        _, white_pixels = cv2.threshold(
            region, 150, 255, cv2.THRESH_BINARY
        )

        mask[y_min:y_max, x_min:x_max] = white_pixels

    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)

    plt.imshow(mask, cmap="gray")
    plt.title("Text mask")
    plt.show()

    image = cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)

    return image