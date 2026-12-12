import cv2
import numpy as np
import easyocr
import os

reader = easyocr.Reader(['en'], gpu=True, recognizer=True)


def minSize_image(data_path="data"):
    min_width = float("inf")
    min_height = float("inf")
    max_width = 0
    max_height = 0
    number_images = 0

    for root, dirs, files in os.walk(data_path):
        for file in files:
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                path = os.path.join(root, file)
                image = cv2.imread(path)

                if image is not None:
                    number_images += 1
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

    if number_images == 0:
        raise ValueError("No images found in: " + data_path)

    print("Images found:", number_images)
    print("Minimum width:", min_width)
    print("Minimum height:", min_height)
    print("Maximum width:", max_width)
    print("Maximum height:", max_height)

    return min_width, min_height


def image_resize(image, width, height):
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return image


def count_characters(text):
    count = 0

    for character in text:
        if character.isalnum():
            count += 1

    return count


# Comprovar la mida, la confiança i l'alineació dels textos.
def validate_text(candidate, candidates, width, height):
    x_min = candidate[0]
    x_max = candidate[1]
    y_min = candidate[2]
    y_max = candidate[3]
    text = candidate[4]
    confidence = candidate[5]

    text_width = x_max - x_min
    text_height = y_max - y_min

    # Descartar regions massa grans i caràcters aïllats.
    if text_height > height * 0.06:
        return False
    if text_width > width * 0.45:
        return False
    if count_characters(text) < 2:
        return False
    if confidence < 0.1:
        return False

    # Acceptar textos amb confiança alta.
    if confidence >= 0.85 and count_characters(text) >= 3:
        return True

    # Buscar altres textos propers de mida similar.
    for other in candidates:
        if other is candidate:
            continue
        if other[5] < 0.25:
            continue
        if count_characters(other[4]) < 2:
            continue

        other_x_min = other[0]
        other_x_max = other[1]
        other_y_min = other[2]
        other_y_max = other[3]
        other_height = other_y_max - other_y_min
        other_width = other_x_max - other_x_min

        if other_height > height * 0.06 or other_width > width * 0.45:
            continue
        if other_height > text_height * 2:
            continue
        if other_height < text_height * 0.5:
            continue

        distance_x = abs(x_min - other_x_min)
        distance_y = abs(y_min - other_y_min)

        separated_x = x_max <= other_x_min or other_x_max <= x_min
        separated_y = y_max <= other_y_min or other_y_max <= y_min

        # Alineació vertical.
        if separated_y:
            if distance_x < width * 0.035:
                if distance_y < height * 0.15:
                    return True

        # Alineació horitzontal.
        if separated_x:
            if distance_y < height * 0.015:
                if distance_x < width * 0.15:
                    return True

    return False


# Dividir la imatge en quatre seccions amb solapament.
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

    candidates = []
    detected_texts = []

    # Primer, obtenir tots els candidats amb EasyOCR.
    for region in regions:
        x_start = region[0]
        x_end = region[1]
        y_start = region[2]
        y_end = region[3]

        part = image[y_start:y_end, x_start:x_end]

        results = reader.readtext(
            part,
            min_size=3,
            mag_ratio=3,
            text_threshold=0.5
        )

        for result in results:
            box = result[0]
            text = result[1]
            confidence = result[2]

            points = np.array(box, dtype=np.int32)
            x, y, w, h = cv2.boundingRect(points)

            # Recuperar les coordenades respecte a la imatge original.
            x_min = max(x_start, x + x_start)
            x_max = min(x_end, x + w + x_start)
            y_min = max(y_start, y + y_start)
            y_max = min(y_end, y + h + y_start)

            if x_max > x_min and y_max > y_min:
                candidates.append([
                    x_min, x_max, y_min, y_max, text, confidence
                ])

    # Després, validar els candidats amb la informació de tota la imatge.
    for candidate in candidates:
        valid = validate_text(candidate, candidates, width, height)

        print("Text:", candidate[4],
              "Confidence:", round(candidate[5], 3),
              "Valid:", valid)

        if valid:
            detected_texts.append([
                candidate[0], candidate[1], candidate[2], candidate[3]
            ])

    return detected_texts

def create_green_mask(image):

    height = image.shape[0]
    width = image.shape[1]

    # Convertir la imatge a HSV
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Definir el rang de color verd turquesa
    lower_green = np.array([75, 100, 60])
    upper_green = np.array([95, 255, 255])

    # Detectar els píxels de color verd
    green_pixels = cv2.inRange(
        hsv_image, lower_green, upper_green
    )

    # Buscar les regions de color verd
    contours, hierarchy = cv2.findContours(
        green_pixels,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Crear una màscara buida
    mask = np.zeros((height, width), dtype=np.uint8)

    image_area = height * width

    for contour in contours:

        # Obtenir el rectangle de la regió
        x, y, w, h = cv2.boundingRect(contour)

        rectangle_area = w * h

        # Calcular la proporció respecte a la imatge
        area_proportion = rectangle_area / image_area

        # Descartar regions massa petites
        if area_proportion < 0.005:
            continue

        # Descartar regions massa grans
        if area_proportion > 0.20:
            continue

        # Obtenir els píxels del rectangle
        region = green_pixels[y:y+h, x:x+w]

        # Comptar els píxels verds
        green_count = cv2.countNonZero(region)

        # Calcular la proporció de píxels verds
        green_proportion = green_count / rectangle_area

        # Si el 75% és verd, marcar tot el rectangle
        if green_proportion >= 0.75:

            mask[y:y+h, x:x+w] = 255

    return mask

def remove_green_box(image, mask):

    # Copiar la imatge original
    result = image.copy()

    # Eliminar els píxels del rectangle verd
    result[mask == 255] = 0

    return result

# Primera aproximació al camp de visió. Encara no s'utilitza al test.
def detect_tissue(image):

    height = image.shape[0]
    width = image.shape[1]

    # Convertir la imatge a escala de grisos
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Separar les regions fosques de les clares
    _, binary_image = cv2.threshold(
        gray_image, 25, 255, cv2.THRESH_BINARY
    )

    # Buscar els contorns
    contours, hierarchy = cv2.findContours(
        binary_image,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    largest_contour = None
    largest_area = 0

    # Buscar el contorn més gran
    for contour in contours:

        area = cv2.contourArea(contour)

        if area > largest_area:

            largest_area = area
            largest_contour = contour

    # Crear una màscara buida
    mask = np.zeros((height, width), dtype=np.uint8)

    if largest_contour is not None:

        # Obtenir l'envolupant convexa del contorn
        hull = cv2.convexHull(largest_contour)

        # Omplir tota la regió
        cv2.drawContours(
            mask,
            [hull],
            -1,
            255,
            cv2.FILLED
        )

    return mask

def create_valid_mask(tissue_mask, text_mask, green_mask):

    # Copiar la màscara del camp de visió
    valid_mask = tissue_mask.copy()

    # Excloure els textos
    valid_mask[text_mask == 255] = 0

    # Excloure el rectangle verd
    valid_mask[green_mask == 255] = 0

    return valid_mask

def apply_valid_mask(image, valid_mask):

    result = image.copy()

    # Eliminar els píxels no vàlids
    result[valid_mask == 0] = 0

    return result

def remove_black_borders(image, tissue_mask, valid_mask):

    # Buscar els píxels del camp de visió
    points = cv2.findNonZero(tissue_mask)

    # Comprovar que existeix una regió vàlida
    if points is None:
        return image.copy(), valid_mask.copy()

    # Obtenir el rectangle del camp de visió
    x, y, w, h = cv2.boundingRect(points)

    # Retallar la imatge
    cropped_image = image[y:y+h, x:x+w]

    # Retallar també la màscara
    cropped_mask = valid_mask[y:y+h, x:x+w]

    return cropped_image, cropped_mask

# Crear la màscara sense modificar la imatge original.
def create_text_mask(image):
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

        # Acumular les deteccions de les regions solapades.
        previous_mask = mask[y_min:y_max, x_min:x_max]
        mask[y_min:y_max, x_min:x_max] = cv2.bitwise_or(
            previous_mask, white_pixels
        )

    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)

    return mask


# Reconstruir només els píxels marcats a la màscara.
def remove_text(image, mask=None):
    if mask is None:
        mask = create_text_mask(image)

    if cv2.countNonZero(mask) == 0:
        return image.copy()

    image = cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)
    return image
