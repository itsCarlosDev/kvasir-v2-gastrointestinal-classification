import cv2
import numpy as np
import easyocr
from easyocr.utils import reformat_input
import os

# Mantenir el reconeixement original per defecte.
OCR_BATCH_SIZE = 1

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

# PARA QUITAR LOS CUADRADOS EN HORIZONTAL DE LA FIGURA [0]
def create_square_mask(image):
    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)

    # Normalitzar només la còpia utilitzada per detectar els símbols.
    detection_width = 456
    detection_height = max(1, round(height * detection_width / width))
    small = cv2.resize(
        image, (detection_width, detection_height),
        interpolation=cv2.INTER_AREA
    )

    # El mínim dels canals ajuda a separar el blanc del teixit acolorit.
    minimum = np.min(small, axis=2).astype(np.float32)

    # Limitar la cerca a la zona on apareixen els indicadors.
    y_start = int(detection_height * 0.25)
    y_end = int(detection_height * 0.70)
    x_end = int(detection_width * 0.30)
    region = minimum[y_start:y_end, :x_end]

    best_score = 0.55
    best_match = None

    # Cercar el patró amb diferents mides de quadrat.
    for size in range(3, 13):
        template = create_square_template(size)

        if template.shape[0] > region.shape[0]:
            continue
        if template.shape[1] > region.shape[1]:
            continue

        scores = cv2.matchTemplate(
            region, template, cv2.TM_CCOEFF_NORMED
        )

        # Calcular les posicions relatives dels quadrats
        x_positions = (
            np.arange(scores.shape[1]) + round(0.5 * size)
        ) / detection_width

        y_positions = (
            np.arange(scores.shape[0]) + y_start + 1.5 * size
        ) / detection_height

        # Comprovar la posició horitzontal
        valid_x = (
            (x_positions >= 0.04) &
            (x_positions <= 0.11)
        )

        # Comprovar la posició vertical
        valid_y = (
            ((y_positions >= 0.30) & (y_positions <= 0.36)) |
            ((y_positions >= 0.57) & (y_positions <= 0.64))
        )

        # Descartar les posicions incorrectes
        scores[:, ~valid_x] = -1
        scores[~valid_y, :] = -1

        # Buscar la millor coincidència
        _, score, _, position = cv2.minMaxLoc(scores)
        if score >= best_score:
            best_score = score
            best_match = (position, size)

    if best_match is None:
        return mask

    # Marcar la fila completa, inclòs l'espai de la barra.
    (x, y), size = best_match
    y += y_start

    x_min = x + int(round(0.5 * size))
    x_max = x + int(round(8.2 * size)) + size
    y_min = y + size
    y_max = y + 2 * size

    # Tornar a les coordenades de la imatge original.
    scale_x = width / detection_width
    scale_y = height / detection_height

    x_min = max(0, int(np.floor(x_min * scale_x)))
    x_max = min(width, int(np.ceil(x_max * scale_x)))
    y_min = max(0, int(np.floor(y_min * scale_y)))
    y_max = min(height, int(np.ceil(y_max * scale_y)))

    mask[y_min:y_max, x_min:x_max] = 255
    return mask


def mask_resize(mask, width, height):

    # Redimensionar la màscara sense crear valors intermedis
    resized_mask = cv2.resize(
        mask,
        (width, height),
        interpolation=cv2.INTER_NEAREST
    )

    return resized_mask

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
    
    # APARTADO PARA PODER DETECTAR LOS TEXTOS QUE 
    # Normalitzar el text detectat
    clean_text = ""

    for character in text.lower():
        if character.isalnum():
            clean_text += character

    # Acceptar textos coneguts a la zona esquerra
    if x_max < width * 0.30 and confidence >= 0.70:

        if clean_text in ["cryut6", "comment"]:
            return True

        if clean_text == "01" and "/" in text:
            return True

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
def detect_text_and_boxes(image):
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
    detected_boxes = []

    # Primer, obtenir tots els candidats amb EasyOCR.
    for region in regions:
        x_start = region[0]
        x_end = region[1]
        y_start = region[2]
        y_end = region[3]

        part = image[y_start:y_end, x_start:x_end]

        # Una sola detecció per quadrat, compartida amb el reconeixement.
        color, gray = reformat_input(part)
        horizontal, free = reader.detect(
            color, min_size=3, mag_ratio=3,
            text_threshold=0.5, reformat=False
        )
        horizontal, free = horizontal[0], free[0]

        # Recuperar també les caixes sense reconeixement.
        local_boxes = list(horizontal)
        for polygon in free:
            x, y, w, h = cv2.boundingRect(np.asarray(polygon, dtype=np.float32))
            local_boxes.append([x, x + w, y, y + h])

        for x1, x2, y1, y2 in local_boxes:
            x1 = max(x_start, x_start + int(np.floor(x1)))
            x2 = min(x_end, x_start + int(np.ceil(x2)))
            y1 = max(y_start, y_start + int(np.floor(y1)))
            y2 = min(y_end, y_start + int(np.ceil(y2)))
            if x2 > x1 and y2 > y1:
                detected_boxes.append([x1, x2, y1, y2])

        results = reader.recognize(
            gray, horizontal, free,
            batch_size=OCR_BATCH_SIZE, reformat=False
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

        if valid:
            detected_texts.append([
                candidate[0], candidate[1], candidate[2], candidate[3]
            ])

    return detected_texts, detected_boxes


def detect_text(image):
    return detect_text_and_boxes(image)[0]

def create_green_mask(image):
    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)

    # El ScopeGuide apareix a la zona inferior esquerra.
    y_start = int(height * 0.55)
    x_end = int(width * 0.43)
    region = image[y_start:, :x_end]

    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (80, 170, 100), (88, 255, 255))

    # Buscar regions connectades de color turquesa.
    number, labels, stats, centers = cv2.connectedComponentsWithStats(
        green, connectivity=8
    )

    for i in range(1, number):
        x, y, w, h, area = stats[i]

        # Comprovar les dimensions del rectangle.
        if not (width * 0.15 <= w <= width * 0.40):
            continue
        if not (height * 0.13 <= h <= height * 0.40):
            continue

        proportion = (w * h) / (width * height)
        if not (0.035 <= proportion <= 0.15):
            continue

        # La major part del rectangle ha de ser turquesa.
        if area / (w * h) < 0.70:
            continue

        y = y + y_start
        mask[y:y+h, x:x+w] = 255
        
    # Ampliar la màscara per eliminar les vores del rectangle
    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)

    return mask

def create_square_template(size):
    # Crear un patró sintètic de tres quadrats, espai i tres quadrats.
    height = 3 * size
    width = int(round(9.7 * size))
    template = np.zeros((height, width), dtype=np.float32)

    positions = [0, 1.4, 2.8, 4.9, 6.3, 7.7]

    for position in positions:
        x = int(round((position + 0.5) * size))
        template[size:2*size, x:x+size] = 1

    return template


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

    height, width = image.shape[:2]

    # Reutilitzar una sola detecció per obtenir les dues llistes de caixes.
    old_boxes, detected_boxes = detect_text_and_boxes(image)

    new_boxes = []

    # Validar la posició i la mida dels textos
    for box in detected_boxes:

        if validate_box(box, width, height):
            new_boxes.append(box)

    # Detectar els quadrats blancs
    square_mask = create_square_mask(image)

    # Crear les dues màscares
    old_mask = mask_from_boxes(
        image, old_boxes, square_mask
    )

    new_mask = mask_from_boxes(
        image, new_boxes, square_mask
    )

    # Acceptar les noves regions amb suport local
    mask = supported_text_mask(old_mask, new_mask)

    return mask

# Reconstruir només els píxels marcats a la màscara.
def remove_text(image, mask=None):
    if mask is None:
        mask = create_text_mask(image)

    if cv2.countNonZero(mask) == 0:
        return image.copy()

    image = cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)
    return image

def preprocess_image(image, width, height):

    # Detectar el camp de visió
    tissue_mask = detect_tissue(image)

    # Detectar els textos
    text_mask = create_text_mask(image)

    # Detectar el rectangle verd
    green_mask = create_green_mask(image)

    # Combinar totes les màscares
    valid_mask = create_valid_mask(
        tissue_mask,
        text_mask,
        green_mask
    )

    # Reconstruir els píxels del text
    image_without_text = remove_text(
        image, text_mask
    )

    # Eliminar el rectangle verd
    image_without_green = remove_green_box(
        image_without_text, green_mask
    )

    # Redimensionar la imatge
    resized_image = image_resize(
        image_without_green, width, height
    )

    # Redimensionar la màscara
    resized_mask = mask_resize(
        valid_mask, width, height
    )

    return resized_image, resized_mask

def detect_text_boxes(image):
    """Detectar caixes sense intentar llegir-ne el contingut."""
    height, width = image.shape[:2]
    mx, my = width // 2, height // 2
    ox, oy = int(width * 0.1), int(height * 0.1)
    regions = [(0, mx + ox, 0, my + oy), (mx - ox, width, 0, my + oy),
               (0, mx + ox, my - oy, height), (mx - ox, width, my - oy, height)]
    boxes = []
    for xs, xe, ys, ye in regions:
        part = image[ys:ye, xs:xe]
        horizontal, free = reader.detect(
            part, min_size=3, mag_ratio=3, text_threshold=0.5
        )
        local_boxes = list(horizontal[0])
        for polygon in free[0]:
            x, y, w, h = cv2.boundingRect(np.asarray(polygon, dtype=np.float32))
            local_boxes.append([x, x + w, y, y + h])

        for x1, x2, y1, y2 in local_boxes:
            x1 = max(xs, xs + int(np.floor(x1)))
            x2 = min(xe, xs + int(np.ceil(x2)))
            y1 = max(ys, ys + int(np.floor(y1)))
            y2 = min(ye, ys + int(np.ceil(y2)))
            if x2 > x1 and y2 > y1:
                boxes.append([x1, x2, y1, y2])
    return boxes


def validate_box(box, width, height):
    """Hipòtesi experimental: text petit situat a la perifèria."""
    x1, x2, y1, y2 = box
    if x2 - x1 > width * 0.45 or y2 - y1 > height * 0.06:
        return False
    # No acceptar automàticament caixes del centre de la imatge.
    return (x2 <= width * 0.30 or x1 >= width * 0.70
            or y2 <= height * 0.15 or y1 >= height * 0.85)


def mask_from_boxes(image, boxes, square_mask):
    """Mateix llindar i dilatació que el preprocessament actual."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.zeros(gray.shape, dtype=np.uint8)
    for x1, x2, y1, y2 in boxes:
        _, pixels = cv2.threshold(gray[y1:y2, x1:x2], 150, 255, cv2.THRESH_BINARY)
        mask[y1:y2, x1:x2] = cv2.bitwise_or(mask[y1:y2, x1:x2], pixels)
    mask = cv2.bitwise_or(mask, square_mask)
    return cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)


def supported_text_mask(old_mask, new_mask):
    """Conservar A i afegir només regions de B amb suport proper d'A."""
    height, width = old_mask.shape

    # Crear una zona de suport al voltant del text ja acceptat.
    kernel_width = max(1, round(width * 0.06)) | 1
    kernel_height = max(1, round(height * 0.20)) | 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (kernel_width, kernel_height)
    )
    support = cv2.dilate(old_mask, kernel)

    # Separar les regions de la nova màscara.
    number, labels, stats, centers = cv2.connectedComponentsWithStats(new_mask)
    result = old_mask.copy()

    for i in range(1, number):
        x, y, w, h, area = stats[i]
        component = labels[y:y+h, x:x+w] == i
        support_region = support[y:y+h, x:x+w] > 0
        overlap = np.count_nonzero(component & support_region)

        # Acceptar la regió si almenys la meitat té suport.
        if overlap >= area * 0.50:
            region = result[y:y+h, x:x+w]
            region[component] = 255

    return result