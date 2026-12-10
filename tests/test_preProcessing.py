print("Starting test...")

import cv2
import matplotlib.pyplot as plt
from preProcessing import minSize_image, image_resize, remove_text
import os
import cv2

print("Imports completed")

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

image = cv2.imread("tests/imagen1.jpg")

if image is None:
    print("Error: image not found")
    exit()

print("Image loaded")

image_without_text = remove_text(image)

print("Text removed")

width, height = minSize_image()
image_resized = image_resize(image_without_text, width, height)

print("Image resized")

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original")

plt.subplot(1, 3, 2)
plt.imshow(cv2.cvtColor(image_without_text, cv2.COLOR_BGR2RGB))
plt.title("Without text")

plt.subplot(1, 3, 3)
plt.imshow(cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB))
plt.title("Resized")

plt.show()