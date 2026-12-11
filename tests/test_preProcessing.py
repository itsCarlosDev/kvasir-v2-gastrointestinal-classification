import cv2
import matplotlib.pyplot as plt

from preProcessing import image_resize, remove_text, minSize_image

width, height = minSize_image()

for i in range(1, 6):

    path = "tests/imagen" + str(i) + ".jpg"

    image = cv2.imread(path)

    if image is not None:

        image_without_text = remove_text(image)

        image_resized = image_resize(
            image_without_text, width, height
        )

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