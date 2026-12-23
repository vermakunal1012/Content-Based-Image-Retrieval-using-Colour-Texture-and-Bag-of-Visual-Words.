import cv2
import numpy as np

def extract_color_histogram_from_image(image):
    if image is None:
        raise ValueError("Invalid image")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist(
        [hsv], [0, 1], None,
        [50, 60], [0, 180, 0, 256]
    )
    cv2.normalize(hist, hist)
    return hist.flatten()

def extract_color_histogram(image_path):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Image not found")

    return extract_color_histogram_from_image(image)

if __name__ == "__main__":
    print("Color Feature Extraction Ready!")
