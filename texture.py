import cv2
import numpy as np

def extract_texture_features_from_image(image):
    if image is None:
        raise ValueError("Invalid image")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Calculate edge information
    edges = cv2.Laplacian(gray, cv2.CV_64F)

    # Extract texture histogram
    hist = cv2.calcHist(
        [gray], [0], None, [256], [0, 256]
    )

    cv2.normalize(hist, hist)

    features = np.concatenate([
        hist.flatten(),
        np.array([
            np.mean(edges),
            np.std(edges)
        ])
    ])

    return features

def extract_texture_features(image_path):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Image not found")

    return extract_texture_features_from_image(image)

if __name__ == "__main__":
    print("Texture Feature Extraction Ready!")
