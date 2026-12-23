import cv2
import numpy as np

def extract_sift_features_from_image(image):
    if image is None:
        raise ValueError("Invalid image")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    keypoints, descriptors = sift.detectAndCompute(gray, None)

    return descriptors

def extract_sift_features(image_path):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Image not found")

    return extract_sift_features_from_image(image)

def create_visual_vocabulary(descriptors, clusters=10):
    if descriptors is None or len(descriptors) < clusters:
        raise ValueError("Not enough SIFT descriptors")

    data = np.asarray(descriptors, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    cv2.setRNGSeed(42)
    _, _, centers = cv2.kmeans(
        data,
        clusters,
        None,
        criteria,
        10,
        cv2.KMEANS_PP_CENTERS
    )

    return centers

def compute_bovw_histogram(descriptors, centers):
    num_clusters = len(centers)
    hist = np.zeros(num_clusters, dtype=np.float32)
    if descriptors is None or len(descriptors) == 0:
        return hist

    desc = np.asarray(descriptors, dtype=np.float32)
    dists = np.linalg.norm(desc[:, None, :] - centers[None, :, :], axis=2)
    labels = np.argmin(dists, axis=1)
    for label in labels:
        hist[label] += 1.0

    norm = np.linalg.norm(hist)
    if norm > 0:
        hist /= norm
    return hist

if __name__ == "__main__":
    print("Bag of Visual Words Ready!")
