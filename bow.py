import cv2
import numpy as np
from sklearn.cluster import KMeans

def extract_sift_features(image_path):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Image not found")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    keypoints, descriptors = sift.detectAndCompute(gray, None)

    return descriptors

def create_visual_vocabulary(descriptors, clusters=10):
    if descriptors is None or len(descriptors) < clusters:
        raise ValueError("Not enough SIFT descriptors")

    kmeans = KMeans(
        n_clusters=clusters,
        random_state=42,
        n_init=10
    )

    kmeans.fit(descriptors)

    return kmeans

print("Bag of Visual Words Ready!")
