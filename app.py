import os
import cv2
import numpy as np
import streamlit as st

from colour import extract_color_histogram_from_image
from texture import extract_texture_features_from_image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_PATH = os.path.join(BASE_DIR, "dataset", "training_set")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

st.set_page_config(page_title="CBIR Image Retrieval")

st.title("Content-Based Image Retrieval")
st.subheader("Colour, Texture and Bag of Visual Words")

st.write("Upload an image to find similar images.")

uploaded_file = st.file_uploader(
    "Upload Query Image",
    type=["jpg", "jpeg", "png"]
)

def compare_features(color1, texture1, color2, texture2):
    color_score = float(
        cv2.compareHist(
            color1.astype(np.float32),
            color2.astype(np.float32),
            cv2.HISTCMP_CORREL
        )
    )
    color_score = max(0.0, color_score)

    hist1 = texture1[:256].astype(np.float32)
    hist2 = texture2[:256].astype(np.float32)
    hist_score = float(
        cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
    )
    hist_score = max(0.0, hist_score)

    edge_std1 = float(texture1[257])
    edge_std2 = float(texture2[257])
    edge_score = 1.0 / (
        1.0 + abs(edge_std1 - edge_std2) / (edge_std1 + edge_std2 + 1e-6)
    )

    texture_score = 0.7 * hist_score + 0.3 * edge_score
    return color_score, texture_score

@st.cache_data(show_spinner="Indexing dataset images...")
def build_dataset_index(dataset_path):
    index = []

    for root, _, files in os.walk(dataset_path):
        for filename in sorted(files):
            if not filename.lower().endswith(IMAGE_EXTENSIONS):
                continue

            path = os.path.join(root, filename)
            image = cv2.imread(path)
            if image is None:
                continue

            rel_name = os.path.relpath(path, dataset_path).replace("\\", "/")
            color_feat = extract_color_histogram_from_image(image)
            texture_feat = extract_texture_features_from_image(image)
            index.append((rel_name, path, color_feat, texture_feat))

    return index

if uploaded_file is not None:
    query_bytes = np.asarray(
        bytearray(uploaded_file.read()), dtype=np.uint8
    )
    query_image = cv2.imdecode(
        query_bytes, cv2.IMREAD_COLOR
    )

    if query_image is not None:
        st.image(
            cv2.cvtColor(query_image, cv2.COLOR_BGR2RGB),
            caption="Uploaded Image"
        )

        if os.path.isdir(DEFAULT_DATASET_PATH):
            dataset_index = build_dataset_index(DEFAULT_DATASET_PATH)

            if not dataset_index:
                st.warning("No valid images found in dataset/training_set.")
            else:
                query_color = extract_color_histogram_from_image(query_image)
                query_texture = extract_texture_features_from_image(query_image)

                results = []
                for rel_name, path, color_feat, texture_feat in dataset_index:
                    color_score, texture_score = compare_features(
                        query_color, query_texture, color_feat, texture_feat
                    )
                    score = 0.6 * color_score + 0.4 * texture_score
                    results.append((rel_name, path, score, color_score, texture_score))

                results.sort(key=lambda x: x[2], reverse=True)

                st.subheader(f"Similar Images (searched {len(dataset_index)} images)")

                for rel_name, path, score, color_score, texture_score in results[:5]:
                    image = cv2.imread(path)
                    if image is not None:
                        st.image(
                            cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                            caption=(
                                f"{rel_name} | Score: {score:.3f} "
                                f"(Colour: {color_score:.3f}, Texture: {texture_score:.3f})"
                            )
                        )
        else:
            st.warning(f"Dataset folder not found: {DEFAULT_DATASET_PATH}")
    else:
        st.error("Could not decode the uploaded image. Please upload a valid JPG or PNG file.")
