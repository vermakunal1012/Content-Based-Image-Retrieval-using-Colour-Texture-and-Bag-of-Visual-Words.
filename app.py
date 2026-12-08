import streamlit as st
import cv2
import numpy as np
import os

from color import extract_color_histogram
from texture import extract_texture_features

st.set_page_config(page_title="CBIR Image Retrieval")

st.title("Content-Based Image Retrieval")
st.subheader("Colour, Texture and Bag of Visual Words")

st.write("Upload an image to find similar images.")

uploaded_file = st.file_uploader(
    "Upload Query Image",
    type=["jpg", "jpeg", "png"]
)

dataset_path = "dataset/images"

def compare_features(img1, img2):
    color1 = cv2.calcHist(
        [img1], [0, 1], None,
        [50, 60], [0, 180, 0, 256]
    )
    color2 = cv2.calcHist(
        [img2], [0, 1], None,
        [50, 60], [0, 180, 0, 256]
    )

    color_score = cv2.compareHist(
        color1, color2, cv2.HISTCMP_CORREL
    )

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    gray2 = cv2.resize(gray2, (gray1.shape[1], gray1.shape[0]))

    texture_score = 1 / (
        1 + np.mean(np.abs(
            gray1.astype(float) - gray2.astype(float)
        ))
    )

    return color_score, texture_score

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

        if os.path.isdir(dataset_path):
            results = []

            for filename in os.listdir(dataset_path):
                path = os.path.join(dataset_path, filename)

                image = cv2.imread(path)

                if image is None:
                    continue

                color_score, texture_score = compare_features(
                    query_image, image
                )

                score = (
                    0.6 * color_score +
                    0.4 * texture_score
                )

                results.append((filename, score, image))

            results.sort(key=lambda x: x[1], reverse=True)

            st.subheader("Similar Images")

            for filename, score, image in results[:5]:
                st.image(
                    cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                    caption=f"{filename} | Score: {score:.3f}"
                )
        else:
            st.warning("Please create dataset/images folder and add images.")
