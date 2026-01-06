import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import streamlit as st

# =====================
# CONFIG
# =====================
IMG_SIZE = 224
CLASS_NAMES = ["Glioma", "Meningioma", "Pituitary", "No Tumor"]

# =====================
# MODEL PATH (STREAMLIT SAFE)
# =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "cnn_model.h5")

# =====================
# LOAD MODEL (CACHED)
# =====================
@st.cache_resource(show_spinner="Loading CNN model...")
def load_cnn_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"CNN model not found at {MODEL_PATH}. "
            "Ensure the model is pushed using Git LFS and not ignored."
        )
    return load_model(MODEL_PATH)

model = load_cnn_model()

# =====================
# IMAGE PREDICTION
# =====================
def predict_image(image_path: str) -> dict:
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Uploaded image is unreadable or corrupted.")

    # Preprocessing
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image.astype("float32") / 255.0
    image = np.expand_dims(image, axis=0)

    # Prediction
    predictions = model.predict(image, verbose=0)[0]
    class_index = int(np.argmax(predictions))
    confidence = float(predictions[class_index])

    tumor_type = CLASS_NAMES[class_index]

    if tumor_type == "No Tumor":
        return {
            "label": "No Tumor",
            "type": None,
            "confidence": round(confidence, 2)
        }

    return {
        "label": "Tumor",
        "type": tumor_type,
        "confidence": round(confidence, 2)
    }
