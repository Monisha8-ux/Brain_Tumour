import cv2
import numpy as np
from tensorflow.keras.models import load_model

# =====================
# CONFIG
# =====================
IMG_SIZE = 224
MODEL_PATH = "model/cnn_model.h5"

class_names = ["Glioma", "Meningioma", "Pituitary", "No Tumor"]

# =====================
# LOAD MODEL
# =====================
model = load_model(MODEL_PATH)

# =====================
# PREDICT FUNCTION (PATH-BASED)
# =====================
def predict_image(image_path):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Image not found or unreadable")

    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image.astype("float32") / 255.0
    image = image.reshape(1, IMG_SIZE, IMG_SIZE, 3)

    prediction = model.predict(image)[0]
    class_index = int(np.argmax(prediction))
    confidence = float(prediction[class_index])

    tumor_type = class_names[class_index]

    if tumor_type == "No Tumor":
        label = "No Tumor"
        tumor_type = None
    else:
        label = "Tumor"

    return {
        "label": label,
        "type": tumor_type,
        "confidence": round(confidence, 2)
    }
