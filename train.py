import os
import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# =====================
# CONFIG
# =====================
IMG_SIZE = 224

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(BASE_DIR, "..", "Dataset")

class_labels = {
    "glioma": 0,
    "meningioma": 1,
    "pituitary": 2,
    "notumor": 3
}

data = []
labels = []

# =====================
# LOAD DATA (2-LEVEL FOLDERS)
# =====================
for class_name, label in class_labels.items():
    class_dir = os.path.join(dataset_path, class_name, class_name)

    if not os.path.exists(class_dir):
        print(f"[WARNING] Missing folder: {class_dir}")
        continue

    for img_name in os.listdir(class_dir):
        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        img_path = os.path.join(class_dir, img_name)
        image = cv2.imread(img_path)

        if image is None:
            continue

        image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
        data.append(image)
        labels.append(label)

print("Total images loaded:", len(data))

if len(data) == 0:
    raise ValueError("No images loaded. Check Dataset folder structure.")

# =====================
# PREPROCESS
# =====================
X = np.array(data, dtype="float32") / 255.0
y = to_categorical(labels, num_classes=4)

# =====================
# SPLIT
# =====================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

# =====================
# CNN MODEL
# =====================
model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation="relu"),
    Dense(4, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# =====================
# TRAIN
# =====================
model.fit(
    X_train,
    y_train,
    epochs=10,
    validation_data=(X_test, y_test)
)

# =====================
# SAVE MODEL
# =====================
os.makedirs("model", exist_ok=True)
model.save("model/cnn_model.h5")

print("✅ Brain Tumor CNN model trained and saved successfully")
