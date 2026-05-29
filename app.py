import streamlit as st
import cv2
import numpy as np
from PIL import Image
from skimage.feature import hog
import joblib

# Load trained model
model = joblib.load("svm_model.pkl")

IMG_SIZE = 128

CATEGORIES = ["Cat", "Dog"]

# Title
st.title("🐱🐶 Cats vs Dogs Classifier")

st.write("Upload an image to predict Cat or Dog")

# Upload image
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Open image
    image = Image.open(uploaded_file).convert("RGB")

    # Show image
    st.image(image, caption="Uploaded Image", width=300)

    # Convert image to numpy
    img = np.array(image)

    # Resize image
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Extract HOG features
    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys'
    )

    # Reshape for prediction
    features = features.reshape(1, -1)

    # Predict
    prediction = model.predict(features)

    result = CATEGORIES[prediction[0]]

    # Show prediction
    st.success(f"Prediction: {result}")