import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
from skimage.feature import hog
import joblib

# Dataset path
DATADIR = "PetImages"

# Categories
CATEGORIES = ["Cat", "Dog"]

data = []
labels = []

IMG_SIZE = 128

print("Loading Images...")

for category in CATEGORIES:

    path = os.path.join(DATADIR, category)

    label = CATEGORIES.index(category)

    count = 0

    for img in os.listdir(path):

        try:
            img_path = os.path.join(path, img)

            image = cv2.imread(img_path)

            if image is None:
                continue

            # Resize image
            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # Extract HOG features
            features = hog(
                gray,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm='L2-Hys'
            )

            data.append(features)
            labels.append(label)

            count += 1

            # More images = better accuracy
            if count == 4000:
                break

        except:
            pass

print("Images Loaded Successfully!")

# Convert to arrays
X = np.array(data)
y = np.array(labels)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training SVM Model...")

# Better model
model = LinearSVC(max_iter=10000)

# Train model
model.fit(X_train, y_train)

print("Training Completed!")

# Accuracy
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy*100:.2f}%")

# Save model
joblib.dump(model, "svm_model.pkl")

print("Model Saved Successfully!")