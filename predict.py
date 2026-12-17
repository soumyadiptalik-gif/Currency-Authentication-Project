
import os
import cv2
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load trained model
model_path = os.path.join(
    BASE_DIR, "models", "currency_model.pkl"
)

model = joblib.load(model_path)


# Feature extraction function
def extract_features(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Image not found! Check the image path.")

    # Resize image
    image = cv2.resize(image, (224, 224))

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Remove noise
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)

    # Enhance contrast
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(denoised)

    # Extract features
    mean_intensity = np.mean(enhanced)
    std_intensity = np.std(enhanced)

    edges = cv2.Canny(enhanced, 100, 200)
    edge_pixels = np.count_nonzero(edges)

    texture = np.mean(
        np.abs(
            enhanced.astype(np.float32) -
            cv2.GaussianBlur(
                enhanced, (3, 3), 0
            ).astype(np.float32)
        )
    )

    # Histogram features
    hist = cv2.calcHist(
        [enhanced], [0], None, [8], [0, 256]
    )

    hist = hist.flatten()
    hist = hist / (hist.sum() + 1e-8)

    features = [
        mean_intensity,
        std_intensity,
        edge_pixels,
        texture
    ]

    features.extend(hist.tolist())

    return features


# Feature names
feature_names = [
    "Mean_Intensity",
    "Std_Intensity",
    "Edge_Pixels",
    "Texture"
]

feature_names += [
    f"Color_Hist_{i}" for i in range(8)
]


# Get image path from user
image_path = input("Enter currency image path: ").strip()

try:
    features = extract_features(image_path)

    features_df = pd.DataFrame(
        [features],
        columns=feature_names
    )

    prediction = model.predict(features_df)[0]

    print("\n================================")
    print(" CURRENCY AUTHENTICATION RESULT")
    print("================================")

    if prediction == 1:
        print("Prediction: GENUINE")
    else:
        print("Prediction: COUNTERFEIT")

    print("================================")
    print("Note: Experimental model prediction.")

except Exception as e:
    print("Error:", e)
