
import os
import cv2
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load processed dataset
csv_path = os.path.join(
    BASE_DIR, "results", "processed_dataset.csv"
)

df = pd.read_csv(csv_path)

features_list = []

print("====================================")
print(" CURRENCY FEATURE EXTRACTION")
print("====================================")

for index, row in df.iterrows():

    image_path = os.path.join(
        BASE_DIR, row["Processed_Image"]
    )

    image = cv2.imread(image_path)

    if image is None:
        print("Image not found:", image_path)
        continue

    # Convert to grayscale
    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    # Mean intensity
    mean_intensity = np.mean(gray)

    # Standard deviation
    std_intensity = np.std(gray)

    # Edge detection
    edges = cv2.Canny(gray, 100, 200)
    edge_pixels = np.count_nonzero(edges)

    # Texture using Local Binary Pattern-like
    # simple intensity difference
    texture = np.mean(
        np.abs(
            gray.astype(np.float32) -
            cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
        )
    )

    # Grayscale histogram
    hist = cv2.calcHist(
        [gray], [0], None, [8], [0, 256]
    )

    hist = hist.flatten()
    hist = hist / (hist.sum() + 1e-8)

    feature_row = {
        "Mean_Intensity": mean_intensity,
        "Std_Intensity": std_intensity,
        "Edge_Pixels": edge_pixels,
        "Texture": texture,
        "Label": row["Label"],
        "Category": row["Category"]
    }

    for i in range(8):
        feature_row[f"Color_Hist_{i}"] = hist[i]

    features_list.append(feature_row)

    print("Extracted features:", row["Processed_Image"])

# Create feature dataset
features_df = pd.DataFrame(features_list)

# Create results directory
os.makedirs(
    os.path.join(BASE_DIR, "results"),
    exist_ok=True
)

# Save CSV
csv_output = os.path.join(
    BASE_DIR, "results", "currency_features.csv"
)

features_df.to_csv(csv_output, index=False)

# Save NumPy file
npy_output = os.path.join(
    BASE_DIR, "results", "currency_features.npy"
)

np.save(
    npy_output,
    features_df.select_dtypes(include=[np.number]).values
)

print("\n====================================")
print(" FEATURE EXTRACTION COMPLETED")
print("====================================")

print("Total images:", len(features_df))
print("Total features:", len(features_df.columns) - 2)

print("\nFeature Dataset:")
print(features_df.head())

print("\nSaved:", csv_output)
print("Saved:", npy_output)
