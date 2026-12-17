
import os
import cv2
import pandas as pd

# Project dataset folders
GENUINE_DIR = "dataset/genuine"
COUNTERFEIT_DIR = "dataset/counterfeit"

results = []

# Read genuine currency images
for filename in os.listdir(GENUINE_DIR):
    path = os.path.join(GENUINE_DIR, filename)

    image = cv2.imread(path)

    if image is not None:
        results.append({
            "Image": path,
            "Label": 1,
            "Category": "Genuine"
        })

# Read counterfeit currency images
for filename in os.listdir(COUNTERFEIT_DIR):
    path = os.path.join(COUNTERFEIT_DIR, filename)

    image = cv2.imread(path)

    if image is not None:
        results.append({
            "Image": path,
            "Label": 0,
            "Category": "Counterfeit"
        })

# Create DataFrame
df = pd.DataFrame(results)

# Create results folder
os.makedirs("results", exist_ok=True)

# Save dataset information
df.to_csv("results/prepared_dataset.csv", index=False)

print("================================")
print(" DATASET PREPARATION COMPLETED")
print("================================")

print("Total Images:", len(df))
print("Genuine Images:", len(df[df["Label"] == 1]))
print("Counterfeit Images:", len(df[df["Label"] == 0]))

print("\nPrepared Dataset:")
print(df)
print("\nSaved: results/prepared_dataset.csv")
