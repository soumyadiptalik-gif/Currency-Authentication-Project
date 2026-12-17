
import os
import cv2
import pandas as pd

# Get project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load prepared dataset
csv_path = os.path.join(
    BASE_DIR, "results", "prepared_dataset.csv"
)

df = pd.read_csv(csv_path)

# Create processed images folder
output_dir = os.path.join(
    BASE_DIR, "images", "processed"
)

os.makedirs(output_dir, exist_ok=True)

# CLAHE for contrast enhancement
clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

processed_data = []

print("====================================")
print(" CURRENCY IMAGE PREPROCESSING")
print("====================================")

for index, row in df.iterrows():

    image_path = os.path.join(
        BASE_DIR, row["Image"]
    )

    # Read image
    image = cv2.imread(image_path)

    if image is None:
        print("Image not found:", image_path)
        continue

    # Resize image
    resized = cv2.resize(image, (224, 224))

    # Convert to grayscale
    gray = cv2.cvtColor(
        resized, cv2.COLOR_BGR2GRAY
    )

    # Remove noise
    denoised = cv2.GaussianBlur(
        gray, (5, 5), 0
    )

    # Enhance contrast
    enhanced = clahe.apply(denoised)

    # Save processed image
    filename = f"processed_{index}.jpg"

    output_path = os.path.join(
        output_dir, filename
    )

    cv2.imwrite(output_path, enhanced)

    processed_data.append({
        "Image": row["Image"],
        "Processed_Image": os.path.relpath(
            output_path, BASE_DIR
        ),
        "Label": row["Label"],
        "Category": row["Category"]
    })

    print("Processed:", row["Image"])

# Save processed dataset information
processed_df = pd.DataFrame(processed_data)

processed_csv = os.path.join(
    BASE_DIR, "results", "processed_dataset.csv"
)

processed_df.to_csv(processed_csv, index=False)

print("\n====================================")
print(" PREPROCESSING COMPLETED")
print("====================================")

print("Total processed images:", len(processed_data))
print("Genuine images:", sum(processed_df["Label"] == 1))
print("Counterfeit images:", sum(processed_df["Label"] == 0))

print("\nProcessed images saved in:", output_dir)
print("CSV saved in:", processed_csv)
