
import os
import cv2
import joblib
import numpy as np
import pandas as pd
import tkinter as tk

from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

# =====================================
# PROJECT CONFIGURATION
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "currency_model.pkl"
)

# Check model file
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Currency model not found! "
        "Please run train_model.py first."
    )

# Load trained model
model = joblib.load(MODEL_PATH)


# =====================================
# FEATURE NAMES
# =====================================

feature_names = [
    "Mean_Intensity",
    "Std_Intensity",
    "Edge_Pixels",
    "Texture"
]

feature_names += [
    f"Color_Hist_{i}" for i in range(8)
]


# =====================================
# IMAGE FEATURE EXTRACTION
# =====================================

def extract_features(image_path):

    try:
        # Read image using PIL
        # Supports JPG, JPEG, PNG and WEBP
        pil_image = Image.open(image_path).convert("RGB")

        # Convert PIL image to NumPy array
        image = np.array(pil_image)

        # Convert RGB to BGR for OpenCV
        image = cv2.cvtColor(
            image, cv2.COLOR_RGB2BGR
        )

    except Exception as e:
        raise ValueError(
            f"Unable to read image: {e}"
        )

    # Resize image
    image = cv2.resize(image, (224, 224))

    # Convert to grayscale
    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    # Remove noise
    denoised = cv2.GaussianBlur(
        gray, (5, 5), 0
    )

    # Enhance contrast
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(denoised)

    # Calculate intensity
    mean_intensity = np.mean(enhanced)

    std_intensity = np.std(enhanced)

    # Edge detection
    edges = cv2.Canny(
        enhanced, 100, 200
    )

    edge_pixels = np.count_nonzero(edges)

    # Texture extraction
    blurred = cv2.GaussianBlur(
        enhanced, (3, 3), 0
    )

    texture = np.mean(
        np.abs(
            enhanced.astype(np.float32) -
            blurred.astype(np.float32)
        )
    )

    # Histogram extraction
    hist = cv2.calcHist(
        [enhanced],
        [0],
        None,
        [8],
        [0, 256]
    )

    hist = hist.flatten()

    hist = hist / (hist.sum() + 1e-8)

    # Combine features
    features = [
        mean_intensity,
        std_intensity,
        edge_pixels,
        texture
    ]

    features.extend(hist.tolist())

    return features


# =====================================
# GLOBAL VARIABLES
# =====================================

selected_image = None
preview_image = None


# =====================================
# SELECT CURRENCY IMAGE
# =====================================

def select_image():

    global selected_image, preview_image

    file_path = filedialog.askopenfilename(
        title="Select Currency Image",

        filetypes=[
            (
                "Image Files",
                "*.jpg *.jpeg *.png *.webp *.bmp"
            ),
            ("All Files", "*.*")
        ]
    )

    if not file_path:
        return

    try:
        # Verify image can be opened
        image = Image.open(file_path).convert("RGB")

        selected_image = file_path

        # Resize preview
        image.thumbnail((350, 220))

        preview_image = ImageTk.PhotoImage(image)

        # Display image
        image_label.config(
            image=preview_image,
            text=""
        )

        result_label.config(
            text="Image selected. Click Authenticate.",
            fg="blue"
        )

        note_label.config(text="")

    except Exception as e:

        selected_image = None
        preview_image = None

        messagebox.showerror(
            "Image Error",
            str(e)
        )


# =====================================
# AUTHENTICATE CURRENCY
# =====================================

def authenticate():

    if selected_image is None:

        messagebox.showwarning(
            "Warning",
            "Please select a currency image first."
        )

        return

    try:

        # Check selected file
        if not os.path.isfile(selected_image):
            raise FileNotFoundError(
                "Selected image does not exist."
            )

        # Extract image features
        features = extract_features(selected_image)

        # Convert features into DataFrame
        features_df = pd.DataFrame(
            [features],
            columns=feature_names
        )

        # Predict currency
        prediction = model.predict(
            features_df
        )[0]

        # Interpret model label
        label = str(prediction).strip().lower()

        if label in ["1", "genuine", "real", "authentic"]:
            result_text = "PREDICTION: GENUINE"
            result_color = "green"

        elif label in ["0", "counterfeit", "fake", "forged"]:
            result_text = "PREDICTION: COUNTERFEIT"
            result_color = "red"

        else:
            result_text = f"PREDICTION: {prediction}"
            result_color = "blue"

        # Display result
        result_label.config(
            text=result_text,
            fg=result_color
        )

        note_label.config(
            text="Experimental prediction only. "
                 "Not a reliable banknote verification."
        )

    except Exception as e:

        messagebox.showerror(
            "Prediction Error",
            str(e)
        )


# =====================================
# RESET APPLICATION
# =====================================

def reset():

    global selected_image, preview_image

    selected_image = None
    preview_image = None

    image_label.config(
        image="",
        text="No image selected"
    )

    result_label.config(
        text="Prediction will appear here",
        fg="black"
    )

    note_label.config(text="")


# =====================================
# CREATE MAIN WINDOW
# =====================================

root = tk.Tk()

root.title("Currency Authentication System")

root.geometry("600x600")

root.resizable(False, False)

root.configure(bg="#f0f0f0")


# =====================================
# HEADING
# =====================================

title_label = tk.Label(
    root,
    text="CURRENCY AUTHENTICATION SYSTEM",
    font=("Arial", 18, "bold"),
    bg="#f0f0f0",
    fg="#17365d"
)

title_label.pack(pady=20)


# =====================================
# IMAGE PREVIEW
# =====================================

image_label = tk.Label(
    root,
    text="No image selected",
    width=40,
    height=12,
    bg="white",
    relief="solid"
)

image_label.pack(pady=15)


# =====================================
# SELECT BUTTON
# =====================================

select_button = tk.Button(
    root,
    text="Select Currency Image",
    font=("Arial", 12),
    width=25,
    command=select_image
)

select_button.pack(pady=10)


# =====================================
# AUTHENTICATE BUTTON
# =====================================

authenticate_button = tk.Button(
    root,
    text="Authenticate Currency",
    font=("Arial", 12, "bold"),
    width=25,
    bg="#17365d",
    fg="white",
    command=authenticate
)

authenticate_button.pack(pady=10)


# =====================================
# RESET BUTTON
# =====================================

reset_button = tk.Button(
    root,
    text="Reset",
    font=("Arial", 11),
    width=15,
    command=reset
)

reset_button.pack(pady=5)


# =====================================
# RESULT LABEL
# =====================================

result_label = tk.Label(
    root,
    text="Prediction will appear here",
    font=("Arial", 16, "bold"),
    bg="#f0f0f0"
)

result_label.pack(pady=20)


# =====================================
# DISCLAIMER
# =====================================

note_label = tk.Label(
    root,
    text="",
    font=("Arial", 9),
    bg="#f0f0f0",
    fg="gray",
    wraplength=520
)

note_label.pack(pady=5)


# =====================================
# START APPLICATION
# =====================================

root.mainloop()
