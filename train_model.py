
import os
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load extracted features
csv_path = os.path.join(
    BASE_DIR, "results", "currency_features.csv"
)

df = pd.read_csv(csv_path)

print("====================================")
print(" CURRENCY AUTHENTICATION MODEL")
print("====================================")

# Separate features and labels
X = df.drop(columns=["Label", "Category"])
y = df["Label"]

print("Total images:", len(df))
print("Total features:", X.shape[1])

# Create machine learning pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    ))
])

# Train model on available dataset
model.fit(X, y)

# Create models folder
models_dir = os.path.join(BASE_DIR, "models")
os.makedirs(models_dir, exist_ok=True)

# Save trained model
model_path = os.path.join(
    models_dir, "currency_model.pkl"
)

joblib.dump(model, model_path)

print("\n====================================")
print(" MODEL TRAINING COMPLETED")
print("====================================")

print("Model: Random Forest")
print("Training images:", len(X))
print("Model saved successfully!")
print("Location:", model_path)

print("\nNote: This is a pipeline test.")
print("Four images are not enough for reliable evaluation.")
