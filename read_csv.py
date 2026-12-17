
import pandas as pd
import os

# Get project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# CSV file location
file_path = os.path.join(
    BASE_DIR,
    "results",
    "currency_features.csv"
)

# Check whether CSV exists
if not os.path.exists(file_path):
    print("Error: CSV file not found!")
    print("Please run feature_extraction.py first.")
    exit()

# Read CSV file
data = pd.read_csv(file_path)

# Display dataset
print("\nCURRENCY FEATURES DATASET")
print(data)

# Dataset information
print("\nDATASET INFORMATION")
data.info()

# Statistical summary
print("\nSTATISTICAL SUMMARY")
print(data.describe())

print("\nCSV file loaded successfully!")
