
# ==========================================
# FDM PROJECT
# STEP 7: DATA PREPROCESSING
# Dataset: White Wine Quality
# ==========================================

# 7.1 Import Libraries

import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("=" * 60)
print("STEP 7: DATA PREPROCESSING")
print("=" * 60)


# ==========================================
# 7.2 Load Dataset
# ==========================================

# Locate project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
file_path = BASE_DIR / "data" / "winequality-white.csv"

# Load dataset
df = pd.read_csv(file_path, sep=";")

# Remove quality class 9, as established in our dataset preparation
df = df[df["quality"] <= 8].copy()

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)


# ==========================================
# 7.3 Separate Features (X) and Target (y)
# ==========================================

X = df.drop("quality", axis=1)
y = df["quality"]

print("\n--- Features and Target ---")
print("Features shape:", X.shape)
print("Target shape:", y.shape)

print("\nFeature columns:")
print(X.columns.tolist())

print("\nTarget classes:")
print(sorted(y.unique()))


# ==========================================
# 7.4 Train-Test Split (80:20)
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n--- Train-Test Split ---")
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)


# ==========================================
# 7.5 Feature Scaling (Standardization)
# ==========================================

scaler = StandardScaler()

# Fit scaler only on training data
X_train_scaled = scaler.fit_transform(X_train)

# Apply the same scaler to test data
X_test_scaled = scaler.transform(X_test)

print("\n--- Feature Scaling ---")
print("Training data scaled:", X_train_scaled.shape)
print("Testing data scaled:", X_test_scaled.shape)


# ==========================================
# 7.6 Convert Target Variables to NumPy
# ==========================================

y_train_array = y_train.to_numpy()
y_test_array = y_test.to_numpy()

print("\n--- NumPy Arrays ---")
print("X_train_scaled:", X_train_scaled.shape)
print("X_test_scaled:", X_test_scaled.shape)
print("y_train_array:", y_train_array.shape)
print("y_test_array:", y_test_array.shape)


# ==========================================
# 7.7 Verify Preprocessed Dataset
# ==========================================

print("\n--- Missing Values ---")

print(
    "Training missing values:",
    np.isnan(X_train_scaled).sum()
)

print(
    "Testing missing values:",
    np.isnan(X_test_scaled).sum()
)

print("\n--- Training Class Distribution ---")
print(y_train.value_counts().sort_index())

print("\n--- Testing Class Distribution ---")
print(y_test.value_counts().sort_index())


# ==========================================
# 7.8 Verify Scaling
# ==========================================

print("\n--- Scaled Training Feature Means ---")
print(np.round(X_train_scaled.mean(axis=0), 3))

print("\n--- Scaled Training Feature Standard Deviations ---")
print(np.round(X_train_scaled.std(axis=0), 3))


# ==========================================
# 7.9 Final Summary
# ==========================================

print("\n" + "=" * 60)
print("DATA PREPROCESSING COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("Total samples:", len(df))
print("Number of features:", X.shape[1])
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Number of classes:", y.nunique())

print("\nAll preprocessing steps completed!")
