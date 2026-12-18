import numpy as np
from src.knn import KNNClassifier

# Training data
X_train = np.array([
    [1, 2],
    [2, 3],
    [3, 3],
    [6, 7],
    [7, 8],
    [8, 8]
])

y_train = np.array([
    "Benign",
    "Benign",
    "Benign",
    "Malignant",
    "Malignant",
    "Malignant"
])

# New data
X_test = np.array([
    [2, 2],
    [7, 7]
])

# Create and train classifier
model = KNNClassifier(k=3)
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

print("Predictions:", predictions)