
import numpy as np


class KNNClassifier:

    def __init__(self, k=5):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        """
        Store the training data.
        """
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y)

        if self.X_train.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if self.y_train.ndim != 1:
            raise ValueError("y must be a 1D array.")

        if len(self.X_train) != len(self.y_train):
            raise ValueError("X and y must have the same number of samples.")

        if self.k < 1 or self.k > len(self.X_train):
            raise ValueError("Invalid value of k.")

        return self

    def predict(self, X):
        """
        Predict the class labels for new data.
        """
        X = np.asarray(X, dtype=float)

        predictions = []

        for sample in X:

            # Calculate Euclidean distance
            distances = np.sqrt(
                np.sum((self.X_train - sample) ** 2, axis=1)
            )

            # Find indices of k nearest neighbours
            nearest_indices = np.argsort(distances)[:self.k]

            # Get labels of nearest neighbours
            nearest_labels = self.y_train[nearest_indices]

            # Majority voting
            labels, counts = np.unique(
                nearest_labels,
                return_counts=True
            )

            prediction = labels[np.argmax(counts)]

            predictions.append(prediction)

        return np.array(predictions)

