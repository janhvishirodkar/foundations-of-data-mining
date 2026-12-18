
# ==========================================
# FDM PROJECT
# STEP 8: CLASSIFICATION IMPLEMENTATION
# ==========================================

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


# ==========================================
# 8.1 CUSTOM KNN FROM SCRATCH
# ==========================================

class CustomKNN:

    def __init__(self, k=5):
        self.k = k

    def euclidean_distance(self, x1, x2):
        return np.sqrt(np.sum((x1 - x2) ** 2))

    def fit(self, X_train, y_train):
        self.X_train = np.asarray(X_train)
        self.y_train = np.asarray(y_train)

    def predict_single(self, x):

        distances = []

        for i in range(len(self.X_train)):

            distance = self.euclidean_distance(
                x,
                self.X_train[i]
            )

            distances.append((distance, self.y_train[i]))

        distances.sort(key=lambda item: item[0])

        k_nearest = distances[:self.k]

        k_labels = [label for _, label in k_nearest]

        values, counts = np.unique(
            k_labels,
            return_counts=True
        )

        prediction = values[np.argmax(counts)]

        return prediction

    def predict(self, X_test):

        predictions = []

        for sample in X_test:
            predictions.append(self.predict_single(sample))

        return np.array(predictions)


# ==========================================
# 8.2 SCIKIT-LEARN KNN
# ==========================================

knn_model = KNeighborsClassifier(
    n_neighbors=5,
    metric="euclidean"
)


# ==========================================
# 8.3 DECISION TREE
# ==========================================

dt_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=None,
    random_state=42
)


# ==========================================
# CLASSIFICATION IMPLEMENTATIONS READY
# ==========================================

if __name__ == "__main__":

    print("Classification implementations created successfully!")

    print("\nCustom KNN: Ready")
    print("Scikit-learn KNN: Ready")
    print("Decision Tree: Ready")
