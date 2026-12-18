
import numpy as np


class KMeans:

    def __init__(self, k=3, max_iter=100, tol=1e-4,
                 distance="euclidean", random_state=42):

        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.distance = distance
        self.random_state = random_state

        self.centroids = None
        self.labels = None

    def calculate_distance(self, X, centroids):

        diff = X[:, None, :] - centroids[None, :, :]

        if self.distance == "euclidean":
            return np.sqrt(np.sum(diff ** 2, axis=2))

        elif self.distance == "manhattan":
            return np.sum(np.abs(diff), axis=2)

        elif self.distance == "maximum":
            return np.max(np.abs(diff), axis=2)

        else:
            raise ValueError("Invalid distance metric")

    def fit(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or len(X) < self.k or self.k < 1:
            raise ValueError("Invalid data or number of clusters")

        rng = np.random.default_rng(self.random_state)

        indices = rng.choice(len(X), self.k, replace=False)
        self.centroids = X[indices].copy()

        for _ in range(self.max_iter):

            distances = self.calculate_distance(X, self.centroids)

            labels = np.argmin(distances, axis=1)

            new_centroids = self.centroids.copy()

            for cluster in range(self.k):

                points = X[labels == cluster]

                if len(points) > 0:
                    new_centroids[cluster] = np.mean(points, axis=0)

                else:
                    # Reinitialize an empty cluster
                    new_centroids[cluster] = X[
                        rng.integers(len(X))
                    ]

            shift = np.linalg.norm(
                new_centroids - self.centroids
            )

            self.centroids = new_centroids

            if shift < self.tol:
                break

        self.labels = np.argmin(
            self.calculate_distance(X, self.centroids),
            axis=1
        )

        return self

    def predict(self, X):

        X = np.asarray(X, dtype=float)

        distances = self.calculate_distance(X, self.centroids)

        return np.argmin(distances, axis=1)
