
import numpy as np


class DBSCAN:

    def __init__(self, eps=10, min_samples=5,
                 distance="euclidean"):

        self.eps = eps
        self.min_samples = min_samples
        self.distance = distance

        self.labels = None
        self.X = None

    def calculate_distance(self, a, b):

        diff = np.abs(a - b)

        if self.distance == "euclidean":
            return np.sqrt(np.sum(diff ** 2))

        elif self.distance == "manhattan":
            return np.sum(diff)

        elif self.distance == "maximum":
            return np.max(diff)

        else:
            raise ValueError("Invalid distance metric")

    def region_query(self, point_index):

        neighbors = []

        for i in range(len(self.X)):

            distance = self.calculate_distance(
                self.X[point_index], self.X[i]
            )

            if distance <= self.eps:
                neighbors.append(i)

        return neighbors

    def expand_cluster(self, point_index,
                       neighbors, cluster_id):

        self.labels[point_index] = cluster_id

        i = 0

        while i < len(neighbors):

            neighbor = neighbors[i]

            if self.labels[neighbor] == -1:
                self.labels[neighbor] = cluster_id

            if self.labels[neighbor] == 0:

                self.labels[neighbor] = cluster_id

                new_neighbors = self.region_query(neighbor)

                if len(new_neighbors) >= self.min_samples:

                    for p in new_neighbors:

                        if p not in neighbors:
                            neighbors.append(p)

            i += 1

    def fit(self, X):

        self.X = np.asarray(X, dtype=float)

        if self.X.ndim != 2:
            raise ValueError("X must be a 2D array")

        if self.eps < 0 or self.min_samples < 1:
            raise ValueError("Invalid DBSCAN parameters")

        n = len(self.X)

        # 0 = unvisited, -1 = noise, positive = cluster
        self.labels = np.zeros(n, dtype=int)

        cluster_id = 0

        for i in range(n):

            if self.labels[i] != 0:
                continue

            neighbors = self.region_query(i)

            if len(neighbors) < self.min_samples:

                self.labels[i] = -1

            else:

                cluster_id += 1

                self.expand_cluster(
                    i, neighbors, cluster_id
                )

        return self
