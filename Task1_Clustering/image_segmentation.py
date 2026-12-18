
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image

from k_means import KMeans
from dbscan import DBSCAN


# Load image
image = Image.open("giraffe.jpg").convert("RGB")

# Resize image to reduce computation
image = image.resize((100, 100))

# Convert image into RGB pixel vectors
pixels = np.asarray(image)

height, width, channels = pixels.shape

X = pixels.reshape(-1, 3).astype(float)


# K-Means segmentation
kmeans = KMeans(
    k=5,
    max_iter=100,
    distance="euclidean"
)

kmeans.fit(X)

kmeans_result = kmeans.centroids[
    kmeans.labels
].reshape(height, width, 3)

kmeans_result = np.clip(
    kmeans_result, 0, 255
).astype(np.uint8)


# DBSCAN segmentation
dbscan = DBSCAN(
    eps=25,
    min_samples=5,
    distance="euclidean"
)

dbscan.fit(X)

# Assign average cluster colour to each pixel
dbscan_result = np.zeros_like(X)

for cluster in np.unique(dbscan.labels):

    mask = dbscan.labels == cluster

    if cluster == -1:
        # Keep noise pixels in their original colour
        dbscan_result[mask] = X[mask]

    else:
        average_colour = np.mean(X[mask], axis=0)

        dbscan_result[mask] = average_colour

dbscan_result = dbscan_result.reshape(
    height, width, 3
)

dbscan_result = np.clip(
    dbscan_result, 0, 255
).astype(np.uint8)


# Display results
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(kmeans_result)
plt.title("K-Means")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(dbscan_result)
plt.title("DBSCAN")
plt.axis("off")

plt.tight_layout()
plt.show()
