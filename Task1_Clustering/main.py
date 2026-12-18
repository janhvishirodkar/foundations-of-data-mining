
import argparse
import numpy as np
from PIL import Image

from k_means import KMeans
from dbscan import DBSCAN


def load_image(image_path):
    """Load image and convert it into RGB pixel vectors."""

    image = Image.open(image_path).convert("RGB")

    # Resize large images to reduce computation
    image.thumbnail((50, 50))

    pixels = np.array(image)

    height, width, channels = pixels.shape

    # Convert image into a 2D array of RGB vectors
    X = pixels.reshape(-1, 3).astype(float)

    return image, X, height, width


def apply_kmeans(X, k, distance):
    """Perform K-Means clustering."""

    print("\nRunning K-Means...")

    model = KMeans(
        k=k,
        max_iter=100,
        distance=distance
    )

    model.fit(X)

    # Replace each pixel with its cluster centroid
    segmented = model.centroids[model.labels]

    print("K-Means completed successfully!")

    return segmented


def apply_dbscan(X, eps, min_samples, distance):
    """Perform DBSCAN clustering."""

    print("\nRunning DBSCAN...")

    model = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        distance=distance
    )

    model.fit(X)

    segmented = np.zeros_like(X)

    # Replace pixels with average cluster colour
    for cluster in np.unique(model.labels):

        mask = model.labels == cluster

        if cluster == -1:
            # Preserve original colour of noise pixels
            segmented[mask] = X[mask]

        else:
            average_colour = np.mean(X[mask], axis=0)

            segmented[mask] = average_colour

    number_of_clusters = len(
        set(model.labels) - {-1}
    )

    number_of_noise = np.sum(model.labels == -1)

    print("DBSCAN completed successfully!")
    print("Number of clusters:", number_of_clusters)
    print("Number of noise points:", number_of_noise)

    return segmented


def save_image(segmented, height, width, output_path):
    """Save segmented pixels as an image."""

    result = np.clip(
        segmented.reshape(height, width, 3),
        0,
        255
    ).astype(np.uint8)

    output_image = Image.fromarray(result)

    output_image.save(output_path)

    print("\nImage saved successfully:", output_path)


def main():

    parser = argparse.ArgumentParser(
        description="Image Segmentation using K-Means and DBSCAN"
    )

    # Required arguments
    parser.add_argument(
        "--algorithm",
        choices=["kmeans", "dbscan"],
        required=True
    )

    parser.add_argument(
        "--image",
        required=True
    )

    # Algorithm parameters
    parser.add_argument(
        "--k",
        type=int,
        default=5
    )

    parser.add_argument(
        "--eps",
        type=float,
        default=25
    )

    parser.add_argument(
        "--min_samples",
        type=int,
        default=5
    )

    # Distance metric
    parser.add_argument(
        "--distance",
        choices=["euclidean", "manhattan", "maximum"],
        default="euclidean"
    )

    args = parser.parse_args()

    print("\n========== IMAGE CLUSTERING ==========")

    print("Algorithm:", args.algorithm)
    print("Image:", args.image)
    print("Distance:", args.distance)

    # Load image
    image, X, height, width = load_image(args.image)

    print("Image dimensions:", width, "x", height)
    print("Total pixels:", len(X))

    # Run selected algorithm
    if args.algorithm == "kmeans":

        if args.k < 1 or args.k > len(X):
            parser.error("k must be between 1 and the number of pixels")

        print("Number of clusters:", args.k)

        segmented = apply_kmeans(
            X,
            args.k,
            args.distance
        )

        output_path = "kmeans_result.png"

    else:

        if args.eps < 0 or args.min_samples < 1:
            parser.error("eps must be non-negative and min_samples at least 1")

        print("Epsilon:", args.eps)
        print("Minimum samples:", args.min_samples)

        segmented = apply_dbscan(
            X,
            args.eps,
            args.min_samples,
            args.distance
        )

        output_path = "dbscan_result.png"

    # Save output
    save_image(
        segmented,
        height,
        width,
        output_path
    )

    print("\n========== COMPLETED ==========")


if __name__ == "__main__":
    main()
