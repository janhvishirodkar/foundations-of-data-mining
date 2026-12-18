
import pandas as pd
from pathlib import Path
from sklearn.datasets import load_breast_cancer


def load_breast_cancer_data():

    # Load dataset from Scikit-learn
    dataset = load_breast_cancer()

    # Convert features into DataFrame
    X = pd.DataFrame(
        dataset.data,
        columns=dataset.feature_names
    )

    # Original target: 0 = malignant, 1 = benign
    # Change to: 0 = benign, 1 = malignant
    y = (dataset.target == 0).astype(int)

    return X, y


if __name__ == "__main__":

    X, y = load_breast_cancer_data()

    print("Dataset loaded successfully!")
    print("\nFirst five rows:")
    print(X.head())

    print("\nDataset shape:")
    print(X.shape)

    print("\nClass distribution:")
    class_counts = pd.Series(y).value_counts().sort_index()
    class_counts.index = ["Benign", "Malignant"]
    print(class_counts)
    
def load_wine_quality():

    # Get the project directory
    project_dir = Path(__file__).resolve().parent.parent

    # Dataset location
    file_path = project_dir / "data" / "winequality-white.csv"

    # Load local CSV file
    df = pd.read_csv(file_path, sep=";")

    print("Wine Quality dataset loaded successfully!")

    # Keep six quality classes (3 to 8)
    df = df[df["quality"] <= 8].copy()

    # Separate features and target
    X = df.drop("quality", axis=1)
    y = df["quality"]

    return X, y
