
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris, load_breast_cancer
from sklearn.model_selection import (
    train_test_split, GridSearchCV, StratifiedKFold
)
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix

from knn import KNNClassifier


# Load datasets
datasets = {
    "Iris": load_iris(),
    "Breast Cancer": load_breast_cancer()
}

results = []

# Five independent train/test splits
seeds = [42, 21, 10, 7, 100]

for dataset_name, dataset in datasets.items():

    X = dataset.data
    y = dataset.target.copy()

    # Match the assignment's breast cancer convention:
    # 0 = benign, 1 = malignant
    if dataset_name == "Breast Cancer":
        y = 1 - y

    class_labels = np.unique(y)

    for seed in seeds:

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.20,
            random_state=seed,
            stratify=y
        )

        # Scaling
        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=seed
        )

        # Tune KNN using training data only
        knn_search = GridSearchCV(
            Pipeline([
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier())
            ]),
            {"knn__n_neighbors": [1, 3, 5, 7, 9, 11]},
            cv=cv,
            scoring="accuracy"
        )

        knn_search.fit(X_train, y_train)

        best_k = knn_search.best_params_[
            "knn__n_neighbors"
        ]

        # Tune Decision Tree
        tree_search = GridSearchCV(
            DecisionTreeClassifier(random_state=seed),
            {
                "max_depth": [None, 3, 5, 10],
                "min_samples_split": [2, 5, 10]
            },
            cv=cv,
            scoring="accuracy"
        )

        tree_search.fit(X_train, y_train)

        best_tree = tree_search.best_estimator_

        # Three classifiers
        models = {
            "My KNN": KNNClassifier(k=best_k),
            "Sklearn KNN": KNeighborsClassifier(k=best_k),
            "Decision Tree": best_tree
        }

        for model_name, model in models.items():

            start = time.perf_counter()

            model.fit(X_train_scaled, y_train)

            train_time = time.perf_counter() - start

            start = time.perf_counter()

            predictions = model.predict(X_test_scaled)

            predict_time = time.perf_counter() - start

            accuracy = accuracy_score(
                y_test, predictions
            )

            cm = confusion_matrix(
                y_test,
                predictions,
                labels=class_labels
            )

            results.append({
                "Dataset": dataset_name,
                "Seed": seed,
                "Classifier": model_name,
                "Accuracy": accuracy,
                "Training Time (s)": train_time,
                "Prediction Time (s)": predict_time,
                "Best K": best_k if "KNN" in model_name else None
            })

            print("\n-----------------------------")
            print("Dataset:", dataset_name)
            print("Seed:", seed)
            print("Classifier:", model_name)
            print("Accuracy:", accuracy)
            print("Training time:", train_time)
            print("Prediction time:", predict_time)
            print("Confusion matrix:\n", cm)

            # Save confusion matrix
            plt.figure(figsize=(5, 4))

            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues"
            )

            plt.title(
                f"{dataset_name} - {model_name} - Seed {seed}"
            )

            plt.xlabel("Predicted")
            plt.ylabel("Actual")

            plt.tight_layout()

            filename = (
                f"cm_{dataset_name.replace(' ', '_')}_"
                f"{model_name.replace(' ', '_')}_{seed}.png"
            )

            plt.savefig(filename)
            plt.close()

# Save all results
df = pd.DataFrame(results)

df.to_csv("experiment_results.csv", index=False)

# Average performance across five runs
summary = (
    df.groupby(["Dataset", "Classifier"])
    [["Accuracy", "Training Time (s)", "Prediction Time (s)"]]
    .agg(["mean", "std"])
)

print("\nFINAL EXPERIMENT SUMMARY")
print(summary)

summary.to_csv("experiment_summary.csv")

# Decision tree visualisation using a final refit on the last split
plt.figure(figsize=(18, 9))

plot_tree(
    best_tree,
    filled=True,
    feature_names=dataset.feature_names,
    class_names=dataset.target_names,
    rounded=True
)

plt.savefig("decision_tree.png", dpi=150)
plt.close()
