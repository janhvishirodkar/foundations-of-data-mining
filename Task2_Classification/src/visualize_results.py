
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Import our custom KNN
from classification import CustomKNN


# ------------------------------------------------
# 1. Load Dataset
# ------------------------------------------------

data = pd.read_csv("data/winequality-white.csv", sep=";")

data = data[data["quality"] <= 8]

X = data.drop("quality", axis=1).values
y = data["quality"].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Standardization
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# ------------------------------------------------
# 2. Initialize Models
# ------------------------------------------------

models = {
    "Custom KNN": CustomKNN(k=5),
    "Sklearn KNN": KNeighborsClassifier(
        n_neighbors=5,
        metric="euclidean"
    ),
    "Decision Tree": DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    )
}

results = []
confusion_matrices = {}


# ------------------------------------------------
# 3. Train and Evaluate Models
# ------------------------------------------------

for name, model in models.items():

    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    start_time = time.time()

    predictions = model.predict(X_test)

    prediction_time = time.time() - start_time

    accuracy = accuracy_score(y_test, predictions)

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[3, 4, 5, 6, 7, 8]
    )

    confusion_matrices[name] = cm

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Training Time": training_time,
        "Prediction Time": prediction_time
    })

    print("\n", "=" * 50)
    print(name)
    print("=" * 50)

    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))


# ------------------------------------------------
# 4. Save Results
# ------------------------------------------------

results_df = pd.DataFrame(results)

os.makedirs("results", exist_ok=True)

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

print("\nModel Comparison:")
print(results_df)


# ------------------------------------------------
# 5. Accuracy Comparison
# ------------------------------------------------

plt.figure(figsize=(9, 5))

plt.bar(
    results_df["Model"],
    results_df["Accuracy"] * 100
)

plt.title("Classification Accuracy Comparison")
plt.xlabel("Classification Models")
plt.ylabel("Accuracy (%)")

plt.ylim(0, 100)
plt.tight_layout()

plt.savefig("results/accuracy_comparison.png")
plt.show()


# ------------------------------------------------
# 6. Training Time Comparison
# ------------------------------------------------

plt.figure(figsize=(9, 5))

plt.bar(
    results_df["Model"],
    results_df["Training Time"]
)

plt.title("Training Time Comparison")
plt.xlabel("Classification Models")
plt.ylabel("Training Time (seconds)")

plt.tight_layout()

plt.savefig("results/training_time_comparison.png")
plt.show()


# ------------------------------------------------
# 7. Confusion Matrices
# ------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, (name, cm) in zip(
    axes,
    confusion_matrices.items()
):

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[3, 4, 5, 6, 7, 8],
        yticklabels=[3, 4, 5, 6, 7, 8],
        ax=ax
    )

    ax.set_title(name)
    ax.set_xlabel("Predicted Quality")
    ax.set_ylabel("Actual Quality")

plt.tight_layout()

plt.savefig("results/confusion_matrices.png")
plt.show()


# ------------------------------------------------
# 8. Final Summary
# ------------------------------------------------

best_model = results_df.loc[
    results_df["Accuracy"].idxmax()
]

print("\n========== FINAL RESULTS ==========")

print("Best Performing Model:", best_model["Model"])

print(
    "Best Accuracy:",
    round(best_model["Accuracy"] * 100, 2),
    "%"
)

print("\nResults saved successfully in the results folder!")
