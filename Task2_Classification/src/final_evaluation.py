
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import os
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# --------------------------------
# 1. Create results directories
# --------------------------------

os.makedirs("results", exist_ok=True)
os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)

# --------------------------------
# 2. Load dataset
# --------------------------------

data = pd.read_csv(
    "data/winequality-white.csv",
    sep=";"
)

data = data[data["quality"] <= 8]

X = data.drop("quality", axis=1)
y = data["quality"]

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)
print("\nClass distribution:")
print(y.value_counts().sort_index())

# --------------------------------
# 3. Train-test split
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# --------------------------------
# 4. Cross-validation setup
# --------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# --------------------------------
# 5. KNN optimization
# --------------------------------

knn_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", KNeighborsClassifier())
])

knn_parameters = {
    "classifier__n_neighbors": [3, 5, 7, 9, 11, 15],
    "classifier__weights": ["uniform", "distance"],
    "classifier__p": [1, 2]
}

print("\nOptimizing KNN...")

knn_search = GridSearchCV(
    knn_pipeline,
    knn_parameters,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1
)

start = time.time()
knn_search.fit(X_train, y_train)
knn_time = time.time() - start

best_knn = knn_search.best_estimator_

print("Best KNN parameters:")
print(knn_search.best_params_)
print("Best KNN CV Macro F1:", knn_search.best_score_)

# --------------------------------
# 6. Decision Tree optimization
# --------------------------------

tree = DecisionTreeClassifier(random_state=42)

tree_parameters = {
    "max_depth": [None, 5, 10, 15, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "criterion": ["gini", "entropy"]
}

print("\nOptimizing Decision Tree...")

tree_search = GridSearchCV(
    tree,
    tree_parameters,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1
)

start = time.time()
tree_search.fit(X_train, y_train)
tree_time = time.time() - start

best_tree = tree_search.best_estimator_

print("Best Decision Tree parameters:")
print(tree_search.best_params_)
print("Best Decision Tree CV Macro F1:", tree_search.best_score_)

# --------------------------------
# 7. Final test evaluation
# --------------------------------

models = {
    "Optimized KNN": best_knn,
    "Optimized Decision Tree": best_tree
}

results = []
predictions = {}

for name, model in models.items():

    y_pred = model.predict(X_test)
    predictions[name] = y_pred

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, average="macro", zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, average="macro", zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, average="macro", zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Macro F1": f1
    })

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred, zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

# --------------------------------
# 8. Save evaluation results
# --------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/optimized_model_comparison.csv",
    index=False
)

print("\nFinal model comparison:")
print(results_df.to_string(index=False))

# Save detailed CV results
pd.DataFrame(
    knn_search.cv_results_
).to_csv("results/knn_cv_results.csv", index=False)

pd.DataFrame(
    tree_search.cv_results_
).to_csv("results/decision_tree_cv_results.csv", index=False)

# --------------------------------
# 9. Save optimized models
# --------------------------------

joblib.dump(best_knn, "models/best_knn.pkl")
joblib.dump(best_tree, "models/best_decision_tree.pkl")

# --------------------------------
# 10. Accuracy comparison chart
# --------------------------------

plt.figure(figsize=(8, 5))

plt.bar(
    results_df["Model"],
    results_df["Accuracy"] * 100
)

plt.ylabel("Accuracy (%)")
plt.title("Optimized Model Accuracy Comparison")
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig(
    "results/optimized_accuracy_comparison.png"
)
plt.show()

# --------------------------------
# 11. Confusion matrices
# --------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, (name, y_pred) in zip(
    axes, predictions.items()
):
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=sorted(y.unique())
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax
    )

    ax.set_title(name)
    ax.set_xlabel("Predicted Quality")
    ax.set_ylabel("Actual Quality")

plt.tight_layout()

plt.savefig(
    "results/optimized_confusion_matrices.png"
)
plt.show()

# --------------------------------
# 12. Save final report
# --------------------------------

with open(
    "reports/final_evaluation.txt",
    "w"
) as file:

    file.write("FINAL MODEL EVALUATION\n")
    file.write("=" * 50 + "\n\n")

    file.write("Dataset: White Wine Quality\n")
    file.write("Total samples: 4893\n")
    file.write("Features: 11\n")
    file.write("Train-test split: 80:20\n")
    file.write("Cross-validation: 5-fold Stratified CV\n\n")

    file.write("OPTIMIZED PARAMETERS\n")
    file.write("-" * 50 + "\n")

    file.write(
        f"KNN: {knn_search.best_params_}\n"
    )
    file.write(
        f"Decision Tree: {tree_search.best_params_}\n\n"
    )

    file.write("FINAL TEST RESULTS\n")
    file.write("-" * 50 + "\n")

    file.write(results_df.to_string(index=False))

    file.write("\n\nBEST CROSS-VALIDATION SCORES\n")
    file.write(
        f"KNN Macro F1: {knn_search.best_score_:.4f}\n"
    )
    file.write(
        f"Decision Tree Macro F1: {tree_search.best_score_:.4f}\n"
    )

print("\n" + "=" * 50)
print("STEP 10 EVALUATION COMPLETED!")
print("=" * 50)

print("\nFiles saved in:")
print("- results/")
print("- reports/")
print("- models/")
