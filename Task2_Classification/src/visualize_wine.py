
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from data_loader import load_wine_quality

# Load dataset
X, y = load_wine_quality()

# Combine features and target
df = X.copy()
df["quality"] = y

# Set visualization style
sns.set_style("whitegrid")

print("Starting Wine Quality Data Visualization...")

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="quality",
    hue="quality",
    palette="viridis",
    legend=False
)

plt.title("Distribution of Wine Quality Classes")
plt.xlabel("Wine Quality")
plt.ylabel("Number of Samples")

plt.tight_layout()
plt.show()


# Plot histograms for all 11 features

X.hist(
    figsize=(15, 12),
    bins=30,
    edgecolor="black"
)

plt.suptitle(
    "Distribution of Wine Chemical Features",
    fontsize=16
)

plt.tight_layout()
plt.show()

plt.figure(figsize=(15, 7))

sns.boxplot(
    data=X,
    orient="h",
    color="skyblue"
)

plt.title("Boxplot of Wine Chemical Features")
plt.xlabel("Feature Values")

plt.tight_layout()
plt.show()

plt.figure(figsize=(13, 9))

correlation_matrix = df.corr()

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap - Wine Quality Dataset")

plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="quality",
    y="alcohol",
    hue="quality",
    palette="viridis",
    legend=False
)

plt.title("Alcohol Content Across Wine Quality Classes")
plt.xlabel("Wine Quality")
plt.ylabel("Alcohol (%)")

plt.tight_layout()
plt.show()

