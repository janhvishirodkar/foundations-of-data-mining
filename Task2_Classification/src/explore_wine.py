
from data_loader import load_wine_quality

# Load dataset
X, y = load_wine_quality()

# 1. Dataset dimensions
print("\nDataset Information")
print("-------------------")
print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])

# 2. Feature names
print("\nFeature Names:")
print(X.columns.tolist())

# 3. First five observations
print("\nFirst Five Rows:")
print(X.head())

# 4. Target classes
print("\nUnique Quality Classes:")
print(sorted(y.unique()))

# 5. Class distribution
print("\nClass Distribution:")
print(y.value_counts().sort_index())

# 6. Missing values
print("\nMissing Values:")
print(X.isnull().sum())

# 7. Statistical summary
print("\nStatistical Summary:")
print(X.describe())
