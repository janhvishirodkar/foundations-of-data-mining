# Task 2 — Classification of White Wine Quality

## 1. Introduction

The objective of this project is to apply classification techniques to predict the quality of white wine based on its physicochemical properties. Two classification algorithms, K-Nearest Neighbors (KNN) and Decision Tree, are implemented and evaluated.

## 2. Dataset Description

The White Wine Quality dataset from the UCI Machine Learning Repository is used.

- Total records: 4,893
- Input features: 11 physicochemical attributes
- Target variable: Wine quality
- Quality classes considered: 3, 4, 5, 6, 7, and 8

Quality class 9 is excluded from this project.

## 3. Data Preprocessing

The dataset was loaded using Pandas. The preprocessing steps included:

- Checking for missing values.
- Separating input features and target labels.
- Splitting the data into training and testing sets.
- Applying feature scaling for KNN.
- Using stratified splitting to preserve class proportions.

The data was divided into 80% training data and 20% testing data.

## 4. Classification Algorithms

### 4.1 Custom KNN

K-Nearest Neighbors was implemented manually to understand the classification process. The algorithm calculates distances between observations and assigns a class based on the nearest neighbours.

### 4.2 Scikit-learn KNN

The KNN classifier from Scikit-learn was implemented and evaluated. Hyperparameter optimization was performed to identify a suitable number of neighbours, distance metric, and weighting method.

### 4.3 Decision Tree

A Decision Tree classifier was implemented to classify wine quality. Hyperparameters such as splitting criterion, tree depth, and minimum samples were evaluated.

## 5. Hyperparameter Optimization

GridSearchCV with stratified 5-fold cross-validation was used to optimize KNN and Decision Tree models.

**Optimized KNN parameters:**
- Number of neighbours: 7
- Distance parameter (p): 1
- Weighting: distance

**Optimized Decision Tree parameters:**
- Criterion: entropy
- Maximum depth: None
- Minimum samples per leaf: 1
- Minimum samples to split: 2

## 6. Final Model Evaluation

| Metric | Optimized KNN | Optimized Decision Tree |
|---|---:|---:|
| Accuracy | 64.66% | 62.31% |
| Macro Precision | 51.91% | 43.63% |
| Macro Recall | 45.65% | 45.18% |
| Macro F1-score | 47.60% | 44.11% |

## 7. Results and Discussion

The optimized KNN model achieved an accuracy of 64.66% and a macro F1-score of 47.60%. The optimized Decision Tree achieved an accuracy of 62.31% and a macro F1-score of 44.11%.

KNN performed better than Decision Tree on both accuracy and macro F1-score.

The dataset is imbalanced, with most wine samples belonging to quality classes 5 and 6. This affects the prediction performance for less frequent classes, particularly class 3.

## 8. Conclusion

This project demonstrates the application of classification algorithms to predict white wine quality. Custom KNN, Scikit-learn KNN, and Decision Tree approaches were explored.

After hyperparameter optimization, KNN achieved the best overall performance among the two optimized models. The results also demonstrate how class imbalance can affect classification performance.

Further improvements could include testing additional classification algorithms, applying class-balancing techniques, and exploring more advanced hyperparameter optimization methods.

## 9. Visualizations

The following visualizations were generated during the final model evaluation:

### 9.1 Model Accuracy Comparison

![Optimized Model Accuracy Comparison](../results/optimized_accuracy_comparison.png)

The bar chart compares the accuracy of the optimized KNN and Decision Tree models. KNN achieved higher accuracy than Decision Tree.

**File:** `results/optimized_accuracy_comparison.png`

### 9.2 Confusion Matrices

![Optimized Model Confusion Matrices](../results/optimized_confusion_matrices.png)

The confusion matrices show the actual and predicted wine quality classes for both optimized models. They help identify correctly classified samples and the classes that are frequently confused.

**File:** `results/optimized_confusion_matrices.png`

### 9.3 Cross-Validation Results

The cross-validation results were saved to CSV files to support the hyperparameter optimization analysis.

- `results/knn_cv_results.csv`
- `results/decision_tree_cv_results.csv`