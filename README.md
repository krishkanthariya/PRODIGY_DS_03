# PRODIGY_DS_03

## Task 03 - Decision Tree Classifier

This project is part of my Data Science Internship task at Prodigy InfoTech.

## Objective

The objective of this task is to build a Decision Tree Classifier to predict whether a customer will purchase or subscribe to a product/service based on demographic and behavioral data.

## Dataset

Dataset used: Bank Marketing Dataset

The dataset contains customer information such as age, job, marital status, education, housing loan, personal loan, contact type, campaign details, and other economic indicators.

Target column:

- `y`
  - `yes`: Customer subscribed
  - `no`: Customer did not subscribe

## Technologies Used

- Python
- Pandas
- Matplotlib
- Scikit-learn

## Steps Performed

1. Loaded the Bank Marketing dataset
2. Checked dataset shape and missing values
3. Separated features and target variable
4. Encoded categorical variables using one-hot encoding
5. Split the dataset into training and testing sets
6. Built a Decision Tree Classifier
7. Evaluated the model using accuracy, classification report, and confusion matrix
8. Visualized the decision tree
9. Saved feature importance results

## Model Used

Decision Tree Classifier

Parameters used:

- Criterion: Gini
- Max Depth: 5
- Random State: 42

## Results

The model achieved an accuracy of approximately 91.5%.

## Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

## Decision Tree Visualization

![Decision Tree](decision_tree.png)

## Output Files

- `confusion_matrix.png`
- `decision_tree.png`
- `feature_importance.csv`

## Conclusion

The Decision Tree Classifier successfully predicted whether a customer would subscribe to a term deposit based on customer demographic and behavioral data. The model performed well and achieved good accuracy on the test data.