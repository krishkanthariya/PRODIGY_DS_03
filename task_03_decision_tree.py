# Task 03 - Decision Tree Classifier
# Dataset: Bank Marketing Dataset
# Objective: Predict whether a customer will subscribe to a term deposit or not

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay


# -----------------------------
# 1. Load Dataset
# -----------------------------

df = pd.read_csv("bank-additional-full.csv", sep=";")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nColumn Names:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())


# -----------------------------
# 2. Split Features and Target
# -----------------------------

X = df.drop("y", axis=1)
y = df["y"]

# Convert target column yes/no into 1/0
y = y.map({"no": 0, "yes": 1})

print("\nTarget column encoded successfully!")
print("0 = No")
print("1 = Yes")


# -----------------------------
# 3. Encode Categorical Features
# -----------------------------

# This converts all text columns into numeric columns automatically
X = pd.get_dummies(X, drop_first=True)

print("\nCategorical features encoded successfully!")
print("Final Feature Shape:", X.shape)
print("Target Shape:", y.shape)


# -----------------------------
# 4. Train-Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)


# -----------------------------
# 5. Build Decision Tree Model
# -----------------------------

model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)

print("\nDecision Tree Model Trained Successfully!")


# -----------------------------
# 6. Prediction
# -----------------------------

y_pred = model.predict(X_test)


# -----------------------------
# 7. Model Evaluation
# -----------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["No", "Yes"]))


# -----------------------------
# 8. Confusion Matrix
# -----------------------------

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No", "Yes"]
)

disp.plot()
plt.title("Confusion Matrix - Decision Tree Classifier")
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()

print("\nConfusion matrix image saved as confusion_matrix.png")


# -----------------------------
# 9. Decision Tree Visualization
# -----------------------------

plt.figure(figsize=(30, 15))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=["No", "Yes"],
    filled=True,
    rounded=True,
    fontsize=7
)

plt.title("Decision Tree Visualization")
plt.savefig("decision_tree.png", dpi=300, bbox_inches="tight")
plt.show()

print("Decision tree image saved as decision_tree.png")


# -----------------------------
# 10. Feature Importance
# -----------------------------

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features:")
print(feature_importance.head(10))

feature_importance.to_csv("feature_importance.csv", index=False)

print("\nFeature importance saved as feature_importance.csv")
print("\nTask 03 completed successfully!")