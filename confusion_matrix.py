import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (confusion_matrix, 
                             classification_report,
                             accuracy_score)
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------
# FUNCTION TO PLOT CONFUSION MATRIX
# ----------------------------------------
def plot_confusion_matrix(cm, title, filename, labels):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, 
                annot=True, 
                fmt="d", 
                cmap="Blues",
                xticklabels=labels,
                yticklabels=labels)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("Actual Label", fontsize=12)
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()
    print(f"✅ {filename} saved!")

# ----------------------------------------
# 1. DIABETES - SVM
# ----------------------------------------
print("=" * 50)
print("   🩺 DIABETES - SVM CONFUSION MATRIX")
print("=" * 50)

df1 = pd.read_csv("diabetes.csv")
X1 = df1.drop("Outcome", axis=1)
y1 = df1["Outcome"]

X1_train, X1_test, y1_train, y1_test = train_test_split(
    X1, y1, test_size=0.2, random_state=42
)

svm_model = SVC(kernel="rbf")
svm_model.fit(X1_train, y1_train)
y1_pred = svm_model.predict(X1_test)

# Accuracy
acc1 = accuracy_score(y1_test, y1_pred)
print(f"Accuracy : {round(acc1 * 100, 2)}%")

# Confusion Matrix
cm1 = confusion_matrix(y1_test, y1_pred)
print("\nConfusion Matrix:")
print(cm1)

# Classification Report
print("\nClassification Report:")
print(classification_report(y1_test, y1_pred,
      target_names=["Not Diabetic", "Diabetic"]))

# Plot
plot_confusion_matrix(cm1,
    "Confusion Matrix - Diabetes (SVM)",
    "cm_diabetes.png",
    ["Not Diabetic", "Diabetic"])

# ----------------------------------------
# 2. HEART DISEASE - DECISION TREE
# ----------------------------------------
print("=" * 50)
print("   ❤️  HEART DISEASE - DECISION TREE CONFUSION MATRIX")
print("=" * 50)

df2 = pd.read_csv("heart.csv")
X2 = df2.drop("condition", axis=1)
y2 = df2["condition"]

X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y2, test_size=0.2, random_state=42
)

dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X2_train, y2_train)
y2_pred = dt_model.predict(X2_test)

# Accuracy
acc2 = accuracy_score(y2_test, y2_pred)
print(f"Accuracy : {round(acc2 * 100, 2)}%")

# Confusion Matrix
cm2 = confusion_matrix(y2_test, y2_pred)
print("\nConfusion Matrix:")
print(cm2)

# Classification Report
print("\nClassification Report:")
print(classification_report(y2_test, y2_pred,
      target_names=["No Disease", "Heart Disease"]))

# Plot
plot_confusion_matrix(cm2,
    "Confusion Matrix - Heart Disease (Decision Tree)",
    "cm_heart.png",
    ["No Disease", "Heart Disease"])