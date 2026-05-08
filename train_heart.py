import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import pickle

# Load dataset
df = pd.read_csv("heart.csv")
print("✅ Heart Disease Dataset loaded! Shape:", df.shape)

# Split features and target
X = df.drop("condition", axis=1)
y = df["condition"]

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("✅ Data split done!")

# Train Decision Tree model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
print("✅ Decision Tree Model trained!")

# Check accuracy
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Model Accuracy: {round(acc * 100, 2)}%")

# Save the model
with open("heart_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("✅ Model saved as heart_model.pkl")