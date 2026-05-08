import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import pickle

# Load dataset
df = pd.read_csv("diabetes.csv")
print("✅ Dataset loaded! Shape:", df.shape)

# Split features and target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("✅ Data split done!")

# Train SVM model
model = SVC(kernel="rbf", probability=True)
model.fit(X_train, y_train)
print("✅ SVM Model trained!")

# Check accuracy
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Model Accuracy: {round(acc * 100, 2)}%")

# Save the model
with open("diabetes_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("✅ Model saved as diabetes_model.pkl")