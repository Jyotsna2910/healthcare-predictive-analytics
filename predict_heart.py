import pandas as pd
import pickle

# Load the saved model
with open("heart_model.pkl", "rb") as f:
    model = pickle.load(f)

print("=" * 45)
print("   🏥 HEALTHCARE PREDICTIVE ANALYTICS - HEART DISEASE")
print("=" * 45)

# Take input from user
age = float(input("Enter Age (e.g. 45): "))
sex = float(input("Enter Sex (1=Male, 0=Female): "))
cp = float(input("Enter Chest Pain Type (0-3): "))
trestbps = float(input("Enter Resting Blood Pressure (e.g. 120): "))
chol = float(input("Enter Cholesterol (e.g. 200): "))
fbs = float(input("Fasting Blood Sugar > 120? (1=Yes, 0=No): "))
restecg = float(input("Enter Resting ECG (0-2): "))
thalach = float(input("Enter Max Heart Rate (e.g. 150): "))
exang = float(input("Exercise Induced Angina (1=Yes, 0=No): "))
oldpeak = float(input("Enter Oldpeak (e.g. 1.5): "))
slope = float(input("Enter Slope (0-2): "))
ca = float(input("Enter CA (0-3): "))
thal = float(input("Enter Thal (0-3): "))

# Make prediction
input_data = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs,
                             restecg, thalach, exang, oldpeak,
                             slope, ca, thal]],
                           columns=['age','sex','cp','trestbps','chol',
                                    'fbs','restecg','thalach','exang',
                                    'oldpeak','slope','ca','thal'])

prediction = model.predict(input_data)

print("\n" + "=" * 45)
if prediction[0] == 1:
    print("⚠️  Result: HIGH RISK of Heart Disease")
else:
    print("✅  Result: LOW RISK of Heart Disease")
print("=" * 45)