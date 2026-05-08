import pickle
import pandas as pd
import numpy as np

# Load the saved model
with open("diabetes_model.pkl", "rb") as f:
    model = pickle.load(f)

print("=" * 40)
print("   🏥 HEALTHCARE PREDICTIVE ANALYTICS - DIABETES")
print("=" * 40)

# Take input from user
pregnancies = float(input("Enter Pregnancies (e.g. 2): "))
glucose = float(input("Enter Glucose level (e.g. 120): "))
blood_pressure = float(input("Enter Blood Pressure (e.g. 70): "))
skin_thickness = float(input("Enter Skin Thickness (e.g. 20): "))
insulin = float(input("Enter Insulin level (e.g. 80): "))
bmi = float(input("Enter BMI (e.g. 25.5): "))
dpf = float(input("Enter Diabetes Pedigree Function (e.g. 0.5): "))
age = float(input("Enter Age (e.g. 22): "))

# Make prediction
input_data = pd.DataFrame([[pregnancies, glucose, blood_pressure,
                         skin_thickness, insulin, bmi, dpf, age]],
                         columns=['Pregnancies','Glucose','BloodPressure',
                                  'SkinThickness','Insulin','BMI',
                                  'DiabetesPedigreeFunction','Age'])
prediction = model.predict(input_data)

print("\n" + "=" * 40)
if prediction[0] == 1:
    print("⚠️  Result: HIGH RISK of Diabetes")
else:
    print("✅  Result: LOW RISK of Diabetes")
print("=" * 40)