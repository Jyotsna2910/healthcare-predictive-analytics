import streamlit as st
import pandas as pd
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

# Train Diabetes Model
df1 = pd.read_csv("diabetes.csv")
X1 = df1.drop("Outcome", axis=1)
y1 = df1["Outcome"]
X1_train, X1_test, y1_train, y1_test = train_test_split(
    X1, y1, test_size=0.2, random_state=42)
diabetes_model = SVC(kernel="rbf", probability=True)
diabetes_model.fit(X1_train, y1_train)

# Train Heart Disease Model
df2 = pd.read_csv("heart.csv")
X2 = df2.drop("condition", axis=1)
y2 = df2["condition"]
X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y2, test_size=0.2, random_state=42)
heart_model = DecisionTreeClassifier(random_state=42)
heart_model.fit(X2_train, y2_train)
# ----------------------------------------
# PAGE CONFIG
# ----------------------------------------
st.set_page_config(
    page_title="Healthcare Predictive Analytics",
    page_icon="🏥",
    layout="centered"
)

# ----------------------------------------
# MAIN TITLE
# ----------------------------------------
st.title("🏥 Healthcare Predictive Analytics")
st.markdown("### Using Machine Learning")
st.markdown("---")

# ----------------------------------------
# SIDEBAR MENU
# ----------------------------------------
menu = st.sidebar.selectbox(
    "Select Disease",
    ["Home", "Diabetes Prediction", "Heart Disease Prediction"]
)

# ----------------------------------------
# HOME PAGE
# ----------------------------------------
if menu == "Home":
    st.markdown("## 👋 Welcome!")
    st.markdown("""
    This system predicts disease risk based on 
    your health parameters using Machine Learning.
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.info("""
        ### 🩺 Diabetes Prediction
        - Algorithm: SVM
        - Accuracy: 77%
        - Dataset: 768 patients
        """)

    with col2:
        st.error("""
        ### ❤️ Heart Disease
        - Algorithm: Decision Tree
        - Accuracy: 77%
        - Dataset: 303 patients
        """)

    st.markdown("---")
    st.markdown("**👈 Select a disease from the sidebar to start!**")
    st.markdown("Developed by **Jyotsna Patra**")

# ----------------------------------------
# DIABETES PREDICTION PAGE
# ----------------------------------------
elif menu == "Diabetes Prediction":
    st.markdown("## 🩺 Diabetes Prediction")
    st.markdown("Enter your health details below:")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input("Pregnancies", 0, 20, 1)
        glucose = st.number_input("Glucose", 0, 300, 120)
        blood_pressure = st.number_input("Blood Pressure", 0, 200, 70)
        skin_thickness = st.number_input("Skin Thickness", 0, 100, 20)

    with col2:
        insulin = st.number_input("Insulin", 0, 900, 80)
        bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
        dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
        age = st.number_input("Age", 1, 120, 25)

    st.markdown("---")

    if st.button("🔍 Predict Diabetes", use_container_width=True):
        input_data = pd.DataFrame([[pregnancies, glucose, blood_pressure,
                                     skin_thickness, insulin, bmi, dpf, age]],
                                   columns=['Pregnancies', 'Glucose',
                                            'BloodPressure', 'SkinThickness',
                                            'Insulin', 'BMI',
                                            'DiabetesPedigreeFunction', 'Age'])
        prediction = diabetes_model.predict(input_data)

        if prediction[0] == 1:
            st.error("⚠️ HIGH RISK of Diabetes!")
            st.markdown("Please consult a doctor immediately.")
        else:
            st.success("✅ LOW RISK of Diabetes!")
            st.markdown("Keep maintaining a healthy lifestyle!")

# ----------------------------------------
# HEART DISEASE PREDICTION PAGE
# ----------------------------------------
elif menu == "Heart Disease Prediction":
    st.markdown("## ❤️ Heart Disease Prediction")
    st.markdown("Enter your health details below:")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 1, 120, 45)
        sex = st.selectbox("Sex", ["Male", "Female"])
        cp = st.number_input("Chest Pain Type (0-3)", 0, 3, 0)
        trestbps = st.number_input("Resting Blood Pressure", 0, 250, 120)
        chol = st.number_input("Cholesterol", 0, 600, 200)
        fbs = st.selectbox("Fasting Blood Sugar > 120", ["No", "Yes"])
        restecg = st.number_input("Resting ECG (0-2)", 0, 2, 0)

    with col2:
        thalach = st.number_input("Max Heart Rate", 0, 250, 150)
        exang = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
        oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0)
        slope = st.number_input("Slope (0-2)", 0, 2, 1)
        ca = st.number_input("CA (0-3)", 0, 3, 0)
        thal = st.number_input("Thal (0-3)", 0, 3, 2)

    st.markdown("---")

    if st.button("🔍 Predict Heart Disease", use_container_width=True):
        sex_val = 1 if sex == "Male" else 0
        fbs_val = 1 if fbs == "Yes" else 0
        exang_val = 1 if exang == "Yes" else 0

        input_data = pd.DataFrame([[age, sex_val, cp, trestbps, chol,
                                     fbs_val, restecg, thalach, exang_val,
                                     oldpeak, slope, ca, thal]],
                                   columns=['age', 'sex', 'cp', 'trestbps',
                                            'chol', 'fbs', 'restecg',
                                            'thalach', 'exang', 'oldpeak',
                                            'slope', 'ca', 'thal'])
        prediction = heart_model.predict(input_data)

        if prediction[0] == 1:
            st.error("⚠️ HIGH RISK of Heart Disease!")
            st.markdown("Please consult a cardiologist immediately.")
        else:
            st.success("✅ LOW RISK of Heart Disease!")
            st.markdown("Keep maintaining a healthy lifestyle!")