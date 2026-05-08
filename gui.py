import tkinter as tk
from tkinter import messagebox
import pickle
import pandas as pd

# ----------------------------------------
# LOAD MODELS
# ----------------------------------------
with open("diabetes_model.pkl", "rb") as f:
    diabetes_model = pickle.load(f)

with open("heart_model.pkl", "rb") as f:
    heart_model = pickle.load(f)

# ----------------------------------------
# MAIN WINDOW
# ----------------------------------------
root = tk.Tk()
root.title("🏥 Healthcare Predictive Analytics")
root.geometry("500x400")
root.configure(bg="#1a1a2e")
root.resizable(False, False)

# ----------------------------------------
# FUNCTIONS
# ----------------------------------------
def open_diabetes():
    root.withdraw()
    diabetes_window()

def open_heart():
    root.withdraw()
    heart_window()

def go_back(window):
    window.destroy()
    root.deiconify()

# ----------------------------------------
# DIABETES WINDOW
# ----------------------------------------
def diabetes_window():
    win = tk.Toplevel()
    win.title("Diabetes Prediction")
    win.geometry("500x550")
    win.configure(bg="#16213e")
    win.resizable(False, False)
    win.protocol("WM_DELETE_WINDOW", lambda: go_back(win))

    tk.Label(win, text="🩺 Diabetes Prediction",
             font=("Arial", 16, "bold"),
             bg="#16213e", fg="#00d4ff").pack(pady=10)

    fields = ["Pregnancies", "Glucose", "Blood Pressure",
              "Skin Thickness", "Insulin", "BMI",
              "Diabetes Pedigree Function", "Age"]

    entries = {}
    for field in fields:
        frame = tk.Frame(win, bg="#16213e")
        frame.pack(pady=3)
        tk.Label(frame, text=f"{field}:",
                 width=28, anchor="w",
                 bg="#16213e", fg="white",
                 font=("Arial", 10)).pack(side=tk.LEFT)
        entry = tk.Entry(frame, width=15,
                        font=("Arial", 10))
        entry.pack(side=tk.LEFT)
        entries[field] = entry

    result_label = tk.Label(win, text="",
                            font=("Arial", 12, "bold"),
                            bg="#16213e")
    result_label.pack(pady=10)

    def predict():
        try:
            values = [float(entries[f].get()) for f in fields]
            input_data = pd.DataFrame([values],
                columns=['Pregnancies','Glucose','BloodPressure',
                         'SkinThickness','Insulin','BMI',
                         'DiabetesPedigreeFunction','Age'])
            prediction = diabetes_model.predict(input_data)
            if prediction[0] == 1:
                result_label.config(
                    text="⚠️ HIGH RISK of Diabetes!",
                    fg="#ff4444")
            else:
                result_label.config(
                    text="✅ LOW RISK of Diabetes!",
                    fg="#00ff88")
        except:
            messagebox.showerror("Error", "Please enter valid values!")

    tk.Button(win, text="🔍 Predict",
              command=predict,
              bg="#00d4ff", fg="black",
              font=("Arial", 11, "bold"),
              width=15, cursor="hand2").pack(pady=5)

    tk.Button(win, text="⬅ Back",
              command=lambda: go_back(win),
              bg="#444", fg="white",
              font=("Arial", 10),
              width=10, cursor="hand2").pack(pady=3)

# ----------------------------------------
# HEART DISEASE WINDOW
# ----------------------------------------
def heart_window():
    win = tk.Toplevel()
    win.title("Heart Disease Prediction")
    win.geometry("500x620")
    win.configure(bg="#16213e")
    win.resizable(False, False)
    win.protocol("WM_DELETE_WINDOW", lambda: go_back(win))

    tk.Label(win, text="❤️ Heart Disease Prediction",
             font=("Arial", 16, "bold"),
             bg="#16213e", fg="#ff6b6b").pack(pady=10)

    fields = ["Age", "Sex (1=Male, 0=Female)",
              "Chest Pain (0-3)", "Resting BP",
              "Cholesterol", "Fasting Blood Sugar (1/0)",
              "Resting ECG (0-2)", "Max Heart Rate",
              "Exercise Angina (1/0)", "Oldpeak",
              "Slope (0-2)", "CA (0-3)", "Thal (0-3)"]

    entries = {}
    for field in fields:
        frame = tk.Frame(win, bg="#16213e")
        frame.pack(pady=2)
        tk.Label(frame, text=f"{field}:",
                 width=28, anchor="w",
                 bg="#16213e", fg="white",
                 font=("Arial", 10)).pack(side=tk.LEFT)
        entry = tk.Entry(frame, width=15,
                        font=("Arial", 10))
        entry.pack(side=tk.LEFT)
        entries[field] = entry

    result_label = tk.Label(win, text="",
                            font=("Arial", 12, "bold"),
                            bg="#16213e")
    result_label.pack(pady=10)

    def predict():
        try:
            values = [float(entries[f].get()) for f in fields]
            input_data = pd.DataFrame([values],
                columns=['age','sex','cp','trestbps','chol',
                         'fbs','restecg','thalach','exang',
                         'oldpeak','slope','ca','thal'])
            prediction = heart_model.predict(input_data)
            if prediction[0] == 1:
                result_label.config(
                    text="⚠️ HIGH RISK of Heart Disease!",
                    fg="#ff4444")
            else:
                result_label.config(
                    text="✅ LOW RISK of Heart Disease!",
                    fg="#00ff88")
        except:
            messagebox.showerror("Error", "Please enter valid values!")

    tk.Button(win, text="🔍 Predict",
              command=predict,
              bg="#ff6b6b", fg="black",
              font=("Arial", 11, "bold"),
              width=15, cursor="hand2").pack(pady=5)

    tk.Button(win, text="⬅ Back",
              command=lambda: go_back(win),
              bg="#444", fg="white",
              font=("Arial", 10),
              width=10, cursor="hand2").pack(pady=3)

# ----------------------------------------
# MAIN MENU
# ----------------------------------------
tk.Label(root,
         text="🏥 Healthcare Predictive Analytics",
         font=("Arial", 16, "bold"),
         bg="#1a1a2e", fg="#00d4ff").pack(pady=30)

tk.Label(root,
         text="Using Machine Learning",
         font=("Arial", 11),
         bg="#1a1a2e", fg="#aaaaaa").pack()

tk.Label(root,
         text="Select Disease to Predict:",
         font=("Arial", 12),
         bg="#1a1a2e", fg="white").pack(pady=20)

tk.Button(root,
          text="🩺  Predict Diabetes",
          command=open_diabetes,
          bg="#00d4ff", fg="black",
          font=("Arial", 12, "bold"),
          width=25, height=2,
          cursor="hand2").pack(pady=10)

tk.Button(root,
          text="❤️  Predict Heart Disease",
          command=open_heart,
          bg="#ff6b6b", fg="black",
          font=("Arial", 12, "bold"),
          width=25, height=2,
          cursor="hand2").pack(pady=10)

tk.Label(root,
         text="Developed by Jyotsna Patra",
         font=("Arial", 9),
         bg="#1a1a2e", fg="#555555").pack(pady=20)

root.mainloop()