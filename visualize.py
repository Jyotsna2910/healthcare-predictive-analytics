import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("diabetes.csv")

# ----------------------------------------
# GRAPH 1 - Diabetic vs Non-Diabetic Count
# ----------------------------------------
plt.figure(figsize=(6, 4))
sns.countplot(x="Outcome", data=df, palette="Set2")
plt.title("Diabetic vs Non-Diabetic Count")
plt.xticks([0, 1], ["Not Diabetic", "Diabetic"])
plt.xlabel("Outcome")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("graph1_count.png")
plt.show()
print("✅ Graph 1 saved!")

# ----------------------------------------
# GRAPH 2 - Glucose vs Outcome
# ----------------------------------------
plt.figure(figsize=(6, 4))
sns.boxplot(x="Outcome", y="Glucose", data=df, palette="Set3")
plt.title("Glucose Level vs Diabetes")
plt.xticks([0, 1], ["Not Diabetic", "Diabetic"])
plt.tight_layout()
plt.savefig("graph2_glucose.png")
plt.show()
print("✅ Graph 2 saved!")

# ----------------------------------------
# GRAPH 3 - Age vs Outcome
# ----------------------------------------
plt.figure(figsize=(6, 4))
sns.boxplot(x="Outcome", y="Age", data=df, palette="coolwarm")
plt.title("Age vs Diabetes")
plt.xticks([0, 1], ["Not Diabetic", "Diabetic"])
plt.tight_layout()
plt.savefig("graph3_age.png")
plt.show()
print("✅ Graph 3 saved!")

# ----------------------------------------
# GRAPH 4 - BMI vs Outcome
# ----------------------------------------
plt.figure(figsize=(6, 4))
sns.boxplot(x="Outcome", y="BMI", data=df, palette="pastel")
plt.title("BMI vs Diabetes")
plt.xticks([0, 1], ["Not Diabetic", "Diabetic"])
plt.tight_layout()
plt.savefig("graph4_bmi.png")
plt.show()
print("✅ Graph 4 saved!")

print("\n✅ All graphs saved in your project folder!")

# ----------------------------------------
# HEART DISEASE GRAPHS
# ----------------------------------------
df_heart = pd.read_csv("heart.csv")

# GRAPH 5 - Heart Disease Count
plt.figure(figsize=(6, 4))
sns.countplot(x="condition", data=df_heart, palette="Set1")
plt.title("Heart Disease vs Normal Count")
plt.xticks([0, 1], ["No Disease", "Heart Disease"])
plt.xlabel("Condition")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("graph5_heart_count.png")
plt.show()
print("✅ Graph 5 saved!")

# GRAPH 6 - Age vs Heart Disease
plt.figure(figsize=(6, 4))
sns.boxplot(x="condition", y="age", data=df_heart, palette="coolwarm")
plt.title("Age vs Heart Disease")
plt.xticks([0, 1], ["No Disease", "Heart Disease"])
plt.tight_layout()
plt.savefig("graph6_heart_age.png")
plt.show()
print("✅ Graph 6 saved!")

# GRAPH 7 - Cholesterol vs Heart Disease
plt.figure(figsize=(6, 4))
sns.boxplot(x="condition", y="chol", data=df_heart, palette="Set3")
plt.title("Cholesterol vs Heart Disease")
plt.xticks([0, 1], ["No Disease", "Heart Disease"])
plt.tight_layout()
plt.savefig("graph7_heart_chol.png")
plt.show()
print("✅ Graph 7 saved!")

# GRAPH 8 - Max Heart Rate vs Heart Disease
plt.figure(figsize=(6, 4))
sns.boxplot(x="condition", y="thalach", data=df_heart, palette="pastel")
plt.title("Max Heart Rate vs Heart Disease")
plt.xticks([0, 1], ["No Disease", "Heart Disease"])
plt.tight_layout()
plt.savefig("graph8_heart_rate.png")
plt.show()
print("✅ Graph 8 saved!")

print("\n✅ All Heart Disease graphs saved!")