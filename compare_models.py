import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

def compare_models(csv_file, target_col, title, save_name):
    df = pd.read_csv(csv_file)
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Random Forest"       : RandomForestClassifier(n_estimators=100, random_state=42),
        "Logistic Regression" : LogisticRegression(max_iter=1000),
        "SVM"                 : SVC(),
        "KNN"                 : KNeighborsClassifier(n_neighbors=5),
        "Decision Tree"       : DecisionTreeClassifier(random_state=42)
    }

    print("=" * 50)
    print(f"   📊 {title}")
    print("=" * 50)

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results[name] = round(acc * 100, 2)
        print(f"{name:25} → Accuracy: {round(acc * 100, 2)}%")

    best_model = max(results, key=results.get)
    print(f"\n🏆 Best Model   : {best_model}")
    print(f"🎯 Best Accuracy: {results[best_model]}%")
    print("=" * 50)

    # Plot
    plt.figure(figsize=(10, 6))
    colors = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12", "#9b59b6"]
    bars = plt.bar(results.keys(), results.values(), color=colors, width=0.5)

    for bar, acc in zip(bars, results.values()):
        plt.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.5,
                 f"{acc}%",
                 ha="center", va="bottom",
                 fontweight="bold", fontsize=11)

    plt.title(f"ML Model Accuracy Comparison - {title}",
              fontsize=14, fontweight="bold")
    plt.xlabel("Models", fontsize=12)
    plt.ylabel("Accuracy (%)", fontsize=12)
    plt.ylim(0, 100)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(save_name)
    plt.show()
    print(f"✅ Graph saved as {save_name}\n")

# Compare both diseases
compare_models("diabetes.csv", "Outcome",
               "Diabetes Prediction", "model_comparison.png")

compare_models("heart.csv", "condition",
               "Heart Disease Prediction", "model_comparison_heart.png")