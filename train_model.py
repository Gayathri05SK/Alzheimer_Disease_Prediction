import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
import joblib

# =========================
# Load Dataset
# =========================
df = pd.read_excel("alzheimers_disease_data.xlsx")

# Remove non-numeric columns
df = df.select_dtypes(include=[np.number])

if "Diagnosis" not in df.columns:
    raise ValueError("Diagnosis column not found!")


X = df.drop("Diagnosis", axis=1)
y = df["Diagnosis"]

feature_names = X.columns.tolist()
joblib.dump(feature_names, "feature_names.pkl")


# =========================
# Train Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# Scaling (important for SVM & KNN)
# =========================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# Define Models
# =========================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Support Vector Machine": SVC(probability=True),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Gradient Boosting": GradientBoostingClassifier()
}

results = {}

# =========================
# Train & Evaluate Models
# =========================
for name, model in models.items():
    print(f"\nTraining {name}...")

    if name in ["Support Vector Machine", "K-Nearest Neighbors", "Logistic Regression","Gradient Boosting","Random Forest"]:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    results[name] = acc

    print(f"{name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

# =========================
# Choose Best Model
# =========================
best_model_name = max(results, key=results.get)
best_accuracy = results[best_model_name]

print("\n==============================")
print("Best Model:", best_model_name)
print("Best Accuracy:", best_accuracy)
print("==============================")

best_model = models[best_model_name]

# Retrain best model on full data
if best_model_name in ["Support Vector Machine", "K-Nearest Neighbors", "Logistic Regression","Gradient Boosting","Random Forest"]:
    best_model.fit(scaler.fit_transform(X), y)
    joblib.dump(best_model, "alz_best_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
else:
    best_model.fit(X, y)
    joblib.dump(best_model, "alz_best_model.pkl")

print("Best model saved as alz_best_model.pkl")

# =========================
# Predict on full dataset
# =========================
if best_model_name in ["Support Vector Machine", "K-Nearest Neighbors", "Logistic Regression","Gradient Boosting","Random Forest"]:
    predictions = best_model.predict(scaler.transform(X))
else:
    predictions = best_model.predict(X)

df["Prediction"] = predictions

# =========================
# AI-based Probability Recommendation
# =========================
if hasattr(best_model, "predict_proba"):
    if best_model_name in ["Support Vector Machine", "K-Nearest Neighbors", "Logistic Regression","Gradient Boosting","Random Forest"]:
        probs = best_model.predict_proba(scaler.transform(X))[:,1]
    else:
        probs = best_model.predict_proba(X)[:,1]
else:
    probs = np.zeros(len(df))

df["RiskProbability"] = probs

def ai_recommendation(prob):
    if prob >= 0.75:
        return "Very High Risk – urgent neurologist referral and MRI scan required"
    elif prob >= 0.5:
        return "High Risk – neurologist consultation recommended"
    elif prob >= 0.3:
        return "Moderate Risk – monitor symptoms and improve lifestyle"
    else:
        return "Low Risk – routine screening and healthy lifestyle advised"

df["Recommendation"] = df["RiskProbability"].apply(ai_recommendation)

# =========================
# Save Dashboard File
# =========================
df.to_csv("alz_final_dashboard_data.csv", index=False)
print("Dashboard file saved as alz_final_dashboard_data.csv")
