from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("alz_best_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_names = joblib.load("feature_names.pkl")

# 🔹 Add feature descriptions / ranges
feature_info = {
    "Age": "0–100 (years)",
    "Gender": "0 = Male, 1 = Female",
    "Ethnicity": "0–4 (coded categories)",
    "EducationLevel": "0 = None, 1 = Primary, 2 = Secondary, 3 = Higher",
    "BMI": "15–40",
    "Smoking": "0 = No, 1 = Yes",
    "AlcoholConsumption": "0 = No, 1 = Yes",
    "PhysicalActivity": "0 = Low, 1 = Moderate, 2 = High",
    "DietQuality": "0 = Poor, 1 = Average, 2 = Good",
    "SleepQuality": "0 = Poor, 1 = Average, 2 = Good",
    "FamilyHistoryAlzheimers": "0 = No, 1 = Yes",
    "Diabetes": "0 = No, 1 = Yes",
    "Hypertension": "0 = No, 1 = Yes",
    "Depression": "0 = No, 1 = Yes",
    "MMSE": "0–30 (cognitive score)",
    "FunctionalAssessment": "0–10",
    "MemoryComplaints": "0 = No, 1 = Yes",
    "Confusion": "0 = No, 1 = Yes",
    "Disorientation": "0 = No, 1 = Yes",
    "PersonalityChanges": "0 = No, 1 = Yes",
    "Forgetfulness": "0 = No, 1 = Yes"
}

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    recommendation = None

    if request.method == "POST":
        input_data = {}
        for feature in feature_names:
            input_data[feature] = float(request.form.get(feature, 0))

        df_input = pd.DataFrame([input_data])
        df_scaled = scaler.transform(df_input)

        pred = model.predict(df_scaled)[0]
        proba = model.predict_proba(df_scaled)[0][1]

        if proba >= 0.75:
            recommendation = "Very High Risk – urgent neurologist consultation"
        elif proba >= 0.5:
            recommendation = "High Risk – neurologist consultation advised"
        elif proba >= 0.3:
            recommendation = "Moderate Risk – monitor symptoms"
        else:
            recommendation = "Low Risk – healthy lifestyle"

        prediction = "Alzheimer Detected" if pred == 1 else "No Alzheimer"
        probability = round(proba * 100, 2)

    return render_template(
        "index.html",
        feature_names=feature_names,
        feature_info=feature_info,
        prediction=prediction,
        probability=probability,
        recommendation=recommendation
    )

if __name__ == "__main__":
    app.run(debug=True)