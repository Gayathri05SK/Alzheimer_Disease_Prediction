from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load best model and scaler
model = joblib.load("alz_best_model.pkl")

try:
    scaler = joblib.load("scaler.pkl")
    use_scaler = True
except:
    use_scaler = False

@app.route('/')
def home():
    return "Alzheimer Prediction API (Best Model) Running"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    features = np.array(list(data.values())).reshape(1, -1)

    if use_scaler:
        features = scaler.transform(features)

    prediction = model.predict(features)[0]

    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(features)[0][1]
    else:
        prob = 0.0      
    if prob >= 0.75:
        risk = "Very High Risk"
        recommendation = "Urgent neurologist referral and MRI scan required"
    elif prob >= 0.5:
        risk = "High Risk"
        recommendation = "Neurologist consultation recommended"
    elif prob >= 0.3:
        risk = "Moderate Risk"
        recommendation = "Monitor symptoms and advise lifestyle modification"
    else:
        risk = "Low Risk"
        recommendation = "Routine screening and healthy lifestyle advised"

    return jsonify({
        "Prediction": int(prediction),
        "RiskProbability": round(prob * 100, 2),
        "RiskLevel": risk,
        "Recommendation": recommendation
    })

if __name__ == "__main__":
    app.run(debug=True)