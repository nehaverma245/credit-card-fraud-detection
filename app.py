from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin

app = Flask(__name__)

class IQRClipper(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        X = np.asarray(X)
        self.q1_ = np.percentile(X, 25, axis=0)
        self.q3_ = np.percentile(X, 75, axis=0)
        self.iqr_ = self.q3_ - self.q1_
        return self

    def transform(self, X):
        X = np.asarray(X)
        lower = self.q1_ - 1.5 * self.iqr_
        upper = self.q3_ + 1.5 * self.iqr_
        return np.clip(X, lower, upper)

model = joblib.load("fraud_model.joblib")

FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

MODEL_METRICS = {
    "accuracy": 0.9747294963521658,
    "balanced_accuracy": 0.924291576587583,
    "precision": 0.05514950166112957,
    "recall": 0.8736842105263158,
    "f1": 0.10375,
    "roc_auc": 0.962011912271721,
    "pr_auc": 0.6705042691270853,
    "best_c": 1,
    "cv_pr_auc": 0.7556629358747148
}

@app.route("/")
def index():
    return render_template("index.html", metrics=MODEL_METRICS)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        row = {}
        for feature in FEATURES:
            value = data.get(feature, 0)
            row[feature] = float(value) if value not in ("", None) else 0.0

        X = pd.DataFrame([row], columns=FEATURES)
        probability = float(model.predict_proba(X)[0, 1])
        prediction = int(probability >= 0.5)

        return jsonify({
            "success": True,
            "prediction": prediction,
            "label": "Fraudulent Transaction" if prediction else "Legitimate Transaction",
            "probability": probability,
            "risk": "High" if probability >= 0.5 else ("Medium" if probability >= 0.2 else "Low")
        })
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400

@app.route("/health")
def health():
    return {"status": "ok", "model": "loaded"}

if __name__ == "__main__":
    app.run(debug=True)
