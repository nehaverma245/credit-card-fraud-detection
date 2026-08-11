# Credit Card Fraud Detection Website

A Flask web dashboard built around the Logistic Regression fraud-detection pipeline from the supplied notebook.

## Included
- Interactive fraud detection form
- Risk score and prediction result
- Model performance dashboard
- Responsive dark UI
- Trained `fraud_model.joblib`
- API endpoint: `POST /predict`

## Run locally

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
python app.py
```

Open: http://127.0.0.1:5000

## Important
The model expects the same 30 input features used by the notebook:
`Time`, `V1` ... `V28`, and `Amount`.

The V1–V28 fields are anonymized PCA-derived transaction features in the original dataset, so they normally come from an already-transformed transaction record rather than being manually entered by a customer.

The dashboard metrics shown are from the trained test split used for this project.
