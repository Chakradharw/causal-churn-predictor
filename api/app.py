"""
app.py
------
FastAPI endpoint for churn prediction.
Deploy to AWS Lambda via Mangum or run locally with uvicorn.

Run locally:
    uvicorn api.app:app --reload --port 8000

Test:
    curl -X POST http://localhost:8000/predict \
      -H "Content-Type: application/json" \
      -d '{"tenure": 24, "MonthlyCharges": 65.0, "TotalCharges": 1560.0, "Contract": 1, "InternetService": 2}'
"""

import pickle
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from mangum import Mangum

app = FastAPI(title="Churn Predictor API", version="1.0.0")


# ----- Load model at startup -----
try:
    with open("model.pkl", "rb") as f:
        MODEL = pickle.load(f)
    FEATURE_NAMES = MODEL.feature_names_in_.tolist()
except FileNotFoundError:
    MODEL = None
    FEATURE_NAMES = []


# ----- Request/Response schemas -----
class CustomerFeatures(BaseModel):
    tenure: float
    MonthlyCharges: float
    TotalCharges: float
    Contract: int           # 0=Month-to-month, 1=One year, 2=Two year
    InternetService: int    # 0=DSL, 1=Fiber optic, 2=No
    SeniorCitizen: int = 0
    Partner: int = 0
    Dependents: int = 0
    PhoneService: int = 1
    PaperlessBilling: int = 1
    PaymentMethod: int = 0


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_flag: bool
    risk_level: str


# ----- Endpoints -----
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(data: CustomerFeatures):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training first.")

    features = np.array([[
        data.tenure, data.MonthlyCharges, data.TotalCharges,
        data.Contract, data.InternetService, data.SeniorCitizen,
        data.Partner, data.Dependents, data.PhoneService,
        data.PaperlessBilling, data.PaymentMethod
    ]])

    proba = float(MODEL.predict_proba(features)[0][1])
    risk = "High" if proba > 0.7 else "Medium" if proba > 0.4 else "Low"

    return PredictionResponse(
        churn_probability=round(proba, 4),
        churn_flag=proba > 0.5,
        risk_level=risk,
    )


# AWS Lambda handler
handler = Mangum(app)
