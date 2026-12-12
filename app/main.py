from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from .schemas import CustomerInput, PredictionOutput
from .predict import predict_churn

app = FastAPI(title="Customer Churn Prediction API")
STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC_DIR / "index.html")

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionOutput)
def predict(customer: CustomerInput):
    return predict_churn(customer.model_dump())