from pathlib import Path
import joblib
import pandas as pd
from tensorflow import keras

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

# Loaded ONCE when the server starts, not on every request
model = keras.models.load_model(MODEL_DIR / "churn_model.keras")
scaler = joblib.load(MODEL_DIR / "scaler.pkl")
columns = joblib.load(MODEL_DIR / "columns.pkl")

BINARY = ["Partner", "Dependents", "PhoneService", "MultipleLines", "OnlineSecurity",
          "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
          "StreamingMovies", "PaperlessBilling"]
ONEHOT = ["InternetService", "Contract", "PaymentMethod"]
NUM = ["tenure", "MonthlyCharges", "TotalCharges"]


def preprocess(raw: dict) -> pd.DataFrame:
    row = {}
    for c in BINARY:
        row[c] = 1 if raw[c] == "Yes" else 0
    row["gender"] = 1 if raw["gender"] == "Male" else 0
    row["SeniorCitizen"] = int(raw["SeniorCitizen"])
    for c in NUM:
        row[c] = float(raw[c])
    for c in ONEHOT:
        row[f"{c}_{raw[c]}"] = 1
    df_row = pd.DataFrame([row])
    df_row = df_row.reindex(columns=columns, fill_value=0)
    df_row[NUM] = scaler.transform(df_row[NUM])
    return df_row.astype("float32")

def risk_level(p: float) -> str:
    if p < 0.3:
        return "Low"
    elif p < 0.6:
        return "Medium"
    return "High"


def retention_action(raw: dict, p: float) -> str:
    if p < 0.3:
        return "No action needed. Keep the customer engaged."
    actions = []
    if raw["Contract"] == "Month-to-month":
        actions.append("Offer a discounted 1-year contract")
    if raw["InternetService"] != "No" and raw["TechSupport"] == "No":
        actions.append("Offer free tech support for 3 months")
    if raw["InternetService"] != "No" and raw["OnlineSecurity"] == "No":
        actions.append("Offer a free online security trial")
    if float(raw["MonthlyCharges"]) > 80:
        actions.append("Offer a cheaper plan or loyalty discount")
    return "; ".join(actions) if actions else "Contact the customer with a personalized retention offer."


def predict_churn(raw: dict) -> dict:
    p = float(model.predict(preprocess(raw), verbose=0)[0][0])
    return {
        "churn_probability": round(p, 3),
        "prediction": "Churn" if p >= 0.5 else "Not churn",
        "risk_level": risk_level(p),
        "retention_action": retention_action(raw, p),
    }