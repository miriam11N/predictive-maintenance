from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd
import joblib
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent))
from utils.feature_engineering import build_features

app = FastAPI(title="Predictive Maintenance API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

models_dir = Path(__file__).resolve().parent / "models"
rf_fault = joblib.load(models_dir / "rf_fault.pkl")
rf_rul = joblib.load(models_dir / "rf_rul.pkl")
feature_cols = joblib.load(models_dir / "feature_cols.pkl")

@app.get("/")
def root():
    return {"message": "Predictive Maintenance API", "status": "running"}

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    equipment_id: str = Form(...)
):
    try:
        df = pd.read_csv(file.file)
        df_eq = df[df["Equipment_ID"] == equipment_id].copy()

        if len(df_eq) == 0:
            return JSONResponse(
                status_code=400,
                content={"error": f"No data for Equipment_ID: {equipment_id}"}
            )

        X = build_features(df_eq)

        for col in feature_cols:
            if col not in X.columns:
                X[col] = 0
        X = X[feature_cols]

        fault_prob = rf_fault.predict_proba(X)[:, 1].tolist()
        rul_pred = rf_rul.predict(X).tolist()

        return {
            "equipment_id": equipment_id,
            "timestamps": df_eq["Timestamp"].astype(str).tolist(),
            "fault_prob": fault_prob,
            "rul_pred": rul_pred
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
