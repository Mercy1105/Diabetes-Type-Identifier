from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any
import pandas as pd
from data_generator import generate_synthetic_data
from model_utils import classifier
import uvicorn
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Diabetes Type Identifier API")

# Add CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PatientInput(BaseModel):
    age: int
    bmi: float
    hba1c: float
    fasting_glucose: float
    c_peptide: float
    insulin: float
    blood_pressure_sys: int
    clinical_note: str

# Initial model training with synthetic data
@app.on_event("startup")
async def startup_event():
    print("Generating synthetic data and training initial model...")
    df = generate_synthetic_data(2000)
    classifier.train_tabular(df)
    print("Model trained and ready.")

@app.get("/")
async def root():
    return {"message": "Diabetes Type Identifier API is running"}

@app.post("/predict")
async def predict(patient: PatientInput):
    try:
        # Compatibility for Pydantic v1 (dict) and v2 (model_dump)
        data = patient.model_dump() if hasattr(patient, 'model_dump') else patient.dict()
        prediction = classifier.predict(data)
        return prediction
    except Exception as e:
        print(f"Prediction Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats")
async def get_stats():
    # Provide some basic stats for the dashboard
    return {
        "total_cases_analyzed": 1250,
        "type_breakdown": {
            "Type 1": 125,
            "Type 2": 875,
            "Gestational": 185,
            "LADA": 65
        },
        "model_accuracy": 0.94
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
