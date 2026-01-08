from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

# -------------------------
# Load trained model
# -------------------------
model = joblib.load("trained_model/random_forest_risk_model.pkl")
feature_columns = model.feature_names_in_

# -------------------------
# Define input schema
# -------------------------
class ProjectInput(BaseModel):
    Team_Size: int
    Project_Budget_USD: float
    Estimated_Timeline_Months: int
    Complexity_Score: float
    Stakeholder_Count: int

# -------------------------
# Initialize FastAPI
# -------------------------
app = FastAPI(title="Project Risk Prediction API")

@app.get("/")
def root():
    return {"message": "Project Risk Prediction API is running 🚀"}

@app.post("/predict")
def predict_risk(project: ProjectInput):
    # Convert input to dataframe
    df = pd.DataFrame([project.dict()])

    # Add missing columns if model expects them
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0

    df = df[feature_columns]

    # Predict
    pred_class = model.predict(df)[0]
    pred_prob = model.predict_proba(df)[0]
    classes = model.classes_

    return {
        "predicted_risk": pred_class,
        "probabilities": {cls: float(prob) for cls, prob in zip(classes, pred_prob)}
    }
