from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, predict

MODEL_PATH = "classifier.joblib"

app = FastAPI(title="Churn Prediction API")

# Chargement du modèle au démarrage
model = load_model(MODEL_PATH)
print("Model loaded from", MODEL_PATH)


class ChurnFeatures(BaseModel):
    CreditScore: float
    Gender: int  # 0 = Female, 1 = Male
    Age: float
    Tenure: float
    Balance: float
    NumOfProducts: float
    HasCrCard: float
    IsActiveMember: float
    EstimatedSalary: float

    model_config = {
        "json_schema_extra": {
            "example": {
                "CreditScore": 400,
                "Gender": 1,
                "Age": 55,
                "Tenure": 2,
                "Balance": 150000,
                "NumOfProducts": 1,
                "HasCrCard": 1,
                "IsActiveMember": 0,
                "EstimatedSalary": 50000,
            }
        }
    }


@app.post("/predict")
def predict_route(features: ChurnFeatures):
    """
    Effectue une prédiction de churn en fonction des caractéristiques fournies.
    Args: features (ChurnFeatures): caractéristiques du client.
    Returns: dict: {"prediction": 0 ou 1} (1 = le client quittera la banque).
    Raises: HTTPException: si une erreur survient pendant la prédiction.
    """
    try:
        values = [
            features.CreditScore,
            features.Gender,
            features.Age,
            features.Tenure,
            features.Balance,
            features.NumOfProducts,
            features.HasCrCard,
            features.IsActiveMember,
            features.EstimatedSalary,
        ]
        result = predict(model, values)
        return {"prediction": int(result[0])}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))