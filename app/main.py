
from fastapi import FastAPI
from app.schemas import ConcreteInput, PredictionResponse
from src.load_model import load_champion_model, predict as run_prediction

app = FastAPI(
    title="Concrete Strength Prediction API",
    description="API for predicting concrete compressive strength using a trained ML model",
    version="1.0.0"
)

# Load the trained model
model = load_champion_model()


@app.get("/")
def home():
    return {
        "message": "Concrete Strength Prediction API is running!",
        "status": "OK"
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(data: ConcreteInput):
    prediction = run_prediction(model, [data.model_dump()])[0]

    return PredictionResponse(
        predicted_compressive_strength_mpa=prediction
    )

