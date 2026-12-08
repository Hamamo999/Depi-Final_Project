
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200


def test_predict_endpoint():
    payload = {
        "cement": 540,
        "blast_furnace_slag": 0,
        "fly_ash": 0,
        "water": 162,
        "superplasticizer": 2.5,
        "coarse_aggregate": 1040,
        "fine_aggregate": 676,
        "age": 28
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert "predicted_compressive_strength_mpa" in response.json()


def test_predict_invalid_input():
    payload = {
        "cement": 9999,
        "blast_furnace_slag": 0,
        "fly_ash": 0,
        "water": 162,
        "superplasticizer": 2.5,
        "coarse_aggregate": 1040,
        "fine_aggregate": 676,
        "age": 28
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
