# Concrete Strength Prediction – Production ML API & MLOps Pipeline

## 1. Project Overview

This project implements an end-to-end Machine Learning and MLOps pipeline for predicting the compressive strength of concrete based on its material composition and age.

The project covers the complete machine learning workflow, including data ingestion, preprocessing, model training, experiment tracking, model evaluation, model registration, and deployment through a REST API built with FastAPI.

The trained model predicts concrete compressive strength in Megapascals (MPa).

## 2. Project Objectives

- Build a complete machine learning pipeline for concrete strength prediction.
- Automate data ingestion and organize raw and processed datasets.
- Train and evaluate multiple regression models.
- Track experiments and metrics using MLflow.
- Register the selected model and assign it a Champion alias.
- Export the trained model for local inference.
- Deploy the model through a FastAPI application.
- Validate API inputs and return prediction results in JSON format.

## 3. Dataset

The project uses the Concrete Compressive Strength dataset from the UCI Machine Learning Repository.

- **Source:** [UCI Machine Learning Repository – Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)
- **Number of instances:** 1,030
- **Input features:** 8
- **Target variable:** Compressive Strength (MPa)
- **Problem type:** Regression

### Input Features

| Feature            | Description                 |
| ------------------ | --------------------------- |
| Cement             | Cement quantity             |
| Blast Furnace Slag | Blast furnace slag quantity |
| Fly Ash            | Fly ash quantity            |
| Water              | Water quantity              |
| Superplasticizer   | Superplasticizer quantity   |
| Coarse Aggregate   | Coarse aggregate quantity   |
| Fine Aggregate     | Fine aggregate quantity     |
| Age                | Concrete age in days        |

## 4. Project Architecture

The project follows an end-to-end ML workflow:

1. **Data Ingestion:** Download and validate the dataset.
2. **Data Processing:** Prepare and clean the data for training.
3. **Model Training:** Train and compare multiple regression models.
4. **Experiment Tracking:** Log parameters, metrics, and model artifacts using MLflow.
5. **Model Evaluation:** Evaluate models using cross-validation and test-set metrics.
6. **Model Registration:** Register the selected model and assign the Champion alias.
7. **Model Export:** Export the Champion model for local inference.
8. **API Deployment:** Serve predictions through a FastAPI application.

## 5. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- MLflow
- FastAPI
- Uvicorn
- Pydantic
- Matplotlib and Seaborn
- Pytest

## 6. Project Structure

```text
Productions-ML-API-MLOps-pipeline/
│
├── app/
│   ├── main.py
│   ├── schemas.py
│   └── templates/
│       └── index.html
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   ├── data_docs.md
│   └── ml_model_handoff.md
│
├── models/
│   ├── champion/
│   └── model_info.json
│
├── notebooks/
├── reports/
├── src/
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── load_model.py
│   ├── mlflow_tracking.py
│   └── train.py
│
├── tests/
│   └── test_model_loading.py
│
├── requirements.txt
└── runtime.txt
```

## 7. Installation and Setup

### Prerequisites

- Python 3.12.10 (specified in `runtime.txt`).
- Conda or another Python environment manager.
- Git.

### Clone the Repository

```bash
git clone https://github.com/AhmedHassabou/Productions-ML-API-MLOps-pipeline.git

cd Productions-ML-API-MLOps-pipeline
```

### Create and Activate the Environment

```bash
conda create -n concrete_env python=3.12.10 -y

conda activate concrete_env
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

## 8. Running the ML Pipeline

Run the following commands from the project root directory.

### Step 1: Data Ingestion

```bash
python src/data_loader.py
```

Downloads the dataset from UCI and stores the raw data and dataset metadata.

### Step 2: Model Training

```bash
python src/train.py
```

Trains and evaluates multiple regression models, performs cross-validation, and logs experiment results using MLflow.

### Step 3: Model Evaluation

```bash
python src/evaluate.py
```

Generates model comparison results and evaluation reports.

### Step 4: Model Registration

```bash
python src/mlflow_tracking.py
```

Registers the selected model in MLflow Model Registry and assigns the `champion` alias.

### Step 5: Export the Champion Model

```bash
python src/load_model.py --export
```

Exports the registered Champion model into the local `models/champion/` directory and generates model metadata.

## 9. Running the FastAPI Application

Start the API from the project root:

```bash
python -m uvicorn app.main:app --reload
```

The application will be available at:

- **Application:** http://127.0.0.1:8000
- **Swagger UI:** http://127.0.0.1:8000/docs

## 10. API Usage

### Prediction Endpoint

**Endpoint:** `/predict`

**Method:** `POST`

**Content-Type:** `application/json`

### Example Request

```json
{
  "cement": 540,
  "blast_furnace_slag": 0,
  "fly_ash": 0,
  "water": 162,
  "superplasticizer": 2.5,
  "coarse_aggregate": 1040,
  "fine_aggregate": 676,
  "age": 28
}
```

### Example Response

```json
{
  "predicted_compressive_strength_mpa": 77.96116638183594,
  "unit": "MPa"
}
```

The API validates input values using Pydantic before passing the data to the trained model.

The preprocessing pipeline, including StandardScaler, is already included in the saved model. Therefore, raw input values should be sent to the API.

## 11. Testing

Run the model loading and prediction tests using:

```bash
python -m pytest tests/test_model_loading.py
```

The tests check model loading, prediction output, batch prediction, and model metadata.

## 12. Documentation

Additional project documentation is available in the `docs/` directory:

- `data_docs.md`: Dataset source, description, and data dictionary.
- `ml_model_handoff.md`: Model details, performance information, and model usage instructions.

## 13. Project Status

The FastAPI application has been launched and the prediction endpoint has been tested successfully.

A sample request returned HTTP `200 OK` with a predicted concrete compressive strength of approximately `77.96 MPa`.

---

**Project:** Concrete Strength Prediction – Production ML API & MLOps Pipeline  
**Task:** Regression  
**Target:** Concrete Compressive Strength (MPa)
