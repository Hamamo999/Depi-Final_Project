# Deployment Guide

## 1. Overview

This guide explains how to set up and run the Concrete Strength Prediction API locally.

The project uses FastAPI to serve predictions from a trained XGBoost model.

## 2. Requirements

- Python 3.12.10
- pip
- Git
- Conda (recommended for environment management)

## 3. Environment Setup

Create and activate the Conda environment:

```bash
conda create -n env_churn312 python=3.12.10 -y
conda activate env_churn312
```

## 4. Install Dependencies

From the project root directory, run:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Run the API

Start the FastAPI application:

```bash
python -m uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

## 6. API Documentation

FastAPI provides interactive API documentation through Swagger UI:

```text
http://127.0.0.1:8000/docs
```

Use the `POST /predict` endpoint to submit concrete mixture features and receive a predicted compressive strength in MPa.

## 7. Run Tests

Run the automated test suite:

```bash
python -m pytest tests/ -v
```

The tests cover model loading, prediction behavior, and API endpoints.

## 8. Model Information

The API loads the champion model from:

```text
models/champion/
```

Model metadata is available in:

```text
models/model_info.json
```

The model includes its preprocessing pipeline, so API requests must contain raw feature values.

## 9. Notes

- Run commands from the project root directory.
- Make sure all dependencies are installed before starting the API.
- The trained model artifacts must
