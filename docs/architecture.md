# Project Architecture

## Concrete Strength Prediction – Production ML API & MLOps Pipeline

The following diagram illustrates the end-to-end workflow of the project, from data ingestion and model training to model serving through FastAPI.

```mermaid
flowchart TD
    A["UCI Concrete Strength Dataset"] --> B["Data Loading"]
    B --> C["Data Cleaning & Preprocessing"]
    C --> D["Feature Engineering"]
    D --> E["Model Training"]
    E --> F["Model Evaluation"]
    F --> G["MLflow Tracking"]
    G --> H["MLflow Model Registry"]
    H --> I["Champion Model"]
    I --> J["Model Loading"]
    J --> K["FastAPI Prediction API"]
    L["User / Client"] --> M["JSON Input"]
    M --> K
    K --> N["Input Validation - Pydantic"]
    N --> O["Prediction"]
    O --> P["JSON Response - MPa"]
    P --> L
    Q["Automated Tests - Pytest"] --> R["GitHub Actions CI"]
    R --> S["Build & Test Verification"]
```

## Main Components

1. **Data Layer:** Loads and prepares the concrete strength dataset.
2. **ML Pipeline:** Trains and evaluates machine learning models.
3. **MLflow:** Tracks experiments and manages registered model versions.
4. **Model Serving:** Loads the selected champion model for predictions.
5. **FastAPI:** Provides the prediction endpoint and validates input data.
6. **Testing & CI:** Runs automated tests to verify project functionality.

## Prediction Workflow

1. The client sends concrete composition values as JSON.
2. FastAPI validates the input using Pydantic.
3. The loaded champion model receives the input features.
4. The model predicts concrete compressive strength.
5. The API returns the prediction in MPa.
