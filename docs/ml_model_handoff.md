# ML Model Handoff (for the API)

## Summary
- **Problem:** Regression, predict concrete compressive strength (MPa)
- **Model:** XGBoost inside an sklearn Pipeline (StandardScaler + XGBRegressor)
- **Performance (test set):** R² ≈ 0.94, RMSE ≈ 4.1 MPa, MAE ≈ 2.6 MPa
- **Location:** `models/champion/` (self-contained, no MLflow server needed)
- **Metadata:** `models/model_info.json`

## Usage
```python
import sys
sys.path.insert(0, "src")
from load_model import load_champion_model, predict, load_model_info

model = load_champion_model()      # load ONCE at API startup
info = load_model_info()           # name, version, metrics, feature ranges

predict(model, [{
    "cement": 540.0, "blast_furnace_slag": 0.0, "fly_ash": 0.0, "water": 162.0,
    "superplasticizer": 2.5, "coarse_aggregate": 1040.0,
    "fine_aggregate": 676.0, "age": 28,
}])  # -> [77.96...]  (MPa)
```
Run from the project root.

## Input (8 features, raw values, in kg/m³ except age in days)
`cement, blast_furnace_slag, fly_ash, water, superplasticizer, coarse_aggregate, fine_aggregate, age`

- Send raw values: preprocessing (scaling) is already inside the model.
- Valid ranges per feature are in `models/model_info.json` -> `feature_ranges`
  (useful for Pydantic validation).

## Output
One float per sample, compressive strength in MPa.

## Tests
```
python -m pytest tests/test_model_loading.py
```

## Updating the model
```
python src/train.py
python src/evaluate.py
python src/mlflow_tracking.py
python src/load_model.py --export
```
Then commit `models/`.
