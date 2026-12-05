# Model Comparison Report

**Problem:** Regression - predict concrete compressive strength (MPa)

**Selection rule:** lowest mean RMSE from 5-fold Cross-Validation on the training set.
The test set is used only once, as a final unbiased estimate.

## Results (sorted by CV RMSE)

| Rank | Run | Model | CV RMSE (mean ± std) | CV R² | Test RMSE | Test R² | Test MAE |
|---|---|---|---|---|---|---|---|
| 1 | xgb_500_lr0.03_d6 | XGBRegressor | 4.701 ± 0.516 | 0.9122 | 4.135 | 0.9427 | 2.550 |
| 2 | xgb_300_lr0.05_d4 | XGBRegressor | 4.782 ± 0.396 | 0.9097 | 4.732 | 0.9249 | 3.254 |
| 3 | xgb_100_lr0.1_d4 | XGBRegressor | 4.948 ± 0.426 | 0.9031 | 4.882 | 0.9201 | 3.386 |
| 4 | rf_100_depth_none | RandomForestRegressor | 5.357 ± 0.521 | 0.8858 | 5.148 | 0.9112 | 3.429 |
| 5 | rf_300_depth_10 | RandomForestRegressor | 5.407 ± 0.490 | 0.8838 | 5.259 | 0.9073 | 3.653 |
| 6 | rf_300_depth_20_leaf2 | RandomForestRegressor | 5.465 ± 0.382 | 0.8817 | 5.382 | 0.9029 | 3.722 |
| 7 | ridge_alpha_1 | Ridge | 10.203 ± 0.152 | 0.5895 | 11.194 | 0.5800 | 8.898 |
| 8 | linear_regression | LinearRegression | 10.203 ± 0.153 | 0.5895 | 11.192 | 0.5801 | 8.896 |
| 9 | ridge_alpha_10 | Ridge | 10.223 ± 0.144 | 0.5878 | 11.227 | 0.5775 | 8.922 |

![Models comparison](figures/models_comparison.png)

## Best model

- **Run:** xgb_500_lr0.03_d6
- **Type:** XGBRegressor
- **CV RMSE:** 4.701 ± 0.516
- **Test RMSE:** 4.135 | **Test R²:** 0.9427
- **MLflow run_id:** `acf1cac6399b4a8091081b1b75a9de35`

## Notes

- Linear models (R² ≈ 0.58) underfit: the relationship between mix components and strength is non-linear.
- Tree-based models (RF, XGBoost) are much better (R² > 0.88 in CV).
- The gap between the top XGBoost runs is smaller than the CV standard deviation, so it is not statistically decisive.
- Possible improvements: wider hyperparameter search (GridSearchCV / Optuna), feature engineering (e.g. water/cement ratio).
