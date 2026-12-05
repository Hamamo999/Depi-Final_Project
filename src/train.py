import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from evaluate import (compute_metrics, cross_validate_model,
                      plot_actual_vs_predicted, plot_residuals)
from mlflow_tracking import setup_mlflow, log_run
import shutil

DATA_PATH = "data/processed/concrete_cleaned.csv"
TARGET = "compressive_strength"
RANDOM_STATE = 42
N_SPLITS = 5


def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)


def get_experiments():
    """
    بترجّع قايمة تجارب. كل تجربة = (اسم، كلاس الموديل، Hyperparameters).
    عشان نجرب Hyperparameters جديدة، زوّد سطر هنا بس.
    """
    return [
        ("linear_regression", LinearRegression, {}),
        ("ridge_alpha_1", Ridge, {"alpha": 1.0}),
        ("ridge_alpha_10", Ridge, {"alpha": 10.0}),

        ("rf_100_depth_none", RandomForestRegressor,
         {"n_estimators": 100, "max_depth": None, "random_state": RANDOM_STATE}),
        ("rf_300_depth_10", RandomForestRegressor,
         {"n_estimators": 300, "max_depth": 10, "random_state": RANDOM_STATE}),
        ("rf_300_depth_20_leaf2", RandomForestRegressor,
         {"n_estimators": 300, "max_depth": 20, "min_samples_leaf": 2,
          "random_state": RANDOM_STATE}),

        ("xgb_100_lr0.1_d4", XGBRegressor,
         {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 4,
          "random_state": RANDOM_STATE}),
        ("xgb_300_lr0.05_d4", XGBRegressor,
         {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 4,
          "random_state": RANDOM_STATE}),
        ("xgb_500_lr0.03_d6", XGBRegressor,
         {"n_estimators": 500, "learning_rate": 0.03, "max_depth": 6,
          "subsample": 0.8, "random_state": RANDOM_STATE}),
    ]


if __name__ == "__main__":
    setup_mlflow()
    shutil.rmtree("reports/figures", ignore_errors=True)
    X_train, X_test, y_train, y_test = load_data()

    for run_name, model_cls, hparams in get_experiments():
        # نفس الـ Pipeline لكل الموديلات: scaler ثم الموديل
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", model_cls(**hparams)),
        ])

        # 1) Cross-Validation على الـ Train فقط (لاختيار الموديل)
        cv_metrics = cross_validate_model(model, X_train, y_train, n_splits=N_SPLITS)

        # 2) تدريب نهائي على كل الـ Train ثم تقييم على الـ Test (للتقدير النهائي)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        test_metrics = compute_metrics(y_test, y_pred)
        metrics = {**cv_metrics, **{f"test_{k}": v for k, v in test_metrics.items()}}

        avp = f"reports/figures/{run_name}_actual_vs_pred.png"
        res = f"reports/figures/{run_name}_residuals.png"
        plot_actual_vs_predicted(y_test, y_pred, avp, f"{run_name}: Actual vs Predicted")
        plot_residuals(y_test, y_pred, res, f"{run_name}: Residuals")

        params = {"model_type": model_cls.__name__, "scaler": "StandardScaler",
                  "test_size": 0.2, "random_state": RANDOM_STATE,
                  "cv_folds": N_SPLITS, **hparams}
        log_run(run_name, model, params, metrics, X_train, [avp, res])

        print(f"{run_name:<24} CV_RMSE={metrics['cv_rmse_mean']:.3f}±{metrics['cv_rmse_std']:.3f}  "
              f"CV_R2={metrics['cv_r2_mean']:.4f}  |  "
              f"TEST_RMSE={metrics['test_rmse']:.3f}  TEST_R2={metrics['test_r2']:.4f}")