import os
import numpy as np
import mlflow
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold, cross_validate

def compute_metrics(y_true, y_pred) -> dict:
    """بتحسب مقاييس الـ Regression."""
    return {
        "r2": r2_score(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": mean_absolute_error(y_true, y_pred),
    }


def plot_actual_vs_predicted(y_true, y_pred, save_path, title="Actual vs Predicted"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.6)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    plt.plot(lims, lims, "r--")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()


def plot_residuals(y_true, y_pred, save_path, title="Residuals"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    plt.figure(figsize=(6, 4))
    plt.scatter(y_pred, residuals, alpha=0.6)
    plt.axhline(0, color="r", linestyle="--")
    plt.xlabel("Predicted")
    plt.ylabel("Residual")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    
def cross_validate_model(model, X_train, y_train, n_splits=5, random_state=42) -> dict:
    """
    Cross-Validation على بيانات التدريب بس (الـ Test set ما بنلمسوش).
    بتقسم X_train لـ 5 أجزاء، وتدرب على 4 وتقيّم على الخامس، وتكرر 5 مرات.
    بترجّع المتوسط (mean) والانحراف (std) لكل مقياس.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = cross_validate(
        model, X_train, y_train, cv=kf,
        scoring={"r2": "r2",
                 "rmse": "neg_root_mean_squared_error",
                 "mae": "neg_mean_absolute_error"},
    )
    return {
        "cv_r2_mean": float(np.mean(scores["test_r2"])),
        "cv_r2_std": float(np.std(scores["test_r2"])),
        # scikit-learn بترجّع الأخطاء بالسالب، فبنقلب الإشارة
        "cv_rmse_mean": float(-np.mean(scores["test_rmse"])),
        "cv_rmse_std": float(np.std(scores["test_rmse"])),
        "cv_mae_mean": float(-np.mean(scores["test_mae"])),
        "cv_mae_std": float(np.std(scores["test_mae"])),
    }

# ---------------------------------------------------------------
# مقارنة الموديلات من MLflow وكتابة التقرير
# ---------------------------------------------------------------
def get_runs_table(experiment_name="concrete-strength-regression"):
    """بتجيب كل الـ runs من MLflow كـ DataFrame مرتب بأقل cv_rmse_mean."""
    runs = mlflow.search_runs(
        experiment_names=[experiment_name],
        order_by=["metrics.cv_rmse_mean ASC"],
    )
    if runs.empty:
        raise RuntimeError("مفيش runs. شغّل python src/train.py الأول.")
    return runs


def plot_models_comparison(runs, save_path):
    """رسمة أعمدة: CV RMSE (مع الانحراف) و Test RMSE لكل موديل."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    runs = runs.sort_values("metrics.cv_rmse_mean", ascending=False)
    names = runs["tags.mlflow.runName"]
    y = np.arange(len(names))
    plt.figure(figsize=(9, 6))
    plt.barh(y + 0.2, runs["metrics.cv_rmse_mean"], height=0.4,
             xerr=runs["metrics.cv_rmse_std"], label="CV RMSE")
    plt.barh(y - 0.2, runs["metrics.test_rmse"], height=0.4, label="Test RMSE")
    plt.yticks(y, names)
    plt.xlabel("RMSE (MPa) - lower is better")
    plt.title("Models comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()


def generate_comparison_report(report_path="reports/model_comparison.md"):
    """بتقارن كل الموديلات، تختار الأفضل بالـ CV RMSE، وتكتب التقرير."""
    runs = get_runs_table()
    best = runs.iloc[0]
    best_name = best["tags.mlflow.runName"]

    plot_models_comparison(runs, "reports/figures/models_comparison.png")

    lines = [
        "# Model Comparison Report",
        "",
        "**Problem:** Regression - predict concrete compressive strength (MPa)",
        "",
        "**Selection rule:** lowest mean RMSE from 5-fold Cross-Validation on the training set.",
        "The test set is used only once, as a final unbiased estimate.",
        "",
        "## Results (sorted by CV RMSE)",
        "",
        "| Rank | Run | Model | CV RMSE (mean ± std) | CV R² | Test RMSE | Test R² | Test MAE |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for i, (_, r) in enumerate(runs.iterrows(), start=1):
        lines.append(
            f"| {i} | {r['tags.mlflow.runName']} | {r['params.model_type']} "
            f"| {r['metrics.cv_rmse_mean']:.3f} ± {r['metrics.cv_rmse_std']:.3f} "
            f"| {r['metrics.cv_r2_mean']:.4f} "
            f"| {r['metrics.test_rmse']:.3f} | {r['metrics.test_r2']:.4f} "
            f"| {r['metrics.test_mae']:.3f} |"
        )

    lines += [
        "",
        "![Models comparison](figures/models_comparison.png)",
        "",
        "## Best model",
        "",
        f"- **Run:** {best_name}",
        f"- **Type:** {best['params.model_type']}",
        f"- **CV RMSE:** {best['metrics.cv_rmse_mean']:.3f} ± {best['metrics.cv_rmse_std']:.3f}",
        f"- **Test RMSE:** {best['metrics.test_rmse']:.3f} | **Test R²:** {best['metrics.test_r2']:.4f}",
        f"- **MLflow run_id:** `{best['run_id']}`",
        "",
        "## Notes",
        "",
        "- Linear models (R² ≈ 0.58) underfit: the relationship between mix components and strength is non-linear.",
        "- Tree-based models (RF, XGBoost) are much better (R² > 0.88 in CV).",
        "- The gap between the top XGBoost runs is smaller than the CV standard deviation, so it is not statistically decisive.",
        "- Possible improvements: wider hyperparameter search (GridSearchCV / Optuna), feature engineering (e.g. water/cement ratio).",
        "",
    ]
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(runs[["tags.mlflow.runName", "metrics.cv_rmse_mean", "metrics.test_rmse"]]
          .to_string(index=False))
    print(f"\nBest model: {best_name}  (run_id={best['run_id']})")
    print(f"Report saved: {report_path}")
    return best


if __name__ == "__main__":
    generate_comparison_report()    