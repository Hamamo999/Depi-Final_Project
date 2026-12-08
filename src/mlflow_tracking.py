import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

EXPERIMENT_NAME = "concrete-strength-regression"


def setup_mlflow():
    """بتحدد اسم الـ Experiment. كل الـ runs هتتجمع تحته."""
    mlflow.set_experiment(EXPERIMENT_NAME)


def log_run(run_name, model, params, metrics, X_sample, artifact_paths=None):
    """
    بتسجل run كامل في MLflow:
      - params    : إعدادات الموديل (Hyperparameters)
      - metrics   : نتايج التقييم (r2, rmse, mae)
      - model     : الـ Pipeline كامل (Preprocessing + Model)
      - artifacts : ملفات زي الرسومات
    وبترجّع run_id عشان نستخدمه بعدين في الـ Registry.
    """
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        
        # نحوّل كل الأعمدة لـ float عشان نتجنب تحذير الـ integer (عمود age)
        X_sample = X_sample.astype("float64")

        # signature = شكل الـ input والـ output، مهمة جدًا للـ API
        signature = infer_signature(X_sample, model.predict(X_sample))
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=X_sample.head(3),
        )

        for path in (artifact_paths or []):
            mlflow.log_artifact(path, artifact_path="plots")

        return run.info.run_id
    
# ---------------------------------------------------------------
# Model Registry
# ---------------------------------------------------------------
REGISTERED_MODEL_NAME = "concrete-strength-model"
CHAMPION_ALIAS = "champion"


def register_model(run_id, model_name=REGISTERED_MODEL_NAME, alias=CHAMPION_ALIAS):
    """
    بتسجل الموديل اللي جوه الـ run في الـ Registry كنسخة جديدة (version)،
    وبتحط عليها alias اسمه champion. الـ API هيحمّل الـ champion دايمًا.
    """
    model_uri = f"runs:/{run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=model_name)

    client = mlflow.MlflowClient()
    client.set_registered_model_alias(model_name, alias, mv.version)
    client.set_model_version_tag(model_name, mv.version, "source_run_id", run_id)

    print(f"Registered '{model_name}' version {mv.version} with alias '{alias}'")
    return mv


if __name__ == "__main__":
    # بيختار أفضل run (أقل cv_rmse_mean) ويسجله في الـ Registry
    from evaluate import get_runs_table

    best = get_runs_table().iloc[0]
    print(f"Best run: {best['tags.mlflow.runName']}  (CV RMSE={best['metrics.cv_rmse_mean']:.3f})")
    register_model(best["run_id"])    

    