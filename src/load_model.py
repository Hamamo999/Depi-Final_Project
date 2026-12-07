import os
import json
import shutil
import mlflow
import mlflow.pyfunc
import pandas as pd

from src.mlflow_tracking import REGISTERED_MODEL_NAME, CHAMPION_ALIAS

# الأعمدة بالترتيب اللي الموديل اتدرب بيه
FEATURE_COLUMNS = [
    "cement", "blast_furnace_slag", "fly_ash", "water",
    "superplasticizer", "coarse_aggregate", "fine_aggregate", "age",
]

EXPORT_DIR = os.path.join("models", "champion")
MODEL_INFO_PATH = os.path.join("models", "model_info.json")
DATA_PATH = "data/processed/concrete_cleaned.csv"
TARGET = "compressive_strength"


def export_champion_model(model_name=REGISTERED_MODEL_NAME, alias=CHAMPION_ALIAS,
                          export_dir=EXPORT_DIR):
    """
    بتصدّر الموديل لفولدر مستقل (portable) يتنقل لأي جهاز من غير mlruns.
    الفولدر فيه: الـ Pipeline كامل + MLmodel + requirements.txt
    """
    # بننزّل في فولدر مؤقت الأول، ولو نجح بس نستبدل القديم (عشان ما نمسحش موديل شغال بالغلط)
    tmp_dir = export_dir + "_tmp"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(os.path.dirname(export_dir), exist_ok=True)
    mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{model_name}@{alias}", dst_path=tmp_dir
    )
    shutil.rmtree(export_dir, ignore_errors=True)
    shutil.move(tmp_dir, export_dir)
    print(f"Model exported to: {export_dir}")
    return export_dir


def write_model_info(model_name=REGISTERED_MODEL_NAME, alias=CHAMPION_ALIAS,
                     path=MODEL_INFO_PATH):
    """
    بتكتب models/model_info.json: بيانات الموديل + أسماء الأعمدة + حدود القيم.
    الـ API يقدر يقراه من غير mlruns (مفيد للـ /model-info وللـ validation).
    """
    client = mlflow.MlflowClient()
    mv = client.get_model_version_by_alias(model_name, alias)
    run = client.get_run(mv.run_id)

    df = pd.read_csv(DATA_PATH)
    feature_ranges = {
        col: {"min": float(df[col].min()), "max": float(df[col].max())}
        for col in FEATURE_COLUMNS
    }
    info = {
        "model_name": mv.name,
        "version": int(mv.version),
        "alias": alias,
        "run_id": mv.run_id,
        "run_name": run.data.tags.get("mlflow.runName"),
        "model_type": run.data.params.get("model_type"),
        "problem_type": "regression",
        "target": TARGET,
        "target_unit": "MPa",
        "features": FEATURE_COLUMNS,
        "feature_ranges": feature_ranges,
        "metrics": {k: round(v, 4) for k, v in run.data.metrics.items()},
        "preprocessing": "included inside the model (StandardScaler). Send raw values.",
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=4, ensure_ascii=False)
    print(f"Model info saved to: {path}")
    return info


def load_model_info(path=MODEL_INFO_PATH) -> dict:
    """بتقرا models/model_info.json (من غير mlruns)."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_champion_model(model_name=REGISTERED_MODEL_NAME, alias=CHAMPION_ALIAS):
    """
    بتحمّل الموديل (Pipeline كامل: scaler + model). الـ API هيستدعيها مرة واحدة.
    الأولوية: الفولدر المصدّر models/champion (portable)، وإلا من الـ Registry.
    """
    if os.path.exists(os.path.join(EXPORT_DIR, "MLmodel")):
        return mlflow.pyfunc.load_model(EXPORT_DIR)
    return mlflow.pyfunc.load_model(f"models:/{model_name}@{alias}")


def predict(model, records: list[dict]) -> list[float]:
    """بتاخد قايمة dictionaries (كل واحد = عينة) وترجّع التوقعات."""
    df = pd.DataFrame(records, columns=FEATURE_COLUMNS).astype("float64")
    return [float(p) for p in model.predict(df)]


def get_model_info(model_name=REGISTERED_MODEL_NAME, alias=CHAMPION_ALIAS) -> dict:
    """معلومات النسخة الحالية من الـ Registry (محتاجة mlruns)."""
    mv = mlflow.MlflowClient().get_model_version_by_alias(model_name, alias)
    return {"name": mv.name, "version": mv.version, "alias": alias, "run_id": mv.run_id}


if __name__ == "__main__":
    import sys
    if "--export" in sys.argv:
        export_champion_model()
        write_model_info()
        sys.exit(0)

    model = load_champion_model()
    print("Model info:", load_model_info())

    sample = {
        "cement": 540.0, "blast_furnace_slag": 0.0, "fly_ash": 0.0, "water": 162.0,
        "superplasticizer": 2.5, "coarse_aggregate": 1040.0,
        "fine_aggregate": 676.0, "age": 28,
    }
    print("Prediction (MPa):", predict(model, [sample]))