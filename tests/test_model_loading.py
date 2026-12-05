import os
import sys

# عشان نقدر نعمل import من src
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from load_model import (FEATURE_COLUMNS, load_champion_model,  # noqa: E402
                        load_model_info, predict)

SAMPLE = {
    "cement": 540.0, "blast_furnace_slag": 0.0, "fly_ash": 0.0, "water": 162.0,
    "superplasticizer": 2.5, "coarse_aggregate": 1040.0,
    "fine_aggregate": 676.0, "age": 28,
}


def test_model_loads_and_predicts_one_value():
    model = load_champion_model()
    preds = predict(model, [SAMPLE])
    assert len(preds) == 1
    assert isinstance(preds[0], float)


def test_prediction_is_in_realistic_range():
    model = load_champion_model()
    pred = predict(model, [SAMPLE])[0]
    assert 0 < pred < 120  # قوة الخرسانة بالـ MPa


def test_batch_prediction():
    model = load_champion_model()
    preds = predict(model, [SAMPLE, SAMPLE, SAMPLE])
    assert len(preds) == 3


def test_model_info_matches_feature_columns():
    info = load_model_info()
    assert info["features"] == FEATURE_COLUMNS
    assert info["problem_type"] == "regression"