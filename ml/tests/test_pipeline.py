import json

import joblib
import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS, LEAKAGE_COLUMNS
from src.data import load_dataset
from src.train import run_training


def test_features_exclude_leakage_columns(fake_csv):
    X, y = load_dataset(fake_csv)
    assert list(X.columns) == FEATURE_COLUMNS
    for col in LEAKAGE_COLUMNS:
        assert col not in X.columns
    assert set(y.unique()) <= {0, 1}


def test_missing_column_raises(fake_csv, tmp_path):
    broken = pd.read_csv(fake_csv).drop(columns=["Torque [Nm]"])
    path = tmp_path / "broken.csv"
    broken.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_dataset(path)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "nope.csv")


def test_training_saves_model_and_metadata(fake_csv, tmp_path):
    out = tmp_path / "models"
    metadata = run_training(fake_csv, out)

    assert (out / "model.joblib").exists()
    saved = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert saved["features"] == FEATURE_COLUMNS
    assert saved["model_version"] == metadata["model_version"]
    for key in ("precision", "recall", "f1", "pr_auc", "roc_auc", "confusion_matrix"):
        assert key in saved["metrics"]

    model = joblib.load(out / "model.joblib")
    row = pd.DataFrame(
        [{"type": "L", "air_temperature_k": 300.0, "process_temperature_k": 310.0,
          "rotational_speed_rpm": 1500.0, "torque_nm": 40.0, "tool_wear_min": 100.0}]
    )[FEATURE_COLUMNS]
    probability = model.predict_proba(row)[0][1]
    assert 0.0 <= probability <= 1.0
