"""Test helpers: build a tiny throwaway model so tests never need the real dataset."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.main import create_app
from app.services.model_service import FEATURE_COLUMNS

NUMERIC = FEATURE_COLUMNS[1:]


def make_tiny_model(folder):
    rng = np.random.default_rng(0)
    n = 300
    data = pd.DataFrame(
        {
            "type": rng.choice(["L", "M", "H"], n),
            "air_temperature_k": rng.normal(300, 2, n),
            "process_temperature_k": rng.normal(310, 1, n),
            "rotational_speed_rpm": rng.normal(1500, 100, n),
            "torque_nm": rng.normal(40, 8, n),
            "tool_wear_min": rng.integers(0, 250, n).astype(float),
        }
    )[FEATURE_COLUMNS]
    target = (data["torque_nm"] > 48).astype(int)

    pipeline = Pipeline(
        [
            (
                "preprocess",
                ColumnTransformer(
                    [
                        ("type", OneHotEncoder(categories=[["L", "M", "H"]]), ["type"]),
                        ("numbers", StandardScaler(), NUMERIC),
                    ]
                ),
            ),
            ("model", LogisticRegression(max_iter=500)),
        ]
    ).fit(data, target)

    joblib.dump(pipeline, folder / "model.joblib")
    metadata = {
        "model_version": "test-0",
        "features": FEATURE_COLUMNS,
        "feature_ranges": {
            col: {"min": float(data[col].min()), "max": float(data[col].max())} for col in NUMERIC
        },
        "disclaimer": "test model",
    }
    (folder / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return folder / "model.joblib"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(make_tiny_model(tmp_path)))
    with TestClient(create_app()) as test_client:
        yield test_client


@pytest.fixture()
def client_no_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(create_app()) as test_client:
        yield test_client
