"""Loads the trained pipeline once and turns sensor readings into a prediction."""
import json
import logging
from pathlib import Path

import joblib
import pandas as pd

log = logging.getLogger("model_service")

# Must match ml/src/config.py (same names, same ORDER).
FEATURE_COLUMNS = [
    "type",
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]
CLASS_LABELS = {0: "No failure", 1: "Machine failure"}
DEFAULT_DISCLAIMER = (
    "Educational demo trained on synthetic data. Not validated for real industrial use."
)


class ModelService:
    def __init__(self, model_path, threshold):
        self.model_path = Path(model_path)
        self.threshold = threshold
        self.model = None
        self.metadata = {}

    @property
    def is_loaded(self):
        return self.model is not None

    @property
    def model_version(self):
        return self.metadata.get("model_version")

    def load(self):
        """Try to load the model. On any problem, log it and stay 'not loaded'."""
        try:
            model = joblib.load(self.model_path)
            meta_path = self.model_path.parent / "metadata.json"
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))

            if metadata.get("features") != FEATURE_COLUMNS:
                raise ValueError("Model features do not match the API features")
            if list(model.classes_) != [0, 1]:
                raise ValueError("Model classes must be [0, 1]")

            self.model = model
            self.metadata = metadata
            log.info("Loaded model %s", self.model_version)
        except Exception as error:  # keep the server alive so /health can report the problem
            self.model = None
            self.metadata = {}
            log.error("Could not load model from %s: %s", self.model_path, error)

    def _range_warnings(self, features):
        """Tell the user when an input is outside what the model saw while training."""
        warnings = []
        for name, limits in self.metadata.get("feature_ranges", {}).items():
            value = features[name]
            if value < limits["min"] or value > limits["max"]:
                warnings.append(
                    f"{name}={value} is outside the training range "
                    f"({limits['min']:.1f} to {limits['max']:.1f}); treat the result with extra caution."
                )
        return warnings

    def predict(self, features):
        if not self.is_loaded:
            raise RuntimeError("Model is not loaded")

        row = pd.DataFrame([features])[FEATURE_COLUMNS]
        probability = float(self.model.predict_proba(row)[0][1])
        label = 1 if probability >= self.threshold else 0
        return {
            "failure_class": CLASS_LABELS[label],
            "failure_probability": round(probability, 4),
            "model_version": self.model_version,
            "decision_threshold": self.threshold,
            "warnings": self._range_warnings(features),
            "disclaimer": self.metadata.get("disclaimer", DEFAULT_DISCLAIMER),
        }
