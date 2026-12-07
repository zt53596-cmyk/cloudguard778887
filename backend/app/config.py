"""All settings come from environment variables. No secrets, no hardcoded deployment values."""
import os
from dataclasses import dataclass


def _split_csv(value):
    return [part.strip() for part in value.split(",") if part.strip()]


@dataclass(frozen=True)
class Settings:
    model_path: str
    cors_origins: list
    log_level: str
    decision_threshold: float

    @classmethod
    def from_env(cls):
        threshold = float(os.environ.get("DECISION_THRESHOLD", "0.5"))
        if not 0.0 < threshold < 1.0:
            raise ValueError("DECISION_THRESHOLD must be between 0 and 1 (exclusive)")
        return cls(
            model_path=os.environ.get("MODEL_PATH", "../ml/models/model.joblib"),
            cors_origins=_split_csv(
                os.environ.get("CORS_ORIGINS", "http://localhost:5500,http://127.0.0.1:5500")
            ),
            log_level=os.environ.get("LOG_LEVEL", "INFO").upper(),
            decision_threshold=threshold,
        )
