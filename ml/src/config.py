"""Shared constants for the ML code: column names, leakage list, defaults."""

# Raw column name in the UCI CSV  ->  clean name used by the model and the API.
RAW_TO_CLEAN = {
    "Type": "type",
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}

CATEGORICAL_FEATURES = ["type"]
CATEGORY_ORDER = ["L", "M", "H"]
NUMERIC_FEATURES = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]
# The ORDER matters: the backend builds its input table in exactly this order.
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

RAW_TARGET = "Machine failure"

# Columns we must never use as features (identifiers + failure causes = leakage).
LEAKAGE_COLUMNS = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]

DEFAULT_SEED = 42
DEFAULT_THRESHOLD = 0.5
CLASS_LABELS = {0: "No failure", 1: "Machine failure"}
