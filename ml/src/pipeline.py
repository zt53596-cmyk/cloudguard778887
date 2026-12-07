"""Build the scikit-learn pipeline (preprocessing + model in one object)."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, CATEGORY_ORDER, DEFAULT_SEED, NUMERIC_FEATURES


def build_pipeline(seed=DEFAULT_SEED):
    """Return an untrained pipeline.

    Only built-in scikit-learn classes are used, so the backend can load the saved
    file without importing any of our own code.
    """
    preprocess = ColumnTransformer(
        transformers=[
            # Type L/M/H -> three 0/1 columns.
            ("type", OneHotEncoder(categories=[CATEGORY_ORDER]), CATEGORICAL_FEATURES),
            # Numbers -> same scale (mean 0, spread 1).
            ("numbers", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        # Failures are rare, so give them more weight while training.
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])
