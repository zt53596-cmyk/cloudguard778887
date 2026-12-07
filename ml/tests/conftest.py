import numpy as np
import pandas as pd
import pytest


@pytest.fixture()
def fake_csv(tmp_path):
    """A small fake file shaped like the UCI CSV (NOT the real data)."""
    rng = np.random.default_rng(0)
    n = 600
    torque = rng.normal(40, 10, n).clip(3, 80)
    failure = (torque > 55).astype(int)  # simple rule so the model has something to learn
    frame = pd.DataFrame(
        {
            "UDI": np.arange(1, n + 1),
            "Product ID": [f"M{i}" for i in range(n)],
            "Type": rng.choice(["L", "M", "H"], n),
            "Air temperature [K]": rng.normal(300, 2, n),
            "Process temperature [K]": rng.normal(310, 1, n),
            "Rotational speed [rpm]": rng.normal(1500, 150, n),
            "Torque [Nm]": torque,
            "Tool wear [min]": rng.integers(0, 250, n),
            "Machine failure": failure,
            "TWF": 0, "HDF": 0, "PWF": 0, "OSF": 0, "RNF": 0,
        }
    )
    path = tmp_path / "fake.csv"
    frame.to_csv(path, index=False)
    return path
