import numpy as np
import pandas as pd
import pytest

from claimfreq.data import clean


def make_raw(rows: int = 6000, seed: int = 0) -> pd.DataFrame:
    """A small portfolio in the raw file's layout, where bonus-malus drives frequency."""
    rng = np.random.default_rng(seed)
    risks = rows // 2
    base = pd.DataFrame(
        {
            "VehPower": rng.integers(4, 12, risks),
            "VehAge": rng.integers(0, 25, risks),
            "DrivAge": rng.integers(18, 95, risks),
            "BonusMalus": rng.integers(50, 160, risks),
            "VehBrand": rng.choice(["B1", "B2", "B12"], risks),
            "VehGas": rng.choice(["Diesel", "Regular"], risks),
            "Area": rng.choice(list("ABCDEF"), risks),
            "Density": rng.integers(1, 27000, risks),
            "Region": rng.choice(["R11", "R24", "R82"], risks),
        }
    )
    raw = base.iloc[rng.integers(0, risks, rows)].reset_index(drop=True)
    raw["Exposure"] = rng.uniform(0.05, 1.0, rows)
    raw["ClaimNb"] = rng.poisson(raw["Exposure"] * 0.1 * np.exp((raw["BonusMalus"] - 50) / 50))
    return raw


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    return make_raw()


@pytest.fixture(scope="session")
def policies(raw) -> pd.DataFrame:
    return clean(raw)
