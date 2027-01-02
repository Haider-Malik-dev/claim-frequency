"""Download, clean and split the freMTPL2freq motor portfolio."""

from __future__ import annotations

import hashlib
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

RAW_URL = "https://data.openml.org/datasets/0004/41214/dataset_41214.pq"
RAW_SHA256 = "aead80a9ac68baf2c78fc1beaa287441d88d06cc11be60a1f226784d164c6dd7"

NUMERIC = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]
CATEGORICAL = ["Area", "VehBrand", "VehGas", "Region"]
FEATURES = NUMERIC + CATEGORICAL

# Caps for values that are errors or too rare to learn from. A policy year cannot have more
# than one year of exposure, and the handful of policies with 5 to 16 claims are generally
# treated as recording errors in work on this dataset.
MAX_CLAIMS = 4
MAX_EXPOSURE = 1.0
CAPS = {"VehAge": 20, "DrivAge": 90, "BonusMalus": 150}
# Below these a value is a mistake: the file starts at drivers of 18, and 50 is the lowest
# bonus-malus score French rules allow.
MINIMUMS = {"VehAge": 0, "DrivAge": 18, "BonusMalus": 50}
# Above these too: a year of birth, a year of manufacture, and more than French rules allow.
MAXIMUMS = {"VehAge": 150, "DrivAge": 120, "BonusMalus": 350}


class DataError(ValueError):
    """The input does not look like a motor portfolio this package can score."""


def download(dest: Path, url: str = RAW_URL, sha256: str = RAW_SHA256) -> Path:
    """Fetch the raw parquet file and refuse it if the checksum differs."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".part")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
        while chunk := response.read(1 << 16):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != sha256:
        partial.unlink()
        raise DataError(f"checksum mismatch for {url}: got {digest.hexdigest()}")
    partial.replace(dest)
    return dest


def _rows(bad: pd.Series) -> str:
    """Where to look, as the number of the policy in the file, not counting the header."""
    found = [str(number + 1) for number in bad.index[bad]]
    more = f" and {len(found) - 5} more" if len(found) > 5 else ""
    return f"row{'s' if len(found) > 1 else ''} {', '.join(found[:5])}{more}"


def check_features(df: pd.DataFrame) -> None:
    if df.empty:
        raise DataError("no policies in the file")
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise DataError(f"missing columns: {', '.join(missing)}")
    empty = [f"{c} ({_rows(df[c].isna())})" for c in FEATURES if df[c].isna().any()]
    if empty:
        raise DataError(f"empty values in: {', '.join(empty)}")


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rating factors only, with caps applied and categories as plain strings."""
    check_features(df)
    out = pd.DataFrame(index=df.index)
    for col in NUMERIC:
        values = pd.to_numeric(df[col], errors="coerce").astype(float)
        if values.isna().any():  # empty cells were rejected above, so these hold text
            first = df.loc[values.isna(), col].iloc[0]
            raise DataError(f"{col} is not a number: {first!r} ({_rows(values.isna())})")
        if np.isinf(values).any():
            raise DataError(f"{col} must be a finite number ({_rows(np.isinf(values))})")
        low, high = MINIMUMS.get(col, -np.inf), MAXIMUMS.get(col, np.inf)
        if (bad := values < low).any():
            raise DataError(f"{col} must be at least {low}, got {values.min():g} ({_rows(bad)})")
        if (bad := values > high).any():
            raise DataError(f"{col} must be at most {high}, got {values.max():g} ({_rows(bad)})")
        out[col] = values.clip(upper=CAPS[col]) if col in CAPS else values
    if (bad := out["Density"] <= 0).any():
        raise DataError(f"Density must be positive ({_rows(bad)})")
    for col in CATEGORICAL:
        out[col] = df[col].astype(str).str.strip("'\"")
    return out


# "12.500" is twelve and a half to pandas, and twelve and a half thousand to whoever wrote it.
_THOUSANDS = re.compile(r"\d{1,3}(?:\.\d{3})+")


def refuse_thousands(cells: pd.DataFrame) -> None:
    """Stop at a number such as 1.000 in a file that writes its decimals with a comma."""
    for col in cells.columns.intersection(NUMERIC):
        bad = cells[col].str.strip().str.fullmatch(_THOUSANDS)
        if bad.any():
            first = cells.loc[bad, col].iloc[0]
            raise DataError(
                f"{col} has {first!r} ({_rows(bad)}), which can mean a thousand or one: "
                "write it without the point"
            )


def above_caps(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Per capped factor, the highest value in ``df`` that `prepare_features` brings down, and the
    cap. A French bonus-malus score can reach 350, and the models know no difference above 150."""
    highest = {c: float(pd.to_numeric(df[c]).max()) for c in CAPS}
    return {c: (value, CAPS[c]) for c, value in highest.items() if value > CAPS[c]}


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Features plus ``claims`` and ``exposure``, with impossible values capped."""
    for col in ("ClaimNb", "Exposure"):
        if col not in raw.columns:
            raise DataError(f"missing columns: {col}")
    out = prepare_features(raw)
    out["claims"] = raw["ClaimNb"].astype(float).clip(0, MAX_CLAIMS)
    out["exposure"] = raw["Exposure"].astype(float).clip(upper=MAX_EXPOSURE)
    return out[out["exposure"] > 0].reset_index(drop=True)


def risk_groups(raw: pd.DataFrame) -> np.ndarray:
    """One id per distinct combination of rating factors.

    The file has no customer id. Rows that agree on all nine factors, population density
    included, are most likely the same vehicle and driver recorded over several periods.
    """
    return raw.groupby(FEATURES, sort=False, observed=True).ngroup().to_numpy()


def split(
    df: pd.DataFrame, kind: str = "group", test_size: float = 0.2, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train and test frames.

    ``group`` keeps every risk group on one side. ``random`` ignores groups and is only here
    to measure how much that flatters a model.
    """
    if kind == "group":
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train, test = next(splitter.split(df, groups=risk_groups(df)))
    elif kind == "random":
        splitter = ShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train, test = next(splitter.split(df))
    else:
        raise ValueError(f"unknown split: {kind}")
    return df.iloc[train].reset_index(drop=True), df.iloc[test].reset_index(drop=True)
