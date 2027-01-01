import hashlib

import numpy as np
import pandas as pd
import pytest

from claimfreq import data


def test_clean_caps_impossible_values(raw):
    raw = raw.head(3).copy()
    raw["ClaimNb"] = [16, 1, 0]
    raw["Exposure"] = [2.01, 0.5, 0.25]
    raw["BonusMalus"] = [230, 50, 60]
    out = data.clean(raw)
    assert out["claims"].tolist() == [4, 1, 0]
    assert out["exposure"].tolist() == [1.0, 0.5, 0.25]
    assert out["BonusMalus"].tolist() == [150, 50, 60]


def test_clean_drops_rows_without_exposure(raw):
    raw = raw.head(3).copy()
    raw["Exposure"] = [0.0, 0.5, 0.25]
    assert len(data.clean(raw)) == 2


def test_quotes_around_categories_are_removed(raw):
    raw = raw.head(2).copy()
    raw["VehGas"] = ["'Diesel'", "Regular"]
    assert data.clean(raw)["VehGas"].tolist() == ["Diesel", "Regular"]


@pytest.mark.parametrize("column", ["Density", "VehBrand", "Exposure"])
def test_missing_column_is_named(raw, column):
    with pytest.raises(data.DataError, match=column):
        data.clean(raw.drop(columns=column))


def test_empty_value_is_rejected(raw):
    raw = raw.head(3).astype({"DrivAge": float}).copy()
    raw.loc[1, "DrivAge"] = None
    with pytest.raises(data.DataError, match="DrivAge"):
        data.prepare_features(raw)


def test_text_in_a_numeric_column_is_named(raw):
    raw = raw.head(3).astype({"Density": str}).copy()
    raw.loc[1, "Density"] = "1,200"
    with pytest.raises(data.DataError, match="Density is not a number: '1,200'"):
        data.prepare_features(raw)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("VehAge", -3, "VehAge must be at least 0, got -3"),
        ("DrivAge", 4, "DrivAge must be at least 18, got 4"),
        ("BonusMalus", -50, "BonusMalus must be at least 50, got -50"),
        ("VehAge", 2019, "VehAge must be at most 150, got 2019"),
        ("DrivAge", 1985, "DrivAge must be at most 120, got 1985"),
        ("BonusMalus", 500, "BonusMalus must be at most 350, got 500"),
    ],
)
def test_values_outside_the_possible_range_are_rejected(raw, column, value, message):
    raw = raw.head(3).astype({column: float}).copy()
    raw.loc[1, column] = value
    with pytest.raises(data.DataError, match=message):
        data.prepare_features(raw)


def test_an_infinite_value_is_rejected(raw):
    raw = raw.head(2).astype({"Density": float}).copy()
    raw.loc[1, "Density"] = np.inf
    with pytest.raises(data.DataError, match="Density must be a finite number"):
        data.prepare_features(raw)


def test_density_must_be_positive(raw):
    raw = raw.head(2).copy()
    raw["Density"] = [0, 10]
    with pytest.raises(data.DataError, match="Density"):
        data.prepare_features(raw)


def _shared(train: pd.DataFrame, test: pd.DataFrame) -> int:
    keys = set(map(tuple, train[data.FEATURES].to_numpy()))
    return sum(tuple(row) in keys for row in test[data.FEATURES].to_numpy())


def test_group_split_shares_no_risk(policies):
    train, test = data.split(policies, "group")
    assert len(train) + len(test) == len(policies)
    assert _shared(train, test) == 0


def test_random_split_does_share_risks(policies):
    train, test = data.split(policies, "random")
    assert _shared(train, test) > len(test) / 2


def test_split_is_reproducible(policies):
    first, second = data.split(policies, seed=3)[1], data.split(policies, seed=3)[1]
    pd.testing.assert_frame_equal(first, second)


def test_unknown_split(policies):
    with pytest.raises(ValueError, match="unknown split"):
        data.split(policies, "stratified")


def test_download_checks_the_checksum(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"policies")
    dest = tmp_path / "out" / "file.parquet"
    good = hashlib.sha256(b"policies").hexdigest()
    assert data.download(dest, source.as_uri(), good).read_bytes() == b"policies"

    other = tmp_path / "out" / "other.parquet"
    with pytest.raises(data.DataError, match="checksum"):
        data.download(other, source.as_uri(), "0" * 64)
    assert not other.exists()
    assert not list(other.parent.glob("*.part"))
