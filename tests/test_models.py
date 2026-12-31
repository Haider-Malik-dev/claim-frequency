import numpy as np
import pandas as pd
import pytest

from claimfreq.compare import compare
from claimfreq.data import split
from claimfreq.metrics import poisson_deviance
from claimfreq.models import (
    GbmModel,
    GlmModel,
    MeanModel,
    _age_bands,
    build,
    out_of_range,
    unseen_levels,
)


@pytest.fixture(scope="module")
def parts(policies):
    return split(policies)


@pytest.mark.parametrize("make", [GlmModel, lambda: GbmModel(max_iter=60)])
def test_models_beat_the_average(parts, make):
    train, test = parts
    claims, exposure = test["claims"].to_numpy(), test["exposure"].to_numpy()
    floor = poisson_deviance(claims, exposure, MeanModel().fit(train).predict(test))
    assert poisson_deviance(claims, exposure, make().fit(train).predict(test)) < floor


def test_glm_total_matches_training_claims(parts):
    train, _ = parts
    predicted = (GlmModel().fit(train).predict(train) * train["exposure"]).sum()
    assert predicted == pytest.approx(train["claims"].sum(), rel=0.01)


def test_monotone_model_never_falls_with_bonus_malus(parts):
    train, test = parts
    model = GbmModel(monotone=True, max_iter=60).fit(train)
    grid = np.arange(50, 151, 5)
    for _, row in test.head(25).iterrows():
        frame = row.to_frame().T.loc[lambda d: d.index.repeat(len(grid))].reset_index(drop=True)
        frame["BonusMalus"] = grid.astype(float)
        frame = frame.astype({c: float for c in ["VehPower", "VehAge", "DrivAge", "Density"]})
        assert (np.diff(model.predict(frame)) >= -1e-12).all()


def test_unseen_category_still_gets_a_positive_price(parts):
    train, test = parts
    odd = test.head(5).copy()
    odd["VehBrand"] = "B99"
    for model in (GlmModel().fit(train), GbmModel(max_iter=30).fit(train)):
        assert (model.predict(odd) > 0).all()


def test_unseen_levels_are_listed_per_factor(parts):
    train, test = parts
    odd = test.head(4).copy()
    odd["VehGas"] = ["Diesel", "diesel", "Diesel ", "diesel"]
    for model in (GlmModel().fit(train), GbmModel(max_iter=5).fit(train)):
        assert unseen_levels(model, test) == {}
        assert unseen_levels(model, odd) == {"VehGas": ["Diesel ", "diesel"]}
    assert unseen_levels(MeanModel().fit(train), odd) == {}


def test_numbers_outside_the_training_data_are_listed(parts):
    train, test = parts
    odd = test.head(3).copy()
    odd["VehPower"], odd["Density"] = [5.0, 90.0, 80.0], [100.0, 500.0, 90_000.0]
    low, high = train["Density"].min(), train["Density"].max()
    boosted, glm = GbmModel(max_iter=5).fit(train), GlmModel().fit(train)
    assert out_of_range(boosted, train) == out_of_range(glm, train) == {}
    assert out_of_range(boosted, odd) == {
        "VehPower": (90.0, 4.0, 11.0),
        "Density": (90_000.0, low, high),
    }
    # The GLM has one level per power, which `unseen_levels` already lists.
    assert list(out_of_range(glm, odd)) == ["Density"]
    assert out_of_range(MeanModel().fit(train), odd) == {}


def test_relativities_rise_with_bonus_malus(parts):
    table = GlmModel().fit(parts[0]).relativities().set_index("term")["relativity"]
    assert table["scaled__BonusMalus"] > 1


def test_relativities_alone_reproduce_the_glm_price(parts):
    train, test = parts
    glm = GlmModel().fit(train)
    table = glm.relativities().set_index("term")["relativity"]
    sample = test.head(20)
    price = table["base"] * table["density__Density"] ** np.log(sample["Density"])
    price *= table["scaled__BonusMalus"] ** (sample["BonusMalus"] / 100)
    levels = [_age_bands(sample).add_prefix("band__")]
    levels.append(sample[["Area", "VehBrand", "VehGas", "Region", "VehPower"]].add_prefix("cat__"))
    for column, values in pd.concat(levels, axis=1).items():
        price *= table[[f"{column}_{value}" for value in values]].to_numpy()
    assert price.to_numpy() == pytest.approx(glm.predict(sample), rel=1e-3)


def test_unknown_model_lists_the_choices():
    with pytest.raises(ValueError, match="gbm-monotone"):
        build("xgboost")


def test_compare_reports_leakage(policies, monkeypatch):
    monkeypatch.setattr(GbmModel, "_regressor", _small_regressor)
    grouped, table = compare(policies, "group")
    leaky, _ = compare(policies, "random")
    assert grouped["test_rows_with_risk_seen_in_train"] == 0
    assert leaky["test_rows_with_risk_seen_in_train"] > 0.5
    assert [m["model"] for m in grouped["models"]] == ["mean", "glm", "gbm", "gbm-monotone"]
    assert len(table) == 10


_original = GbmModel._regressor


def _small_regressor(self, trees):
    return _original(self, min(trees, 25))


def test_age_bands_use_the_first_age_of_each_band():
    ages = pd.DataFrame({"VehAge": [0.0, 4, 20], "DrivAge": [18.0, 25, 90]})
    bands = _age_bands(ages)
    assert bands["VehAge"].tolist() == [0, 2, 15]
    assert bands["DrivAge"].tolist() == [18, 21, 71]
