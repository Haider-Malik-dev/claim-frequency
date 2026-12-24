import numpy as np
import pytest
from sklearn.metrics import mean_poisson_deviance

from claimfreq import metrics

RNG = np.random.default_rng(1)
EXPOSURE = RNG.uniform(0.1, 1, 5000)
RATE = RNG.gamma(2, 0.1, 5000) + 0.01
CLAIMS = RNG.poisson(EXPOSURE * RATE).astype(float)


def test_deviance_matches_scikit_learn():
    ours = metrics.poisson_deviance(CLAIMS, EXPOSURE, RATE)
    theirs = mean_poisson_deviance(CLAIMS / EXPOSURE, RATE, sample_weight=EXPOSURE)
    assert ours == pytest.approx(theirs)


def test_deviance_prefers_the_true_rate():
    flat = np.full_like(RATE, CLAIMS.sum() / EXPOSURE.sum())
    assert metrics.poisson_deviance(CLAIMS, EXPOSURE, RATE) < metrics.poisson_deviance(
        CLAIMS, EXPOSURE, flat
    )


def test_deviance_rejects_zero_frequency():
    with pytest.raises(ValueError, match="positive"):
        metrics.poisson_deviance(CLAIMS, EXPOSURE, np.zeros_like(RATE))


def test_gini_orders_good_flat_and_reversed_models():
    good = metrics.gini(CLAIMS, EXPOSURE, RATE)
    assert good > 0.15
    assert metrics.gini(CLAIMS, EXPOSURE, 1 / RATE) == pytest.approx(-good, abs=1e-9)


def test_gini_of_tied_predictions_ignores_file_order():
    claims_first = np.argsort(-CLAIMS)
    claims, exposure = CLAIMS[claims_first], EXPOSURE[claims_first]
    assert metrics.gini(claims, exposure, np.ones_like(claims)) == pytest.approx(0)
    coarse = RATE.round(1) + 0.05
    assert metrics.gini(claims, exposure, coarse[claims_first]) == pytest.approx(
        metrics.gini(CLAIMS, EXPOSURE, coarse)
    )


def test_balance_is_a_ratio_of_totals():
    flat = np.full_like(RATE, CLAIMS.sum() / EXPOSURE.sum())
    assert metrics.balance(CLAIMS, EXPOSURE, flat) == pytest.approx(1.0)
    assert metrics.balance(CLAIMS, EXPOSURE, flat * 1.1) == pytest.approx(1.1)


def test_calibration_bands_hold_equal_exposure_and_every_claim():
    table = metrics.calibration_table(CLAIMS, EXPOSURE, RATE)
    assert table["band"].tolist() == list(range(1, 11))
    assert table["claims"].sum() == CLAIMS.sum()
    np.testing.assert_allclose(table["exposure"], EXPOSURE.sum() / 10, rtol=0.01)
    assert table["predicted_freq"].is_monotonic_increasing


def test_bootstrap_interval_separates_a_worse_model():
    flat = np.full_like(RATE, CLAIMS.sum() / EXPOSURE.sum())
    groups = np.arange(len(CLAIMS))
    low, high = metrics.bootstrap_difference(CLAIMS, EXPOSURE, flat, RATE, groups, rounds=200)
    assert 0 < low < high
    same = metrics.bootstrap_difference(CLAIMS, EXPOSURE, RATE, RATE, groups, rounds=20)
    assert same == (0.0, 0.0)
