"""Scores that make sense for claim counts with unequal exposure."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import xlogy


def unit_deviance(claims: np.ndarray, exposure: np.ndarray, freq: np.ndarray) -> np.ndarray:
    """Poisson deviance of each policy, on the claim count scale."""
    expected = exposure * freq
    if (expected <= 0).any():
        raise ValueError("predicted frequency must be positive")
    return 2 * (xlogy(claims, claims / expected) - claims + expected)


def poisson_deviance(claims: np.ndarray, exposure: np.ndarray, freq: np.ndarray) -> float:
    """Mean Poisson deviance per year of exposure. Lower is better."""
    return float(unit_deviance(claims, exposure, freq).sum() / exposure.sum())


def _totals_by_prediction(freq: np.ndarray, *columns: np.ndarray) -> list[np.ndarray]:
    """Sum each column over policies with the same prediction, lowest prediction first.

    Tied policies have to be treated as one block. Left in file order they pick up whatever
    order the file has, and this one lists the policies with claims first.
    """
    _, codes = np.unique(freq, return_inverse=True)
    return [np.bincount(codes, weights=column) for column in columns]


def gini(claims: np.ndarray, exposure: np.ndarray, freq: np.ndarray) -> float:
    """How well the model orders risks: 0 is no ordering, higher is better.

    Policies are sorted from lowest to highest predicted frequency, and the area comes from
    the curve of cumulative claims against cumulative exposure.
    """
    exposure, claims = _totals_by_prediction(freq, exposure, claims)
    x = np.concatenate([[0.0], np.cumsum(exposure) / exposure.sum()])
    y = np.concatenate([[0.0], np.cumsum(claims) / claims.sum()])
    return float(1 - 2 * np.trapezoid(y, x))


def balance(claims: np.ndarray, exposure: np.ndarray, freq: np.ndarray) -> float:
    """Predicted claims divided by actual claims. 1.0 means the total is right."""
    return float((exposure * freq).sum() / claims.sum())


def calibration_table(
    claims: np.ndarray, exposure: np.ndarray, freq: np.ndarray, bins: int = 10
) -> pd.DataFrame:
    """Predicted against observed frequency in bands holding roughly equal exposure."""
    exposure, claims, expected = _totals_by_prediction(freq, exposure, claims, exposure * freq)
    cum = np.cumsum(exposure)
    band = np.minimum((cum / cum[-1] * bins).astype(int), bins - 1)
    frame = pd.DataFrame(
        {"band": band + 1, "exposure": exposure, "claims": claims, "expected": expected}
    )
    table = frame.groupby("band", as_index=False).sum()
    table["predicted_freq"] = table["expected"] / table["exposure"]
    table["observed_freq"] = table["claims"] / table["exposure"]
    return table[["band", "exposure", "claims", "predicted_freq", "observed_freq"]]


def bootstrap_difference(
    claims: np.ndarray,
    exposure: np.ndarray,
    freq_a: np.ndarray,
    freq_b: np.ndarray,
    groups: np.ndarray,
    rounds: int = 500,
    seed: int = 0,
) -> tuple[float, float]:
    """95% interval for deviance(a) minus deviance(b), resampling whole risk groups."""
    diff = unit_deviance(claims, exposure, freq_a) - unit_deviance(claims, exposure, freq_b)
    _, codes = np.unique(groups, return_inverse=True)
    n = codes.max() + 1
    diff_by_group = np.bincount(codes, weights=diff, minlength=n)
    exposure_by_group = np.bincount(codes, weights=exposure, minlength=n)
    rng = np.random.default_rng(seed)
    draws = np.empty(rounds)
    for i in range(rounds):
        picks = rng.integers(0, n, n)
        draws[i] = diff_by_group[picks].sum() / exposure_by_group[picks].sum()
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)
