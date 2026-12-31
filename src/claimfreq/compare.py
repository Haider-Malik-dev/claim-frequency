"""Fit every model on one split and collect the scores."""

from __future__ import annotations

import time

import pandas as pd

from claimfreq.data import risk_groups, split
from claimfreq.metrics import (
    balance,
    bootstrap_difference,
    calibration_table,
    gini,
    poisson_deviance,
)
from claimfreq.models import MODELS, build

PAIRS = [("glm", "gbm"), ("gbm-monotone", "gbm")]


def compare(df: pd.DataFrame, kind: str = "group", seed: int = 0) -> tuple[dict, pd.DataFrame]:
    """Scores for every model, and the calibration table of the monotone GBM."""
    train, test = split(df, kind, seed=seed)
    claims, exposure = test["claims"].to_numpy(), test["exposure"].to_numpy()
    test_groups = risk_groups(test)
    shared = _shared_share(train, test)

    predictions, rows = {}, []
    for name in MODELS:
        started = time.perf_counter()
        model = build(name).fit(train)
        seconds = time.perf_counter() - started
        freq = predictions[name] = model.predict(test)
        rows.append(
            {
                "model": name,
                "deviance": round(poisson_deviance(claims, exposure, freq), 5),
                "gini": round(gini(claims, exposure, freq), 4),
                "balance": round(balance(claims, exposure, freq), 4),
                "trees": getattr(model, "trees_", None),
                "fit_seconds": round(seconds, 1),
            }
        )

    pairs = {}
    for a, b in PAIRS:
        low, high = bootstrap_difference(
            claims, exposure, predictions[a], predictions[b], test_groups
        )
        pairs[f"{a} minus {b}"] = [round(low, 5), round(high, 5)]

    result = {
        "split": kind,
        "seed": seed,
        "train_policies": len(train),
        "test_policies": len(test),
        "test_claims": int(claims.sum()),
        "test_rows_with_risk_seen_in_train": round(shared, 4),
        "models": rows,
        "deviance_difference_95pct": pairs,
    }
    return result, calibration_table(claims, exposure, predictions["gbm-monotone"])


def deviances(result: dict) -> dict[str, float]:
    """The deviance of every model in one result of `compare`, and the two gaps in question."""
    scores = {row["model"]: row["deviance"] for row in result["models"]}
    gaps = {f"{a} minus {b}": round(scores[a] - scores[b], 5) for a, b in PAIRS}
    return scores | gaps


def over_splits(runs: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Mean, lowest and highest of each number over several splits."""
    table = pd.DataFrame(runs).T
    return pd.DataFrame({"mean": table.mean(), "lowest": table.min(), "highest": table.max()})


def _shared_share(train: pd.DataFrame, test: pd.DataFrame) -> float:
    """Share of test rows whose exact risk also appears in the training data."""
    groups = risk_groups(pd.concat([train, test], ignore_index=True))
    seen = pd.Series(groups[: len(train)]).unique()
    return float(pd.Series(groups[len(train) :]).isin(seen).mean())
