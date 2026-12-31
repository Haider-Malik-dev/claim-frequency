"""Frequency models. Each one takes a cleaned frame and predicts claims per year."""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from claimfreq.data import CATEGORICAL, FEATURES, NUMERIC, split
from claimfreq.metrics import poisson_deviance


def _frequency(df: pd.DataFrame) -> np.ndarray:
    return (df["claims"] / df["exposure"]).to_numpy()


def _ranges(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """The lowest and highest value of each numeric factor."""
    return {c: (float(df[c].min()), float(df[c].max())) for c in NUMERIC}


class MeanModel:
    """Everyone gets the portfolio average. The floor any real model has to beat."""

    def fit(self, df: pd.DataFrame) -> Self:
        self.rate_ = float(df["claims"].sum() / df["exposure"].sum())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.rate_)

    def levels(self) -> dict[str, list]:
        return {}


class GlmModel:
    """Poisson GLM with a log link, the standard tariff model.

    Driver age and vehicle age are banded because their effect on frequency is not a
    straight line. Density goes in as a logarithm.
    """

    def __init__(self, alpha: float = 1e-4) -> None:
        self.alpha = alpha

    def fit(self, df: pd.DataFrame) -> Self:
        self.ranges_ = _ranges(df)
        bands = make_pipeline(
            FunctionTransformer(_age_bands, feature_names_out="one-to-one"),
            OneHotEncoder(handle_unknown="ignore"),
        )
        encode = ColumnTransformer(
            [
                ("band", bands, ["VehAge", "DrivAge"]),
                (
                    "density",
                    FunctionTransformer(np.log, feature_names_out="one-to-one"),
                    ["Density"],
                ),
                (
                    "scaled",
                    FunctionTransformer(_per_hundred, feature_names_out="one-to-one"),
                    ["BonusMalus"],
                ),
                ("cat", OneHotEncoder(handle_unknown="ignore"), [*CATEGORICAL, "VehPower"]),
            ]
        )
        glm = PoissonRegressor(alpha=self.alpha, max_iter=500, solver="newton-cholesky")
        self.pipeline_ = make_pipeline(encode, glm)
        self.pipeline_.fit(
            df[FEATURES], _frequency(df), poissonregressor__sample_weight=df["exposure"].to_numpy()
        )
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline_.predict(df[FEATURES])

    def levels(self) -> dict[str, list]:
        encoder = self.pipeline_[0].named_transformers_["cat"]
        return dict(zip(encoder.feature_names_in_, encoder.categories_, strict=True))

    def relativities(self) -> pd.DataFrame:
        """The base rate, then exp(coefficient) per term: the multiplier each level applies to it.

        Density and bonus-malus are not levels: their relativity is raised to the power of
        ln(density) and of the score divided by 100.
        """
        names = ["base", *self.pipeline_[0].get_feature_names_out()]
        glm = self.pipeline_[-1]
        # The base rate is a small number, so it needs more decimals to keep its digits.
        values = [np.exp(glm.intercept_).round(6), *np.exp(glm.coef_).round(4)]
        return pd.DataFrame({"term": names, "relativity": values})


# First age of each band. Young drivers get narrow bands because their risk drops quickly.
AGE_BANDS = {
    "VehAge": [0, 1, 2, 5, 10, 15],
    "DrivAge": [18, 21, 26, 31, 41, 51, 71],
}


def _age_bands(x: pd.DataFrame) -> pd.DataFrame:
    """Replace each age by the first age of its band."""
    out = pd.DataFrame(index=x.index)
    for col, starts in AGE_BANDS.items():
        edges = np.asarray(starts)
        position = np.searchsorted(edges, x[col].to_numpy(), side="right") - 1
        out[col] = edges[position.clip(0)]
    return out


def _per_hundred(x: pd.DataFrame) -> pd.DataFrame:
    return x / 100


class GbmModel:
    """Histogram gradient boosting with Poisson loss.

    The number of trees is chosen on a validation part of the training data that shares no
    risk group with the rest, then the model is refitted on all of it. With ``monotone`` on,
    predicted frequency can never fall as the bonus-malus score rises.
    """

    def __init__(self, monotone: bool = False, max_iter: int = 400, seed: int = 0) -> None:
        self.monotone = monotone
        self.max_iter = max_iter
        self.seed = seed

    def _regressor(self, trees: int) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            loss="poisson",
            learning_rate=0.05,
            max_iter=trees,
            max_leaf_nodes=16,
            min_samples_leaf=300,
            l2_regularization=1.0,
            categorical_features="from_dtype",
            monotonic_cst={"BonusMalus": 1} if self.monotone else None,
            early_stopping=False,
            random_state=self.seed,
        )

    def _encode(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[NUMERIC].copy()
        for col, levels in self.categories_.items():
            known = df[col].where(df[col].isin(levels))  # unseen levels count as missing
            out[col] = pd.Categorical(known, categories=levels)
        return out

    def fit(self, df: pd.DataFrame) -> Self:
        self.ranges_ = _ranges(df)
        self.categories_ = {c: sorted(df[c].unique()) for c in CATEGORICAL}
        inner, valid = split(df, "group", test_size=0.2, seed=self.seed + 1)
        probe = self._regressor(self.max_iter)
        probe.fit(self._encode(inner), _frequency(inner), sample_weight=inner["exposure"])
        claims, exposure = valid["claims"].to_numpy(), valid["exposure"].to_numpy()
        scores = [
            poisson_deviance(claims, exposure, freq)
            for freq in probe.staged_predict(self._encode(valid))
        ]
        self.trees_ = int(np.argmin(scores)) + 1
        self.model_ = self._regressor(self.trees_)
        self.model_.fit(self._encode(df), _frequency(df), sample_weight=df["exposure"])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(self._encode(df))

    def levels(self) -> dict[str, list]:
        return self.categories_


MODELS = {
    "mean": MeanModel,
    "glm": GlmModel,
    "gbm": GbmModel,
    "gbm-monotone": lambda: GbmModel(monotone=True),
}


def out_of_range(model, df: pd.DataFrame) -> dict[str, tuple[float, float, float]]:
    """Per numeric factor, the first value in ``df`` that lies outside what the model was trained
    on, with the lowest and highest value it did see.

    The boosted models price these like the nearest value they know, and nothing shows it.
    """
    found = {}
    # The portfolio average looks at no factor, and a model saved before this check has no ranges.
    for c, (low, high) in getattr(model, "ranges_", {}).items():
        outside = df.loc[(df[c] < low) | (df[c] > high), c]
        # A factor the model splits into levels is reported by `unseen_levels`.
        if len(outside) and c not in model.levels():
            found[c] = (float(outside.iloc[0]), low, high)
    return found


def unseen_levels(model, df: pd.DataFrame) -> dict[str, list]:
    """Per categorical factor, the values in ``df`` that the model was not trained on.

    Models price these without an error, but the factor has no effect of its own then.
    """
    unseen = {
        c: sorted(df.loc[~df[c].isin(known), c].unique().tolist())
        for c, known in model.levels().items()
    }
    return {c: values for c, values in unseen.items() if values}


def build(name: str):
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}, choose from {', '.join(MODELS)}")
    return MODELS[name]()
