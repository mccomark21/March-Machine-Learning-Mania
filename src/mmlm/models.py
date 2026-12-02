"""Models. A model score counts only if it comes from mmlm.harness."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mmlm.features import FeatureBuilder, elo, mean_margin, seed_number


@dataclass
class LogisticModel:
    """Logistic regression on pair-difference features. NaN features become 0."""

    name: str
    builders: list[FeatureBuilder]
    C: float = 1.0
    _pipe: object = field(default=None, repr=False)

    def fit(self, x: pd.DataFrame, y: np.ndarray) -> LogisticModel:
        self._pipe = make_pipeline(StandardScaler(), LogisticRegression(C=self.C))
        self._pipe.fit(x.fillna(0.0), y)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self._pipe.predict_proba(x.fillna(0.0))[:, 1]


def baseline() -> LogisticModel:
    return LogisticModel(
        name="baseline_seed_elo_margin_lr", builders=[seed_number, elo, mean_margin]
    )


MODELS = {"baseline": baseline}
