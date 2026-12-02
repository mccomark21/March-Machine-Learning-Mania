"""Models. A model score counts only if it comes from mmlm.harness."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mmlm.features import FeatureBuilder, elo, mean_margin, seed_number
from mmlm.ratings import elo_carryover, margin_rating, massey_aggregate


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


# Rating models. Each ablation drops one feature group from the full set.
RATING_GROUPS = {"elo": elo_carryover, "margin": margin_rating, "massey": massey_aggregate}


def ratings_model(drop: str | None = None) -> LogisticModel:
    """Seed plus the rating groups, without the group `drop`."""
    builders = [seed_number] + [b for g, b in RATING_GROUPS.items() if g != drop]
    suffix = "full" if drop is None else f"no_{drop}"
    return LogisticModel(name=f"ratings_lr_{suffix}", builders=builders)


def seed_only() -> LogisticModel:
    return LogisticModel(name="ratings_lr_seed_only", builders=[seed_number])


MODELS = {
    "baseline": baseline,
    "ratings": ratings_model,
    "ratings_no_elo": lambda: ratings_model("elo"),
    "ratings_no_margin": lambda: ratings_model("margin"),
    "ratings_no_massey": lambda: ratings_model("massey"),
    "ratings_seed_only": seed_only,
}
