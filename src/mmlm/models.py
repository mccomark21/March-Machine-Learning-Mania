"""Models. A model score counts only if it comes from mmlm.harness."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from xgboost import XGBRegressor

from mmlm.features import (
    FeatureBuilder,
    adjusted_ratings,
    box_score_stats,
    elo,
    massey_ranks,
    mean_margin,
    seed_number,
)
from mmlm.ratings import elo_carryover, margin_rating, massey_aggregate
from mmlm.womens import (
    CalibratedLogistic,
    GenderSplitModel,
    recency_margin_rating,
    schedule_strength,
)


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


CALIBRATIONS = ("spline", "logistic", "isotonic")


class MarginToProb:
    """A map from predicted point margin to win probability."""

    def __init__(self, kind: str):
        if kind not in CALIBRATIONS:
            raise ValueError(f"Unknown calibration {kind!r}. Use one of {CALIBRATIONS}.")
        self.kind = kind

    def fit(self, margin: np.ndarray, y: np.ndarray) -> MarginToProb:
        margin = np.asarray(margin, dtype=float)
        self.lo, self.hi = float(margin.min()), float(margin.max())
        if self.kind == "isotonic":
            self._f = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            self._f.fit(margin, y)
        else:
            steps = [StandardScaler()]
            if self.kind == "spline":
                steps.insert(0, SplineTransformer(n_knots=5, degree=3))
            self._f = make_pipeline(*steps, LogisticRegression(C=1.0))
            self._f.fit(margin.reshape(-1, 1), y)
        return self

    def predict(self, margin: np.ndarray) -> np.ndarray:
        # Clip to the fitted range, so that the spline does not extrapolate.
        m = np.clip(np.asarray(margin, dtype=float), self.lo, self.hi)
        if self.kind == "isotonic":
            return self._f.predict(m)
        return self._f.predict_proba(m.reshape(-1, 1))[:, 1]


@dataclass
class MarginModel:
    """An XGBoost regressor on point margin, then a map from margin to probability.

    The fit uses each game twice: once as given and once with the teams swapped (features
    and margin negated). The map from margin to probability is fit on out-of-fold margins
    of the training rows only. Predictions are clipped to [clip, 1 - clip] if clip > 0.
    """

    name: str
    builders: list[FeatureBuilder]
    calibration: str = "spline"
    clip: float = 0.0
    objective: str = "reg:squarederror"
    n_folds: int = 5
    random_state: int = 0
    uses_margin: bool = True
    _reg: object = field(default=None, repr=False)
    _map: object = field(default=None, repr=False)

    def _regressor(self) -> XGBRegressor:
        return XGBRegressor(
            objective=self.objective,
            n_estimators=300,
            learning_rate=0.02,
            max_depth=3,
            min_child_weight=20,
            subsample=0.6,
            colsample_bynode=0.8,
            reg_lambda=1.0,
            random_state=self.random_state,
            n_jobs=1,
        )

    def _fit_reg(self, x: np.ndarray, margin: np.ndarray) -> XGBRegressor:
        reg = self._regressor()
        reg.fit(np.vstack([x, -x]), np.concatenate([margin, -margin]))
        return reg

    @staticmethod
    def _margin(reg, x: np.ndarray) -> np.ndarray:
        # The mean of both team orders gives an antisymmetric prediction.
        return (reg.predict(x) - reg.predict(-x)) / 2.0

    def fit(self, x: pd.DataFrame, y: np.ndarray, margin: np.ndarray) -> MarginModel:
        xa = x.to_numpy(dtype=float)
        margin = np.asarray(margin, dtype=float)
        y = np.asarray(y)
        oof = np.zeros(len(xa))
        folds = KFold(min(self.n_folds, len(xa)), shuffle=True, random_state=self.random_state)
        for tr, te in folds.split(xa):
            oof[te] = self._margin(self._fit_reg(xa[tr], margin[tr]), xa[te])
        # Use both team orders, so that the map gives p(-m) = 1 - p(m).
        self._map = MarginToProb(self.calibration).fit(
            np.concatenate([oof, -oof]), np.concatenate([y, 1 - y])
        )
        self._reg = self._fit_reg(xa, margin)
        return self

    def predict_margin(self, x: pd.DataFrame) -> np.ndarray:
        return self._margin(self._reg, x.to_numpy(dtype=float))

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        p = self._map.predict(self.predict_margin(x))
        if self.clip > 0:
            p = np.clip(p, self.clip, 1.0 - self.clip)
        return p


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


MARGIN_BUILDERS = [seed_number, elo, mean_margin, box_score_stats, adjusted_ratings, massey_ranks]


def margin_spline() -> MarginModel:
    return MarginModel(name="margin_xgb_spline", builders=MARGIN_BUILDERS, calibration="spline")


def margin_spline_clip() -> MarginModel:
    return MarginModel(
        name="margin_xgb_spline_clip05",
        builders=MARGIN_BUILDERS,
        calibration="spline",
        clip=0.05,
    )


def margin_logistic() -> MarginModel:
    return MarginModel(name="margin_xgb_logistic", builders=MARGIN_BUILDERS, calibration="logistic")


def margin_isotonic() -> MarginModel:
    return MarginModel(name="margin_xgb_isotonic", builders=MARGIN_BUILDERS, calibration="isotonic")


# Women's models. The men's model stays `ratings_lr_full` in each of them.
WOMENS_FEATURES = [
    seed_number,
    margin_rating,
    recency_margin_rating,
    adjusted_ratings,
    schedule_strength,
]


def womens(name: str, builders: list[FeatureBuilder], calibrate: bool) -> GenderSplitModel:
    """Men: `ratings_lr_full`. Women: CalibratedLogistic on `builders`."""
    return GenderSplitModel(
        name=f"womens_{name}",
        by_gender={
            "M": ratings_model,
            "W": lambda: CalibratedLogistic(
                name=f"womens_{name}", builders=builders, calibrate=calibrate
            ),
        },
    )


MODELS = {
    "baseline": baseline,
    "ratings": ratings_model,
    "ratings_no_elo": lambda: ratings_model("elo"),
    "ratings_no_margin": lambda: ratings_model("margin"),
    "ratings_no_massey": lambda: ratings_model("massey"),
    "ratings_seed_only": seed_only,
    "margin_spline": margin_spline,
    "margin_spline_clip": margin_spline_clip,
    "margin_logistic": margin_logistic,
    "margin_isotonic": margin_isotonic,
    "womens_eff_lr": lambda: womens("eff_lr", WOMENS_FEATURES, calibrate=False),
    "womens_eff_cal": lambda: womens("eff_cal", WOMENS_FEATURES, calibrate=True),
    "womens_margin_cal": lambda: womens("margin_cal", [seed_number, margin_rating], True),
    "womens_recency_cal": lambda: womens(
        "recency_cal", [seed_number, recency_margin_rating, schedule_strength], True
    ),
}
