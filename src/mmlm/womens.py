"""Women's-specific features and models.

The women have no Massey ordinals, and their tournament has fewer upsets than the men's.
The builders here use only the pre-cutoff games and box scores of season S from the
SeasonSnapshot. `GenderSplitModel` lets one registered model use a different model per
gender, so that the men's model can stay as it is.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mmlm.features import FeatureBuilder
from mmlm.ratings import margin_rating
from mmlm.snapshot import SeasonSnapshot


def recency_margin_rating(
    snap: SeasonSnapshot, half_life: float = 30.0, alpha: float = 1.0, cap: float = 30.0
) -> pd.DataFrame:
    """Opponent-adjusted margin rating with more weight on late games of season S.

    A game on day d gets the weight 0.5 ** ((last_day - d) / half_life). The fit is the
    weighted ridge form of `mmlm.ratings.margin_rating`. The ratings have mean 0.
    """
    g = snap.regular_season
    col = "margin_rating_rw"
    if g.empty:
        return pd.DataFrame({col: pd.Series(dtype=float)}).rename_axis("TeamID")
    teams = np.unique(np.concatenate([g.WTeamID.to_numpy(), g.LTeamID.to_numpy()]))
    idx = {t: i for i, t in enumerate(teams)}
    n, m = len(g), len(teams)
    x = np.zeros((n, m + 1))
    rows = np.arange(n)
    x[rows, [idx[t] for t in g.WTeamID]] = 1.0
    x[rows, [idx[t] for t in g.LTeamID]] = -1.0
    x[:, m] = np.where(g.WLoc == "H", 1.0, np.where(g.WLoc == "A", -1.0, 0.0))
    y = np.minimum((g.WScore - g.LScore).to_numpy(dtype=float), cap)
    day = g.DayNum.to_numpy(dtype=float)
    w = 0.5 ** ((day.max() - day) / half_life)
    reg = alpha * np.eye(m + 1)
    reg[m, m] = 1e-6
    xw = x * w[:, None]
    beta = np.linalg.solve(xw.T @ x + reg, xw.T @ y)
    r = beta[:m] - beta[:m].mean()
    return pd.DataFrame({col: r}, index=pd.Index(teams, name="TeamID"))


def schedule_strength(snap: SeasonSnapshot) -> pd.DataFrame:
    """Mean margin rating of the opponents of each team, over the pre-cutoff games of S."""
    g = snap.regular_season
    if g.empty:
        return pd.DataFrame({"sos": pd.Series(dtype=float)}).rename_axis("TeamID")
    r = margin_rating(snap).margin_rating
    team = np.concatenate([g.WTeamID.to_numpy(), g.LTeamID.to_numpy()])
    opp = np.concatenate([g.LTeamID.to_numpy(), g.WTeamID.to_numpy()])
    sos = pd.Series(r.reindex(opp).to_numpy(), index=team).groupby(level=0).mean()
    return pd.DataFrame({"sos": sos}).rename_axis("TeamID")


@dataclass
class CalibratedLogistic:
    """Logistic regression with C and a logit slope chosen on the training rows only.

    1. For each C in `c_grid`, get out-of-fold logits by K-fold over the training rows.
    2. Keep the C with the lowest out-of-fold Brier score.
    3. Fit p = sigmoid(a * logit) on the out-of-fold logits of that C. No intercept, so
       that p(B beats A) = 1 - p(A beats B) holds.
    4. Refit on all training rows. Predict with the slope a.
    A slope a > 1 gives more confident predictions. NaN features become 0.
    """

    name: str
    builders: list[FeatureBuilder]
    c_grid: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0)
    calibrate: bool = True
    n_folds: int = 5
    random_state: int = 0
    C: float = field(default=1.0, init=False)
    slope: float = field(default=1.0, init=False)
    _pipe: object = field(default=None, repr=False)

    @staticmethod
    def _logit_model(c: float):
        # No centering and no intercept, so that negated features give 1 - p.
        return make_pipeline(
            StandardScaler(with_mean=False), LogisticRegression(C=c, fit_intercept=False)
        )

    def _oof_logits(self, x: np.ndarray, y: np.ndarray, c: float, w: np.ndarray) -> np.ndarray:
        oof = np.zeros(len(x))
        folds = KFold(min(self.n_folds, len(x)), shuffle=True, random_state=self.random_state)
        for tr, te in folds.split(x):
            m = self._logit_model(c).fit(x[tr], y[tr], logisticregression__sample_weight=w[tr])
            oof[te] = m.decision_function(x[te])
        return oof

    def fit(
        self, x: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> CalibratedLogistic:
        """Fit as described in the class docstring. `sample_weight` weights every step."""
        xa, y = x.fillna(0.0).to_numpy(dtype=float), np.asarray(y)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        best = None
        for c in self.c_grid:
            oof = self._oof_logits(xa, y, c, w)
            score = float(np.average((1.0 / (1.0 + np.exp(-oof)) - y) ** 2, weights=w))
            if best is None or score < best[0]:
                best = (score, c, oof)
        _, self.C, oof = best
        if self.calibrate:
            # Both team orders, so that the fit has no reason for an intercept.
            z = np.concatenate([oof, -oof]).reshape(-1, 1)
            t = np.concatenate([y, 1 - y])
            ww = np.concatenate([w, w])
            cal = LogisticRegression(C=1e6, fit_intercept=False).fit(z, t, sample_weight=ww)
            self.slope = float(cal.coef_[0, 0])
        self._pipe = self._logit_model(self.C).fit(xa, y, logisticregression__sample_weight=w)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        z = self._pipe.decision_function(x.fillna(0.0).to_numpy(dtype=float))
        return 1.0 / (1.0 + np.exp(-self.slope * z))


@dataclass
class GenderSplitModel:
    """One registered model name with a separate model factory per gender.

    The harness calls `for_gender` before it reads the builders or fits the model.
    """

    name: str
    by_gender: dict[str, Callable[[], object]]

    def for_gender(self, gender: str):
        return self.by_gender[gender]()


def gender_factory(model_factory, gender: str):
    """Return a factory that gives the model of `gender`.

    A model with no `for_gender` method is the same for every gender.
    """

    def make():
        m = model_factory()
        return m.for_gender(gender) if hasattr(m, "for_gender") else m

    return make
