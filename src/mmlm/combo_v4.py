"""combo_v4: the untested model-only ideas of the 2026 top 10, added to combo_v1.

The ideas are candidates. Nested forward selection inside the training rows decides
which ones the model uses. No row of the scored season reaches a choice.

1. `glm_quality`: a Gaussian GLM team-quality rating (raddar), fit on the pre-cutoff
   games of season S.
2. `colley_rating` and `srs_rating`: the Colley matrix rating and the Simple Rating System.
3. `margin_rating_ot`: the margin rating with each margin scaled to 40 minutes. The box
   score rates in `box_score_stats` are per possession or per minute already.
4. `NestedSymLogistic`: time-decay sample weights exp(-r * age), with r chosen nested.
5. `mmlm.models.SeedAvgMarginModel`: the XGBoost margin model, averaged over several random seeds.
6. `NestedSymLogistic`: backward elimination of feature groups, inside the nested loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mmlm.features import FeatureBuilder
from mmlm.snapshot import SeasonSnapshot
from mmlm.womens import CalibratedLogistic


def _team_design(g: pd.DataFrame, home: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return the team IDs and the design matrix: +1 winner, -1 loser, and a home column."""
    teams = np.unique(np.concatenate([g.WTeamID.to_numpy(), g.LTeamID.to_numpy()]))
    idx = {t: i for i, t in enumerate(teams)}
    n, m = len(g), len(teams)
    x = np.zeros((n, m + int(home)))
    rows = np.arange(n)
    x[rows, [idx[t] for t in g.WTeamID]] = 1.0
    x[rows, [idx[t] for t in g.LTeamID]] = -1.0
    if home:
        x[:, m] = np.where(g.WLoc == "H", 1.0, np.where(g.WLoc == "A", -1.0, 0.0))
    return teams, x


def _empty(col: str) -> pd.DataFrame:
    return pd.DataFrame({col: pd.Series(dtype=float)}).rename_axis("TeamID")


def ot_scale(g: pd.DataFrame) -> np.ndarray:
    """Return 40 / minutes for each game. An overtime period is 5 minutes."""
    return 40.0 / (40.0 + 5.0 * g.NumOT.to_numpy(dtype=float))


def _least_squares_rating(
    g: pd.DataFrame, y: np.ndarray, home: bool, col: str, alpha: float = 1e-3
) -> pd.DataFrame:
    teams, x = _team_design(g, home)
    m = len(teams)
    beta = np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T @ y)
    r = beta[:m] - beta[:m].mean()
    return pd.DataFrame({col: r}, index=pd.Index(teams, name="TeamID"))


def glm_quality(snap: SeasonSnapshot) -> pd.DataFrame:
    """raddar's team quality: a Gaussian GLM of point margin on team and opponent effects.

    The margin is not capped. The fit has a home term and almost no shrinkage.
    """
    g = snap.regular_season
    if g.empty:
        return _empty("glm_quality")
    y = (g.WScore - g.LScore).to_numpy(dtype=float)
    return _least_squares_rating(g, y, home=True, col="glm_quality")


def srs_rating(snap: SeasonSnapshot) -> pd.DataFrame:
    """Simple Rating System: mean margin plus mean opponent rating, solved as least squares.

    The fixed point of SRS is the least-squares fit of margin = r_team - r_opp, with no
    home term.
    """
    g = snap.regular_season
    if g.empty:
        return _empty("srs")
    y = (g.WScore - g.LScore).to_numpy(dtype=float)
    return _least_squares_rating(g, y, home=False, col="srs")


def colley_rating(snap: SeasonSnapshot) -> pd.DataFrame:
    """Colley matrix rating. It uses only wins and losses, not margins.

    Solve C r = b with C = 2I + diag(games) - (games between i and j), b = 1 + (w - l) / 2.
    """
    g = snap.regular_season
    if g.empty:
        return _empty("colley")
    teams, x = _team_design(g, home=False)
    c = 2.0 * np.eye(len(teams)) + x.T @ x
    b = 1.0 + x.sum(axis=0) / 2.0
    r = np.linalg.solve(c, b)
    return pd.DataFrame({"colley": r}, index=pd.Index(teams, name="TeamID"))


def margin_rating_ot(snap: SeasonSnapshot, alpha: float = 1.0, cap: float = 30.0) -> pd.DataFrame:
    """`mmlm.ratings.margin_rating` with each margin scaled to 40 minutes before the cap."""
    g = snap.regular_season
    if g.empty:
        return _empty("margin_rating_ot")
    y = np.minimum((g.WScore - g.LScore).to_numpy(dtype=float) * ot_scale(g), cap)
    teams, x = _team_design(g, home=True)
    m = len(teams)
    reg = alpha * np.eye(m + 1)
    reg[m, m] = 1e-6
    beta = np.linalg.solve(x.T @ x + reg, x.T @ y)
    r = beta[:m] - beta[:m].mean()
    return pd.DataFrame({"margin_rating_ot": r}, index=pd.Index(teams, name="TeamID"))


def decay_weights(season: np.ndarray, ref: int, rate: float) -> np.ndarray:
    """Weight exp(-rate * age) with age = ref - season. The newest season has age 1."""
    return np.exp(-rate * (ref - np.asarray(season, dtype=float)))


def _quick_brier(xtr, ytr, wtr, xte, yte) -> float:
    """Brier score of a symmetric logistic fit (C = 1, no intercept) with sample weights."""
    pipe = make_pipeline(
        StandardScaler(with_mean=False), LogisticRegression(C=1.0, fit_intercept=False)
    )
    pipe.fit(xtr, ytr, logisticregression__sample_weight=wtr)
    return float(np.mean((pipe.predict_proba(xte)[:, 1] - yte) ** 2))


@dataclass
class NestedSymLogistic:
    """A symmetric CalibratedLogistic with nested time decay and backward elimination.

    The fit uses only the training rows. The inner score is the mean Brier score over the
    last `inner_seasons` training seasons t. For each t, a quick symmetric logistic model
    trains on the seasons before t only.

    1. Choose the decay rate r in `rates` on all feature groups.
    2. If `eliminate`, remove feature groups one at a time. Each step removes the group
       whose removal gives the lowest inner score, if that score is lower than the score
       before the step. One group always stays.
    3. Fit a CalibratedLogistic on the kept groups with the weights exp(-r * age).

    A feature group is the set of columns of one builder.
    """

    name: str
    builders: list[FeatureBuilder]
    rates: tuple[float, ...] = (0.0,)
    eliminate: bool = False
    inner_seasons: int = 3
    uses_season: bool = True
    rate_: float = field(default=0.0, repr=False)
    groups_: list[str] | None = field(default=None, repr=False)
    _model: CalibratedLogistic | None = field(default=None, repr=False)
    _cols: list[str] | None = field(default=None, repr=False)

    def __post_init__(self):
        self._group_names = [getattr(b, "__name__", f"g{i}") for i, b in enumerate(self.builders)]

    def _inner_score(self, x, y, season, cols, rate) -> float:
        seasons = sorted(set(season.tolist()))
        inner = seasons[1:][-self.inner_seasons :]
        if not inner or not cols:
            return 0.0
        xa = x[cols].fillna(0.0).to_numpy(dtype=float)
        losses = []
        for t in inner:
            tr, te = season < t, season == t
            w = decay_weights(season[tr], t, rate)
            losses.append(_quick_brier(xa[tr], y[tr], w, xa[te], y[te]))
        return float(np.mean(losses))

    def fit(self, x: pd.DataFrame, y: np.ndarray, season: np.ndarray) -> NestedSymLogistic:
        y, season = np.asarray(y), np.asarray(season)
        groups = column_groups(x.columns, self._group_names)
        keep = [g for g in groups if groups[g]]
        cols = [c for g in keep for c in groups[g]]
        scores = {r: self._inner_score(x, y, season, cols, r) for r in self.rates}
        self.rate_ = min(self.rates, key=lambda r: (scores[r], r))
        best = scores[self.rate_]
        while self.eliminate and len(keep) > 1:
            trials = []
            for g in keep:
                rest = [c for h in keep if h != g for c in groups[h]]
                trials.append((self._inner_score(x, y, season, rest, self.rate_), g))
            score, g = min(trials)
            if score >= best:
                break
            best = score
            keep.remove(g)
        self.groups_ = keep
        self._cols = [c for g in keep for c in groups[g]]
        w = decay_weights(season, int(season.max()) + 1, self.rate_)
        self._model = CalibratedLogistic(name=self.name, builders=[])
        self._model.fit(x[self._cols], y, sample_weight=w)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self._model.predict(x[self._cols])


def column_groups(columns, group_names: list[str]) -> dict[str, list[str]]:
    """Map each group name to its columns. A column belongs to the group `<name>__...`."""
    return {g: [c for c in columns if c.startswith(f"{g}__")] for g in group_names}


def grouped(builder: FeatureBuilder, group: str) -> FeatureBuilder:
    """Return a builder that prefixes each column of `builder` with `<group>__`."""

    def build(snap):
        return builder(snap).add_prefix(f"{group}__")

    build.__name__ = group
    return build
