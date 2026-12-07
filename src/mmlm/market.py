"""Team ratings from the pre-cutoff point spreads of season S (men only)."""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd

from mmlm.ratings import margin_rating
from mmlm.snapshot import SeasonSnapshot

# A season with fewer lines than this has no usable market rating.
MIN_LINES = 500
# Points. A line this far from the fit of all lines is likely a sign or a typing error.
OUTLIER = 12.0


class MissingSpreadsError(ValueError):
    """The snapshot has too few spreads, or a seeded team has no rating."""


def fit_lines(
    s: pd.DataFrame,
    teams: np.ndarray,
    prior: np.ndarray,
    alpha: float = 1.0,
    weight: np.ndarray | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Ridge fit: Spread = r[TeamA] - r[TeamB] + home * HomeA. Shrink r toward `prior`.

    Return the ratings, the home term and the residual of each line.
    """
    n, m = len(s), len(teams)
    x = np.zeros((n, m + 1))
    rows = np.arange(n)
    x[rows, np.searchsorted(teams, s.TeamA)] = 1.0
    x[rows, np.searchsorted(teams, s.TeamB)] = -1.0
    x[:, m] = s.HomeA
    y = s.Spread.to_numpy(dtype=float)
    w = np.ones(n) if weight is None else weight
    reg = np.full(m + 1, alpha)
    reg[m] = 1e-6  # Almost no shrinkage on the home term.
    b0 = np.append(prior, 0.0)
    xw = x * w[:, None]
    beta = b0 + np.linalg.solve(xw.T @ x + np.diag(reg), xw.T @ (y - x @ b0))
    return beta[:m], float(beta[m]), y - x @ beta


def market_rating(
    snap: SeasonSnapshot,
    use_prior: bool = False,
    half_life: float | None = None,
    alpha: float = 1.0,
) -> pd.DataFrame:
    """Return the column `market_rating`, in points, for season S.

    With `use_prior`, a team with few lines shrinks toward its results-based margin rating.
    Without it, the team shrinks toward 0, the average team. `half_life` (days) gives late
    lines more weight. The fit runs twice. The second fit drops lines more than OUTLIER
    points from the first fit. This filter reads spreads only, never a result.
    Raise MissingSpreadsError if the season has too few lines or a seeded team has no line.
    The error stops the run, so a season without spreads never becomes a feature of zeros.
    """
    s = snap.spreads
    n = 0 if s is None else len(s)
    if n < MIN_LINES:
        raise MissingSpreadsError(
            f"Season {snap.season} {snap.gender} has {n} pre-cutoff spreads. "
            f"The market rating needs {MIN_LINES}. Use --last-season to leave the season out."
        )
    lined = np.unique(s[["TeamA", "TeamB"]].to_numpy())
    no_line = sorted(set(snap.seeds.TeamID) - set(lined))
    if no_line and not use_prior:
        raise MissingSpreadsError(f"Season {snap.season}: seeded teams {no_line} have no spread.")
    results = margin_rating(snap).margin_rating
    teams = np.union1d(lined, results.index.to_numpy())
    zeros = np.zeros(len(teams))
    _, _, resid = fit_lines(s, teams, zeros, alpha)
    s = s[np.abs(resid) <= OUTLIER]
    prior = results.reindex(teams).fillna(0.0).to_numpy() if use_prior else zeros
    weight = None if half_life is None else 0.5 ** ((snap.cutoff - s.DayNum) / half_life)
    weight = None if weight is None else weight.to_numpy(dtype=float)
    r, _, _ = fit_lines(s, teams, prior, alpha, weight)
    return pd.DataFrame({"market_rating": r - r.mean()}, index=pd.Index(teams, name="TeamID"))


market_rating_prior = partial(market_rating, use_prior=True)
market_rating_prior_hl30 = partial(market_rating, use_prior=True, half_life=30.0)
