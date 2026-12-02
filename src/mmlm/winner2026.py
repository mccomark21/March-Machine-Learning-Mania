"""A port of the 2026 winner's model (harry / harrisonhoran), with no manual moves.

The source is his public notebook `harrisonhoran/harry-march-mania-2026-notebook`. This port
leaves out his injury deductions and his "edge sharpening". The wiki page
`docs/wiki/experiments/winner2026-model.md` lists every deviation from the notebook.

Features, per team and season S, from the pre-cutoff box scores of S:
- `opp_qlty_pts_won`: the sum of opponent quality points over all games. An opponent with
  a seed of 4 or better gives 6 points, another seeded opponent gives 4, any other team
  gives 0.25. The notebook column has this name, but its code sums over all games.
- `harry`: trimmed mean net efficiency, multiplied by three factors with fixed ranges.
- `avg_blk` (women only): trimmed mean blocks.
The model is an XGBRegressor of depth 2 on the 0/1 label, one per gender, with an isotonic
calibration on out-of-fold predictions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import trim_mean
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

from mmlm.features import seed_number
from mmlm.snapshot import SeasonSnapshot
from mmlm.womens import GenderSplitModel

POWER_CONFS = ("big_ten", "acc", "sec", "big_twelve", "big_east", "pac_twelve")

# The fixed ranges that the author chose by hand ("power_conf" and "top12" are multipliers).
SCALES = {
    "M": {"opp_pts": (-0.55, 0.55), "power_conf": (1.0, 1.3), "top12": (1.0, 1.2)},
    "W": {"opp_pts": (-0.5, 0.5), "power_conf": (1.0, 1.1)},
}

# The notebook uses week 6 of the AP poll from an external dataset. This port uses the AP
# rows of the Kaggle Massey ordinals: the last AP rank with RankingDayNum <= 44 (mid-December).
AP_WEEK6_LAST_DAY = 44
TRIM = 0.02

# The notebook's settings. Men: hparams["men"], women: hparams["women"].
XGB_COMMON = dict(
    eval_metric="rmse",
    n_estimators=4000,
    learning_rate=0.003,
    early_stopping_rounds=100,
    max_depth=2,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
)
XGB_GENDER = {
    "M": dict(min_child_weight=5, subsample=0.7),
    "W": dict(min_child_weight=3, subsample=0.8),
}


def _team_games(d: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game, with box-score values scaled for overtime."""
    adj = (40 + 5 * d.NumOT) / 40
    wposs = d.WFGA - d.WOR + d.WTO + 0.475 * d.WFTA
    lposs = d.LFGA - d.LOR + d.LTO + 0.475 * d.LFTA
    wnet = (d.WScore / wposs * 70 - d.LScore / lposs * 70) / adj
    w = pd.DataFrame({"TeamID": d.WTeamID, "Opp": d.LTeamID, "net": wnet, "blk": d.WBlk / adj})
    lo = pd.DataFrame({"TeamID": d.LTeamID, "Opp": d.WTeamID, "net": -wnet, "blk": d.LBlk / adj})
    return pd.concat([w, lo], ignore_index=True)


def _opp_points(opp: pd.Series, seeds: pd.DataFrame) -> np.ndarray:
    seed = seeds.set_index("TeamID").Seed.str[1:3].astype(int)
    s = opp.map(seed)
    return np.select([s <= 4, s <= 16], [6.0, 4.0], default=0.25)


def _minmax(x: pd.Series, lo: float, hi: float) -> pd.Series:
    span = x.max() - x.min()
    if not span > 0:
        return pd.Series(lo, index=x.index)
    return lo + (x - x.min()) / span * (hi - lo)


def _ap_top12(snap: SeasonSnapshot) -> pd.Series:
    """1 for a team in the AP top 12 at the last poll on or before AP_WEEK6_LAST_DAY."""
    m = snap.massey
    if m is None:
        return pd.Series(dtype=float)
    ap = m[(m.SystemName == "AP") & (m.Season == snap.season)]
    ap = ap[ap.RankingDayNum <= AP_WEEK6_LAST_DAY]
    if ap.empty:
        return pd.Series(dtype=float)
    ap = ap[ap.RankingDayNum == ap.RankingDayNum.max()]
    return (ap.set_index("TeamID").OrdinalRank <= 12).astype(float)


def winner_features(snap: SeasonSnapshot, drop: tuple[str, ...] = ()) -> pd.DataFrame:
    """The winner's team features for season S. See the module docstring.

    `drop` names multipliers to leave out of `harry` for an ablation: "opp_pts",
    "power_conf", or "top12". A dropped multiplier is 1 for every team.
    """
    cols = ["opp_qlty_pts_won", "harry"] + (["avg_blk"] if snap.gender == "W" else [])
    d = snap.regular_season_detailed
    if d is None or d.empty:
        return pd.DataFrame(columns=cols, dtype=float).rename_axis("TeamID")
    g = _team_games(d)
    g["opp_pts"] = _opp_points(g.Opp, snap.seeds)
    by = g.groupby("TeamID")
    out = by[["net", "blk", "opp_pts"]].agg(lambda x: trim_mean(x, TRIM))
    out["opp_qlty_pts_won"] = by.opp_pts.sum()
    scale = {k: v for k, v in SCALES[snap.gender].items() if k not in drop}
    conf = snap.conferences
    power = pd.Series(0.0, index=out.index)
    if conf is not None and len(conf):
        is_power = conf.set_index("TeamID").ConfAbbrev.isin(POWER_CONFS).astype(float)
        power = is_power.reindex(out.index).fillna(0.0)
    p_lo, p_hi = scale.get("power_conf", (1.0, 1.0))
    o_lo, o_hi = scale.get("opp_pts", (0.0, 0.0))
    factor = (1 + _minmax(out.opp_pts, o_lo, o_hi)) * (p_lo + power * (p_hi - p_lo))
    if "top12" in scale:
        t_lo, t_hi = scale["top12"]
        top12 = _ap_top12(snap).reindex(out.index).fillna(0.0)
        factor = factor * (t_lo + top12 * (t_hi - t_lo))
    out["harry"] = out.net * factor
    out["avg_blk"] = out.blk
    return out[cols].rename_axis("TeamID")


@dataclass
class WinnerXGB:
    """The winner's XGBRegressor fold ensemble with isotonic calibration, for one gender.

    The fit uses each game in both team orders (features negated, label flipped), as the
    notebook does. It fits one model per training season g, on the other training seasons,
    with early stopping on g. The out-of-fold predictions on each g fit the isotonic map.
    All folds use only the training rows, so no row of the scored season reaches the fit.
    With one training season, the folds are 5 random groups of games.
    The prediction is the mean of the fold models, then the isotonic map.
    """

    name: str
    builders: list
    gender: str
    random_state: int = 0
    uses_season: bool = True
    _models: list = field(default_factory=list, repr=False)
    _iso: object = field(default=None, repr=False)

    def _regressor(self) -> XGBRegressor:
        return XGBRegressor(
            **XGB_COMMON, **XGB_GENDER[self.gender], random_state=self.random_state, n_jobs=1
        )

    def _folds(self, season: np.ndarray) -> list[np.ndarray]:
        seasons = sorted(set(season.tolist()))
        if len(seasons) >= 2:
            return [season == s for s in seasons]
        n = len(season)
        kf = KFold(min(5, n), shuffle=True, random_state=self.random_state)
        masks = []
        for _, te in kf.split(np.arange(n)):
            m = np.zeros(n, dtype=bool)
            m[te] = True
            masks.append(m)
        return masks

    def fit(self, x: pd.DataFrame, y: np.ndarray, season: np.ndarray) -> WinnerXGB:
        xa = x.to_numpy(dtype=float)
        y = np.asarray(y, dtype=float)
        x2, y2 = np.vstack([xa, -xa]), np.concatenate([y, 1 - y])
        self._models, oof_p, oof_y = [], [], []
        for te in self._folds(np.asarray(season)):
            te2 = np.concatenate([te, te])
            reg = self._regressor()
            reg.fit(x2[~te2], y2[~te2], eval_set=[(x2[te2], y2[te2])], verbose=False)
            self._models.append(reg)
            oof_p.append(np.clip(reg.predict(x2[te2]), 0.01, 0.99))
            oof_y.append(y2[te2])
        self._iso = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
        self._iso.fit(np.concatenate(oof_p), np.concatenate(oof_y))
        return self

    def predict_raw(self, x: pd.DataFrame) -> np.ndarray:
        xa = x.to_numpy(dtype=float)
        return np.mean([m.predict(xa) for m in self._models], axis=0)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self._iso.predict(self.predict_raw(x))


def winner2026_model(drop: tuple[str, ...] = ()) -> GenderSplitModel:
    """Men: seed, quality points, harry rating. Women: the same plus blocks.

    `drop` leaves multipliers out of `harry` (see `winner_features`). It is for ablations.
    """
    name = "winner2026_model" + "".join(f"_no_{d}" for d in drop)

    def features(snap: SeasonSnapshot) -> pd.DataFrame:
        return winner_features(snap, drop)

    builders = [seed_number, winner_features if not drop else features]
    return GenderSplitModel(
        name=name,
        by_gender={
            g: (lambda g=g: WinnerXGB(name=name, builders=builders, gender=g)) for g in ("M", "W")
        },
    )
