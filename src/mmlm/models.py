"""Models. A model score counts only if it comes from mmlm.harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from xgboost import XGBRegressor

from mmlm.availability import VARIANTS as AVAILABILITY_VARIANTS
from mmlm.combo_v4 import (
    NestedSymLogistic,
    colley_rating,
    glm_quality,
    grouped,
    margin_rating_ot,
    srs_rating,
)
from mmlm.features import (
    FeatureBuilder,
    adjusted_ratings,
    box_score_stats,
    elo,
    massey_ranks,
    mean_margin,
    quality_win_points,
    seed_number,
)
from mmlm.harness import brier, check_train_seasons
from mmlm.ratings import (
    MarginParams,
    elo_carryover,
    margin_rating,
    margin_rating_v2,
    massey_aggregate,
    massey_log_mean,
)
from mmlm.winner2026 import WinnerXGB, winner2026_model, winner_features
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


# Tuned margin ratings (ratings v2). Each variant changes one setting of the v1 margin
# rating (alpha 1, cap 30, equal weights), except where the key names two changes.
MARGIN_VARIANTS = {
    "base": MarginParams(),
    "hl30": MarginParams(half_life=30.0),
    "hl60": MarginParams(half_life=60.0),
    "cap15": MarginParams(cap=15.0),
    "cap20": MarginParams(cap=20.0),
    "nocap": MarginParams(cap=1000.0),
    "a01": MarginParams(alpha=0.1),
    "a5": MarginParams(alpha=5.0),
    "a20": MarginParams(alpha=20.0),
    "poss": MarginParams(per_poss=True, cap=40.0),
    "od": MarginParams(split=True),
    # Second round, after alpha 0.1 was the best single change.
    "a001": MarginParams(alpha=0.01),
    "a01_poss": MarginParams(alpha=0.1, per_poss=True, cap=40.0),
    "a01_nocap": MarginParams(alpha=0.1, cap=1000.0),
}


def margin_builder(key: str, p: MarginParams | None = None) -> FeatureBuilder:
    """Return a builder for the margin variant `key`. Its columns start with `mr_<key>`."""
    params = MARGIN_VARIANTS[key] if p is None else p
    b = partial(margin_rating_v2, p=params, name=f"mr_{key}")
    b.__name__ = f"margin_rating_v2_{key}"
    return b


def ratings_v2(key: str, C: float = 1.0) -> LogisticModel:
    """Seed, one margin variant, and the Massey aggregate. No Elo."""
    suffix = key if C == 1.0 else f"{key}_C{C:g}"
    return LogisticModel(
        name=f"ratings_v2_{suffix}",
        builders=[seed_number, margin_builder(key), massey_aggregate],
        C=C,
    )


@dataclass
class NestedLogistic:
    """Logistic regression that picks its feature set and C inside the training rows.

    Each candidate is a list of column prefixes. The fit scores each (candidate, C) pair by a
    forward-only inner loop: for each of the last `inner_seasons` training seasons t, fit on
    the training seasons before t and score Brier on t. The best pair is then fit on all
    training rows. No row of the scored season reaches the fit, so the choice is nested.
    """

    name: str
    builders: list[FeatureBuilder]
    candidates: dict[str, list[str]]
    Cs: tuple[float, ...] = (0.1, 1.0, 10.0)
    inner_seasons: int = 4
    uses_season: bool = True
    choice: tuple[str, float] | None = None
    _model: LogisticModel | None = field(default=None, repr=False)
    _cols: list[str] | None = field(default=None, repr=False)

    def _columns(self, x: pd.DataFrame, prefixes: list[str]) -> list[str]:
        return [c for c in x.columns if any(c.startswith(p) for p in prefixes)]

    def fit(self, x: pd.DataFrame, y: np.ndarray, season: np.ndarray) -> NestedLogistic:
        y = np.asarray(y)
        season = np.asarray(season)
        seasons = sorted(set(season.tolist()))
        inner = [t for t in seasons[1:]][-self.inner_seasons :]
        best = None
        for cand, prefixes in self.candidates.items():
            cols = self._columns(x, prefixes)
            for c in self.Cs:
                if not inner:
                    score = 0.0
                else:
                    losses = []
                    for t in inner:
                        tr, te = season < t, season == t
                        m = LogisticModel(name="inner", builders=[], C=c)
                        m.fit(x.loc[tr, cols], y[tr])
                        losses.append(float(np.mean((m.predict(x.loc[te, cols]) - y[te]) ** 2)))
                    score = float(np.mean(losses))
                if best is None or score < best[0]:
                    best = (score, cand, c, cols)
        _, cand, c, cols = best
        self.choice = (cand, c)
        self._cols = cols
        self._model = LogisticModel(name="final", builders=[], C=c).fit(x[cols], y)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self._model.predict(x[self._cols])


def ratings_v2_nested() -> NestedLogistic:
    """Pick the margin variant and C per fold by inner forward validation."""
    keys = list(MARGIN_VARIANTS)
    base = ["seed_diff", "massey_"]
    return NestedLogistic(
        name="ratings_v2_nested",
        builders=[seed_number, massey_aggregate] + [margin_builder(k) for k in keys],
        candidates={k: base + [f"mr_{k}_diff", f"mr_{k}_off", f"mr_{k}_def"] for k in keys},
    )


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


# The margin model with the rating features added: margin rating and the mean log rank
# over nine Massey systems. The seed is already in MARGIN_BUILDERS.
MARGIN_RATING_BUILDERS = [*MARGIN_BUILDERS, margin_rating, massey_log_mean]


def margin_ratings_logistic() -> MarginModel:
    return MarginModel(
        name="margin_xgb_ratings_logistic",
        builders=MARGIN_RATING_BUILDERS,
        calibration="logistic",
    )


def prefixed(builder: FeatureBuilder, tag: str) -> FeatureBuilder:
    """Return a builder that gives each output column of `builder` the prefix `tag`."""

    def build(snap):
        return builder(snap).add_prefix(tag)

    build.__name__ = f"{tag}{getattr(builder, '__name__', 'builder')}"
    return build


@dataclass
class BlendModel:
    """A weighted mean of the probabilities of two models: w * p0 + (1 - w) * p1.

    Each component gets only its own feature columns. The blend prefixes the columns of
    component i with "c<i>__" and strips the prefix again before the component sees them.

    The fit chooses w with nested forward-only validation inside the training rows. For
    each training season t after the first, the components train on the seasons before t
    and predict t. The w on `weight_grid` with the lowest Brier score over these
    out-of-fold predictions wins. With fewer than two training seasons, w is
    `default_weight`. Then both components train on all training rows.

    `spaces` lists the spaces the blend may mix in. SPACE_PROB mixes probabilities.
    SPACE_LOGIT mixes log-odds, then maps the result back to a probability. With more than
    one space, the fit chooses the (space, w) pair with the lowest out-of-fold Brier score.
    Ties go to the earlier space and to the smaller w. With no out-of-fold rows, the space
    is the first in `spaces`.
    """

    name: str
    components: tuple
    weight_grid: tuple = tuple(np.round(np.linspace(0.0, 1.0, 21), 2))
    default_weight: float = 0.5
    spaces: tuple[str, ...] = ("prob",)
    uses_margin: bool = True
    uses_season: bool = True
    weight_: float = field(default=float("nan"), repr=False)
    space_: str = field(default="", repr=False)
    _models: list = field(default=None, repr=False)

    def __post_init__(self):
        if len(self.components) != 2:
            raise ValueError("A blend needs exactly two component model factories.")
        unknown = [sp for sp in self.spaces if sp not in BLEND_SPACES]
        if not self.spaces or unknown:
            raise ValueError(f"Unknown blend spaces {unknown}. Use some of {BLEND_SPACES}.")
        self.builders = [
            prefixed(b, self._tag(i)) for i, f in enumerate(self.components) for b in f().builders
        ]

    @staticmethod
    def _tag(i: int) -> str:
        return f"c{i}__"

    def _cols(self, x: pd.DataFrame, i: int) -> pd.DataFrame:
        tag = self._tag(i)
        cols = [c for c in x.columns if c.startswith(tag)]
        return x[cols].rename(columns=lambda c: c[len(tag) :])

    def _fit_all(self, x, y, margin, season) -> list:
        return [
            _fit_any(f(), self._cols(x, i), y, margin, season)
            for i, f in enumerate(self.components)
        ]

    def _probs(self, models, x) -> list[np.ndarray]:
        return [m.predict(self._cols(x, i)) for i, m in enumerate(models)]

    def fit(self, x: pd.DataFrame, y: np.ndarray, margin: np.ndarray, season: np.ndarray):
        y, margin, season = np.asarray(y), np.asarray(margin, dtype=float), np.asarray(season)
        oof_p, oof_y = [], []
        for t in sorted(set(season.tolist()))[1:]:
            tr, te = season < t, season == t
            check_train_seasons(season[tr], t)
            models = self._fit_all(x[tr], y[tr], margin[tr], season[tr])
            oof_p.append(np.column_stack(self._probs(models, x[te])))
            oof_y.append(y[te])
        self.space_, self.weight_ = self.spaces[0], self.default_weight
        if oof_p:
            p, yy = np.vstack(oof_p), np.concatenate(oof_y)
            best = np.inf
            for sp in self.spaces:
                for w in self.weight_grid:
                    loss = brier(mix(sp, float(w), p[:, 0], p[:, 1]), yy)
                    if loss < best - 1e-12:
                        best, self.space_, self.weight_ = loss, sp, float(w)
        self._models = self._fit_all(x, y, margin, season)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        p0, p1 = self._probs(self._models, x)
        return mix(self.space_, self.weight_, p0, p1)


SPACE_PROB, SPACE_LOGIT = "prob", "logit"
BLEND_SPACES = (SPACE_PROB, SPACE_LOGIT)
LOGIT_EPS = 1e-6


def mix(space: str, w: float, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Return the weighted mean w * p0 + (1 - w) * p1 in probability or log-odds space.

    In SPACE_LOGIT, the probabilities are clipped to [LOGIT_EPS, 1 - LOGIT_EPS] first.
    """
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    if space == SPACE_PROB:
        return w * p0 + (1.0 - w) * p1
    if space == SPACE_LOGIT:
        q0, q1 = (np.clip(p, LOGIT_EPS, 1.0 - LOGIT_EPS) for p in (p0, p1))
        z = w * np.log(q0 / (1.0 - q0)) + (1.0 - w) * np.log(q1 / (1.0 - q1))
        return 1.0 / (1.0 + np.exp(-z))
    raise ValueError(f"Unknown blend space {space!r}. Use one of {BLEND_SPACES}.")


def blend_ratings_margin() -> BlendModel:
    return BlendModel(
        name="blend_ratings_lr_full_margin_xgb_logistic",
        components=(ratings_model, margin_logistic),
    )


def blend_ratings_margin_ratings() -> BlendModel:
    return BlendModel(
        name="blend_ratings_lr_full_margin_xgb_ratings_logistic",
        components=(ratings_model, margin_ratings_logistic),
    )


# combo_v1: one model per gender. Men: a blend of the symmetric ratings v2 model and the
# margin model with rating features. Women: the `womens_margin_cal` model.
def ratings_v2_sym() -> CalibratedLogistic:
    """Seed, the `a01_poss` margin rating, and the Massey aggregate, made symmetric.

    The features are pair differences. The fit has no intercept and no centering, so
    p(B beats A) = 1 - p(A beats B). C and the logit slope come from the training rows only.
    """
    return CalibratedLogistic(
        name="ratings_v2_sym_a01_poss",
        builders=[seed_number, margin_builder("a01_poss"), massey_aggregate],
    )


def blend_sym_margin_ratings() -> BlendModel:
    return BlendModel(
        name="blend_ratings_v2_sym_margin_xgb_ratings_logistic",
        components=(ratings_v2_sym, margin_ratings_logistic),
    )


def combo_v1() -> GenderSplitModel:
    """Men: `blend_sym_margin_ratings`. Women: CalibratedLogistic on seed and margin rating."""
    return GenderSplitModel(
        name="combo_v1",
        by_gender={
            "M": blend_sym_margin_ratings,
            "W": lambda: CalibratedLogistic(
                name="womens_margin_cal", builders=[seed_number, margin_rating]
            ),
        },
    )


class SymmetricIsotonic:
    """Isotonic map from probability to probability, fit on both team orders.

    The prediction is (f(p) + 1 - f(1 - p)) / 2, so that q(1 - p) = 1 - q(p). The output is
    bounded to [ISO_BOUNDS], the bounds of the 1st-place 2026 calibrator.
    """

    def fit(self, p: np.ndarray, y: np.ndarray) -> SymmetricIsotonic:
        p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
        lo, hi = ISO_BOUNDS
        self._f = IsotonicRegression(out_of_bounds="clip", y_min=lo, y_max=hi)
        self._f.fit(np.concatenate([p, 1 - p]), np.concatenate([y, 1 - y]))
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        return (self._f.predict(p) + 1.0 - self._f.predict(1.0 - p)) / 2.0


ISO_BOUNDS = (0.001, 0.999)
CAL_NONE, CAL_ISOTONIC = "none", "isotonic"


def _fit_any(model, x: pd.DataFrame, y: np.ndarray, margin: np.ndarray, season: np.ndarray):
    kwargs = {}
    if getattr(model, "uses_margin", False):
        kwargs["margin"] = margin
    if getattr(model, "uses_season", False):
        kwargs["season"] = season
    return model.fit(x, y, **kwargs)


def forward_calibrated(
    oof: dict[int, np.ndarray], oof_y: dict[int, np.ndarray], min_seasons: int
) -> dict[int, np.ndarray]:
    """Calibrate the out-of-fold predictions of each season t with earlier seasons only.

    For season t, a SymmetricIsotonic map is fit on the predictions of the seasons before
    t. With fewer than `min_seasons` earlier seasons, the predictions of t stay as they are.
    """
    out = {}
    for t in sorted(oof):
        prev = [s for s in oof if s < t]
        if len(prev) < min_seasons:
            out[t] = oof[t]
            continue
        cal = SymmetricIsotonic().fit(
            np.concatenate([oof[s] for s in prev]), np.concatenate([oof_y[s] for s in prev])
        )
        out[t] = cal.predict(oof[t])
    return out


@dataclass
class ForwardSelect:
    """Choose one candidate model and one calibration by nested forward-only validation.

    The fit uses only the training rows. For each training season t after the first, every
    candidate trains on the seasons before t and predicts t. For the calibration
    "isotonic", the predictions of t then pass through a SymmetricIsotonic map that is fit
    on the out-of-fold predictions of the seasons before t only. The (candidate,
    calibration) pair with the lowest Brier score over all out-of-fold rows wins. Ties go
    to the first candidate and to "none". Then the chosen candidate trains on all training
    rows. Its calibrator is fit on all its out-of-fold predictions.

    Each candidate gets only its own feature columns, with the prefix "k<i>__".
    """

    name: str
    candidates: dict
    calibrations: tuple[str, ...] = (CAL_NONE, CAL_ISOTONIC)
    min_cal_seasons: int = 2
    uses_margin: bool = True
    uses_season: bool = True
    choice: tuple[str, str] | None = field(default=None, repr=False)
    _model: object = field(default=None, repr=False)
    _cal: object = field(default=None, repr=False)

    def __post_init__(self):
        self._keys = list(self.candidates)
        self.builders = [
            prefixed(b, self._tag(i))
            for i, k in enumerate(self._keys)
            for b in self.candidates[k]().builders
        ]

    @staticmethod
    def _tag(i: int) -> str:
        return f"k{i}__"

    def _cols(self, x: pd.DataFrame, i: int) -> pd.DataFrame:
        tag = self._tag(i)
        cols = [c for c in x.columns if c.startswith(tag)]
        return x[cols].rename(columns=lambda c: c[len(tag) :])

    def fit(self, x: pd.DataFrame, y: np.ndarray, margin: np.ndarray, season: np.ndarray):
        y, margin, season = np.asarray(y), np.asarray(margin, dtype=float), np.asarray(season)
        oof = {k: {} for k in self._keys}
        oof_y = {}
        for t in sorted(set(season.tolist()))[1:]:
            tr, te = season < t, season == t
            check_train_seasons(season[tr], t)
            oof_y[t] = y[te]
            for i, k in enumerate(self._keys):
                m = _fit_any(
                    self.candidates[k](), self._cols(x[tr], i), y[tr], margin[tr], season[tr]
                )
                oof[k][t] = m.predict(self._cols(x[te], i))
        best = (np.inf, self._keys[0], CAL_NONE)
        if oof_y:
            yy = np.concatenate([oof_y[t] for t in sorted(oof_y)])
            for k in self._keys:
                for cal in self.calibrations:
                    p = (
                        oof[k]
                        if cal == CAL_NONE
                        else forward_calibrated(oof[k], oof_y, self.min_cal_seasons)
                    )
                    score = brier(np.concatenate([p[t] for t in sorted(p)]), yy)
                    if score < best[0] - 1e-12:
                        best = (score, k, cal)
        _, k, cal = best
        self.choice = (k, cal)
        i = self._keys.index(k)
        self._model = _fit_any(self.candidates[k](), self._cols(x, i), y, margin, season)
        self._cal = None
        if cal == CAL_ISOTONIC and len(oof_y) >= self.min_cal_seasons:
            ts = sorted(oof_y)
            self._cal = SymmetricIsotonic().fit(
                np.concatenate([oof[k][t] for t in ts]), np.concatenate([oof_y[t] for t in ts])
            )
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        i = self._keys.index(self.choice[0])
        p = self._model.predict(self._cols(x, i))
        return p if self._cal is None else self._cal.predict(p)


# combo_v2: combo_v1 plus the quality-win points feature, a forward-only isotonic
# calibrator, and for the women a logistic + XGBoost blend. ForwardSelect chooses among
# them per gender and per fold.
def ratings_v2_sym_qw() -> CalibratedLogistic:
    return CalibratedLogistic(
        name="ratings_v2_sym_a01_poss_qw",
        builders=[seed_number, margin_builder("a01_poss"), massey_aggregate, quality_win_points],
    )


def margin_ratings_qw_logistic() -> MarginModel:
    return MarginModel(
        name="margin_xgb_ratings_qw_logistic",
        builders=[*MARGIN_RATING_BUILDERS, quality_win_points],
        calibration="logistic",
    )


def blend_sym_margin_ratings_qw() -> BlendModel:
    return BlendModel(
        name="blend_ratings_v2_sym_qw_margin_xgb_ratings_qw_logistic",
        components=(ratings_v2_sym_qw, margin_ratings_qw_logistic),
    )


def womens_margin_cal() -> CalibratedLogistic:
    return CalibratedLogistic(name="womens_margin_cal", builders=[seed_number, margin_rating])


def womens_margin_cal_qw() -> CalibratedLogistic:
    return CalibratedLogistic(
        name="womens_margin_cal_qw", builders=[seed_number, margin_rating, quality_win_points]
    )


def womens_blend_qw() -> BlendModel:
    return BlendModel(
        name="blend_womens_margin_cal_qw_margin_xgb_ratings_qw_logistic",
        components=(womens_margin_cal_qw, margin_ratings_qw_logistic),
    )


def combo_v2_variant(
    name: str, qw: bool = True, cal: bool = True, women_blend: bool = True
) -> GenderSplitModel:
    """combo_v2 with each idea on or off. Off removes the idea from the candidate set."""
    men = {"base": blend_sym_margin_ratings}
    women = {"base": womens_margin_cal}
    if qw:
        men["qw"] = blend_sym_margin_ratings_qw
        women["qw"] = womens_margin_cal_qw
    if women_blend:
        women["blend_qw" if qw else "blend"] = (
            womens_blend_qw
            if qw
            else lambda: BlendModel(
                name="blend_womens_margin_cal_margin_xgb_ratings_logistic",
                components=(womens_margin_cal, margin_ratings_logistic),
            )
        )
    cals = (CAL_NONE, CAL_ISOTONIC) if cal else (CAL_NONE,)
    return GenderSplitModel(
        name=name,
        by_gender={
            "M": lambda: ForwardSelect(name=f"{name}_M", candidates=men, calibrations=cals),
            "W": lambda: ForwardSelect(name=f"{name}_W", candidates=women, calibrations=cals),
        },
    )


def combo_v2() -> GenderSplitModel:
    return combo_v2_variant("combo_v2")


# combo_v3: per gender, a nested forward-only blend of the combo_v1 model and the
# winner2026 model. combo_v3 chooses the space and the weight together. The _prob and
# _logit variants fix the space.
def _winner(gender: str) -> WinnerXGB:
    return WinnerXGB(
        name="winner2026_model", builders=[seed_number, winner_features], gender=gender
    )


def combo_v3_variant(name: str, spaces: tuple[str, ...]) -> GenderSplitModel:
    base = {"M": blend_sym_margin_ratings, "W": womens_margin_cal}
    return GenderSplitModel(
        name=name,
        by_gender={
            g: partial(
                BlendModel,
                name=f"{name}_{g}",
                components=(base[g], partial(_winner, g)),
                spaces=spaces,
            )
            for g in ("M", "W")
        },
    )


# combo_v4: the untested model-only ideas of the 2026 top 10. See mmlm.combo_v4.
class _SeedEnsemble:
    """The mean prediction of several regressors."""

    def __init__(self, regs: list):
        self.regs = regs

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.mean([r.predict(x) for r in self.regs], axis=0)


@dataclass
class SeedAvgMarginModel(MarginModel):
    """MarginModel whose regressor is the mean of `n_seeds` XGBoost fits with other seeds."""

    n_seeds: int = 5

    def _fit_reg(self, x: np.ndarray, margin: np.ndarray) -> _SeedEnsemble:
        regs = []
        for k in range(self.n_seeds):
            reg = self._regressor().set_params(random_state=self.random_state + k)
            reg.fit(np.vstack([x, -x]), np.concatenate([margin, -margin]))
            regs.append(reg)
        return _SeedEnsemble(regs)


V4_IDEAS = ("glm", "colley_srs", "ot", "decay", "seedavg", "bfe")
DECAY_RATES = (0.0, 0.1, 0.2)


def _v4_rating_builders(ideas: set[str]) -> list[FeatureBuilder]:
    out = [glm_quality] if "glm" in ideas else []
    if "colley_srs" in ideas:
        out += [colley_rating, srs_rating]
    return out


def _v4_logistic(name: str, base: list[FeatureBuilder], ideas: set[str]) -> NestedSymLogistic:
    builders = [*base, *_v4_rating_builders(ideas)]
    return NestedSymLogistic(
        name=name,
        builders=[grouped(b, getattr(b, "__name__", f"g{i}")) for i, b in enumerate(builders)],
        rates=DECAY_RATES if "decay" in ideas else (0.0,),
        eliminate="bfe" in ideas,
    )


def _v4_margin(ideas: set[str]) -> MarginModel:
    mr = margin_rating_ot if "ot" in ideas else margin_rating
    builders = [*MARGIN_BUILDERS, mr, massey_log_mean, *_v4_rating_builders(ideas)]
    return SeedAvgMarginModel(
        name="margin_xgb_v4",
        builders=builders,
        calibration="logistic",
        n_seeds=5 if "seedavg" in ideas else 1,
    )


def combo_v4_variant(name: str, ideas: set[str] = frozenset(V4_IDEAS)) -> GenderSplitModel:
    """combo_v1 plus a `v4` candidate per gender. ForwardSelect picks per fold.

    Men: combo_v1's blend, or a blend of a NestedSymLogistic (seed, a01_poss margin rating,
    Massey aggregate, and the new ratings) and the margin model with the new ratings.
    Women: `womens_margin_cal`, or a NestedSymLogistic on seed, margin rating, and the new
    ratings. `ideas` lists the ideas that the `v4` candidates use.
    """
    ideas = set(ideas)
    unknown = ideas - set(V4_IDEAS)
    if unknown:
        raise ValueError(f"Unknown combo_v4 ideas {sorted(unknown)}. Use some of {V4_IDEAS}.")
    w_margin = margin_rating_ot if "ot" in ideas else margin_rating

    def men_v4():
        return BlendModel(
            name=f"{name}_men_blend",
            components=(
                lambda: _v4_logistic(
                    f"{name}_men_lr",
                    [seed_number, margin_builder("a01_poss"), massey_aggregate],
                    ideas,
                ),
                lambda: _v4_margin(ideas),
            ),
        )

    def women_v4():
        return _v4_logistic(f"{name}_women_lr", [seed_number, w_margin], ideas)

    men = {"base": blend_sym_margin_ratings, "v4": men_v4}
    women = {"base": womens_margin_cal, "v4": women_v4}
    cals = (CAL_NONE,)
    return GenderSplitModel(
        name=name,
        by_gender={
            "M": lambda: ForwardSelect(name=f"{name}_M", candidates=men, calibrations=cals),
            "W": lambda: ForwardSelect(name=f"{name}_W", candidates=women, calibrations=cals),
        },
    )


def combo_v3() -> GenderSplitModel:
    return combo_v3_variant("combo_v3", (SPACE_PROB, SPACE_LOGIT))


def combo_v4() -> GenderSplitModel:
    return combo_v4_variant("combo_v4")


# combo_v1 plus the share of a team's usual production that is missing. See
# docs/wiki/experiments/player-availability.md. The feature goes into the logistic model of
# each gender. The men's XGBoost component stays as it is in combo_v1.
def _men_avail(key: str) -> BlendModel:
    base = ratings_v2_sym()
    return BlendModel(
        name=f"blend_sym_avail_{key}",
        components=(
            lambda: CalibratedLogistic(
                name=f"ratings_v2_sym_avail_{key}",
                builders=[*base.builders, AVAILABILITY_VARIANTS[key]],
            ),
            margin_ratings_logistic,
        ),
    )


def _women_avail(key: str) -> CalibratedLogistic:
    return CalibratedLogistic(
        name=f"womens_margin_cal_avail_{key}",
        builders=[seed_number, margin_rating, AVAILABILITY_VARIANTS[key]],
    )


def combo_avail_variant(key: str) -> GenderSplitModel:
    """combo_v1 with one fixed availability variant. A diagnostic, not a selected model."""
    return GenderSplitModel(
        name=f"combo_avail_{key}",
        by_gender={"M": partial(_men_avail, key), "W": partial(_women_avail, key)},
    )


def combo_avail() -> GenderSplitModel:
    """Nested forward selection among combo_v1 and the four availability variants."""
    men = {"base": blend_sym_margin_ratings}
    women = {"base": womens_margin_cal}
    for k in AVAILABILITY_VARIANTS:
        men[k] = partial(_men_avail, k)
        women[k] = partial(_women_avail, k)
    return GenderSplitModel(
        name="combo_avail",
        by_gender={
            g: partial(ForwardSelect, f"combo_avail_{g}", c, calibrations=(CAL_NONE,))
            for g, c in (("M", men), ("W", women))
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
    **{f"ratings_v2_{k}": partial(ratings_v2, k) for k in MARGIN_VARIANTS},
    "ratings_v2_nested": ratings_v2_nested,
    "margin_ratings_logistic": margin_ratings_logistic,
    "blend_ratings_margin": blend_ratings_margin,
    "blend_ratings_margin_ratings": blend_ratings_margin_ratings,
    "ratings_v2_sym": ratings_v2_sym,
    "blend_sym_margin_ratings": blend_sym_margin_ratings,
    "combo_v1": combo_v1,
    "winner2026_model": winner2026_model,
    "combo_v2": combo_v2,
    "combo_v2_no_qw": lambda: combo_v2_variant("combo_v2_no_qw", qw=False),
    "combo_v2_no_cal": lambda: combo_v2_variant("combo_v2_no_cal", cal=False),
    "combo_v2_no_wblend": lambda: combo_v2_variant("combo_v2_no_wblend", women_blend=False),
    "combo_v3": combo_v3,
    "combo_v3_prob": lambda: combo_v3_variant("combo_v3_prob", (SPACE_PROB,)),
    "combo_v3_logit": lambda: combo_v3_variant("combo_v3_logit", (SPACE_LOGIT,)),
    "combo_v4": combo_v4,
    **{
        f"combo_v4_no_{k}": partial(combo_v4_variant, f"combo_v4_no_{k}", frozenset(V4_IDEAS) - {k})
        for k in V4_IDEAS
    },
    "combo_avail": combo_avail,
    **{f"combo_avail_{k}": partial(combo_avail_variant, k) for k in AVAILABILITY_VARIANTS},
}
