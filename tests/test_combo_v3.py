"""Tests for combo_v3: a nested blend of combo_v1 and winner2026_model in two spaces."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from mmlm.harness import backtest
from mmlm.models import (
    MODELS,
    SPACE_LOGIT,
    SPACE_PROB,
    BlendModel,
    LogisticModel,
    combo_v3,
    mix,
)


def _lr() -> LogisticModel:
    return LogisticModel(name="a", builders=[])


def test_mix_in_both_spaces():
    p0, p1 = np.array([0.9, 0.2]), np.array([0.5, 0.2])
    np.testing.assert_allclose(mix(SPACE_PROB, 0.5, p0, p1), [0.7, 0.2])
    # The log-odds mean of 0.9 and 0.5 is sigmoid(log(9) / 2) = 0.75.
    np.testing.assert_allclose(mix(SPACE_LOGIT, 0.5, p0, p1), [0.75, 0.2])
    for sp in (SPACE_PROB, SPACE_LOGIT):
        np.testing.assert_allclose(mix(sp, 1.0, p0, p1), p0)
        # The mix of complementary probabilities is complementary.
        np.testing.assert_allclose(mix(sp, 0.3, p0, p1) + mix(sp, 0.3, 1 - p0, 1 - p1), 1.0)
    with pytest.raises(ValueError):
        mix("rank", 0.5, p0, p1)


def test_blend_rejects_unknown_space():
    with pytest.raises(ValueError):
        BlendModel(name="t", components=(_lr, _lr), spaces=("rank",))


def _signal_data(seed: int = 3):
    rng = np.random.default_rng(seed)
    n = 600
    season = np.repeat(np.arange(2010, 2016), n // 6)
    sig = rng.normal(size=n)
    y = (sig + rng.normal(scale=0.5, size=n) > 0).astype(int)
    x = pd.DataFrame({"c0__sig": sig, "c1__noise": rng.normal(size=n)})
    return x, y, season


def test_blend_chooses_space_and_weight_from_earlier_seasons_only():
    x, y, season = _signal_data()
    spaces = (SPACE_PROB, SPACE_LOGIT)
    a = BlendModel(name="t", components=(_lr, _lr), spaces=spaces)
    a.fit(x, y, margin=np.zeros(len(y)), season=season)
    assert a.space_ in spaces
    assert a.weight_ >= 0.8  # component 0 holds the signal
    # A change to a season after the training rows does not change the choice.
    tr = season < 2014
    y2 = y.copy()
    y2[season == 2015] = 1 - y2[season == 2015]
    b = BlendModel(name="t", components=(_lr, _lr), spaces=spaces)
    b.fit(x[tr], y[tr], margin=np.zeros(tr.sum()), season=season[tr])
    c = BlendModel(name="t", components=(_lr, _lr), spaces=spaces)
    c.fit(x[tr], y2[tr], margin=np.zeros(tr.sum()), season=season[tr])
    assert (b.space_, b.weight_) == (c.space_, c.weight_)


def test_blend_with_one_season_uses_default():
    x, y, season = _signal_data()
    one = season == 2010
    m = BlendModel(name="t", components=(_lr, _lr), spaces=(SPACE_LOGIT, SPACE_PROB))
    m.fit(x[one], y[one], margin=np.zeros(one.sum()), season=season[one])
    assert (m.space_, m.weight_) == (SPACE_LOGIT, 0.5)


def test_combo_v3_runs_forward_backtest(cfg, raws):
    for name in ("combo_v3", "combo_v3_prob", "combo_v3_logit"):
        assert name in MODELS
    first = cfg.backtest["first_season"]
    short = {**cfg.backtest, "last_season": first + 3, "skip_seasons": []}
    result = backtest(dataclasses.replace(cfg, backtest=short), raws, combo_v3)
    for g in ("M", "W"):
        vals = list(result["scores"][g].values())
        assert vals and all(0.0 <= v <= 1.0 for v in vals)
