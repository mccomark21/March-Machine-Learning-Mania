"""Tests for the blend model and the margin model with rating features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import mmlm.models as models
from mmlm.features import mean_margin, seed_number
from mmlm.harness import backtest, fit_model, season_games
from mmlm.models import BlendModel, LogisticModel, blend_ratings_margin, margin_ratings_logistic
from mmlm.snapshot import LeakError


def small_blend(**kw) -> BlendModel:
    return BlendModel(
        name="blend_test",
        components=(
            lambda: LogisticModel(name="a", builders=[seed_number]),
            lambda: LogisticModel(name="b", builders=[mean_margin]),
        ),
        **kw,
    )


def blend_data(raw, cfg, seasons) -> tuple[pd.DataFrame, list[str]]:
    builders = small_blend().builders
    data = pd.concat(
        [season_games(raw, s, cfg.selection_sunday_cutoff, builders) for s in seasons],
        ignore_index=True,
    )
    return data, [c for c in data.columns if c.startswith("c")]


def test_blend_gives_each_component_only_its_own_columns(raws, cfg):
    blend = small_blend()
    data, cols = blend_data(raws["M"], cfg, cfg.backtest_seasons()[:1])
    assert cols == ["c0__seed_diff", "c1__margin_diff"]
    assert list(blend._cols(data[cols], 0).columns) == ["seed_diff"]
    assert list(blend._cols(data[cols], 1).columns) == ["margin_diff"]


def test_blend_weight_does_not_depend_on_the_scored_season(raws, cfg):
    seasons = cfg.backtest_seasons()[:4]
    data, cols = blend_data(raws["M"], cfg, seasons)
    m = fit_model(small_blend, data[data.season < seasons[-1]], cols)
    assert m.weight_ in m.weight_grid
    flipped = data.copy()
    last = flipped.season == seasons[-1]
    flipped.loc[last, "y"] = 1 - flipped.loc[last, "y"]
    m2 = fit_model(small_blend, flipped[flipped.season < seasons[-1]], cols)
    assert m2.weight_ == m.weight_


def test_blend_with_one_training_season_uses_default_weight(raws, cfg):
    blend = small_blend(default_weight=0.3)
    data, cols = blend_data(raws["M"], cfg, cfg.backtest_seasons()[:1])
    blend.fit(data[cols], data.y.to_numpy(), data.margin.to_numpy(), data.season.to_numpy())
    assert blend.weight_ == 0.3


def test_blend_prediction_is_between_components(raws, cfg):
    blend = small_blend()
    data, cols = blend_data(raws["W"], cfg, cfg.backtest_seasons()[:3])
    blend.fit(data[cols], data.y.to_numpy(), data.margin.to_numpy(), data.season.to_numpy())
    p = blend.predict(data[cols])
    p0, p1 = blend._probs(blend._models, data[cols])
    assert np.all(p >= np.minimum(p0, p1) - 1e-12)
    assert np.all(p <= np.maximum(p0, p1) + 1e-12)


def test_blend_inner_folds_call_the_leak_guard(monkeypatch):
    def refuse(seasons, score_season, mode="forward"):
        raise LeakError("inner fold")

    monkeypatch.setattr(models, "check_train_seasons", refuse)
    x = pd.DataFrame({"c0__seed_diff": [1.0, -1.0, 2.0, -2.0], "c1__margin_diff": [1.0] * 4})
    with pytest.raises(LeakError):
        small_blend().fit(x, np.array([1, 0, 1, 0]), np.zeros(4), np.array([1, 1, 2, 2]))


def test_blend_needs_two_components():
    with pytest.raises(ValueError):
        BlendModel(name="x", components=(margin_ratings_logistic,))


@pytest.mark.parametrize("factory", [margin_ratings_logistic, blend_ratings_margin])
def test_combined_models_run_in_forward_backtest(raws, cfg, factory):
    result = backtest(cfg, raws, factory, holdout_season=cfg.backtest_seasons()[3])
    for d in result["scores"].values():
        assert all(0.0 <= v <= 1.0 for v in d.values())
