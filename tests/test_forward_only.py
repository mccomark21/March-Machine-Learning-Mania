"""Prove that a backtest fold for season S never trains on season S or, by default, later seasons.

A spy builder encodes the snapshot season into two features. The pair difference of
`season_x_team` divided by the pair difference of `team` gives back the season of each row.
A spy model decodes the seasons of every training frame that the harness gives it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mmlm.harness import (
    FORWARD,
    LOSO,
    backtest,
    check_train_seasons,
    log_result,
    train_rows,
    unscored_lines,
)
from mmlm.snapshot import LeakError


def season_spy_builder(snap):
    teams = snap.seeds.TeamID.astype(float)
    return pd.DataFrame(
        {"season_x_team": snap.season * teams.to_numpy(), "team": teams.to_numpy()},
        index=pd.Index(snap.seeds.TeamID, name="TeamID"),
    )


class SpyModel:
    """Record the decoded seasons of each fit call. Predict 0.5."""

    name = "season_spy"
    builders = [season_spy_builder]
    fits: list[set[int]] = []
    predicts: list[set[int]] = []

    @staticmethod
    def seasons(x: pd.DataFrame) -> set[int]:
        return set(np.rint(x.season_x_team_diff / x.team_diff).astype(int))

    def fit(self, x, y):
        SpyModel.fits.append(self.seasons(x))
        return self

    def predict(self, x):
        SpyModel.predicts.append(self.seasons(x))
        return np.full(len(x), 0.5)


@pytest.fixture
def spy():
    SpyModel.fits, SpyModel.predicts = [], []
    return SpyModel


def test_forward_backtest_trains_only_on_earlier_seasons(raws, cfg, spy):
    result = backtest(cfg, raws, spy)
    assert result["mode"] == FORWARD
    assert spy.fits and len(spy.fits) == len(spy.predicts)
    for train, test in zip(spy.fits, spy.predicts, strict=True):
        (s,) = test
        assert train and max(train) < s
    seasons = cfg.backtest_seasons()
    assert set(result["scores"]["M"]) == set(seasons[1:])


def test_loso_backtest_is_opt_in_and_never_trains_on_season_s(raws, cfg, spy):
    backtest(cfg, raws, spy, mode=LOSO)
    assert any(max(train) > min(test) for train, test in zip(spy.fits, spy.predicts, strict=True))
    for train, test in zip(spy.fits, spy.predicts, strict=True):
        assert not train & test


def test_holdout_season_scores_only_that_season(raws, cfg, spy):
    result = backtest(cfg, raws, spy, holdout_season=cfg.year)
    assert set(result["scores"]["M"]) == {cfg.year}
    assert spy.predicts == [{cfg.year}, {cfg.year}]
    for train in spy.fits:
        assert max(train) < cfg.year
        assert train == {s for s in cfg.backtest_seasons() if s < cfg.year}


def test_holdout_features_use_only_pre_cutoff_rows(raws, cfg):
    seen = []

    def spy_builder(snap):
        seen.append(snap)
        return season_spy_builder(snap)

    class Model(SpyModel):
        builders = [spy_builder]

    backtest(cfg, raws, Model, holdout_season=cfg.year)
    target = [snap for snap in seen if snap.season == cfg.year]
    assert len(target) == 2
    for snap in target:
        assert snap.regular_season.DayNum.max() < cfg.selection_sunday_cutoff
        assert (snap.past_tourney.Season < cfg.year).all()


def test_holdout_without_tournament_results_raises(raws, cfg, spy):
    with pytest.raises(ValueError, match="no tournament results"):
        backtest(cfg, raws, spy, holdout_season=cfg.year + 1)


def test_holdout_with_no_earlier_season_raises(raws, cfg, spy):
    first = cfg.backtest_seasons()[0]
    with pytest.raises(ValueError, match="No backtest season comes before"):
        backtest(cfg, raws, spy, holdout_season=first)
    assert spy.fits == []


def test_forward_backtest_reports_the_unscored_first_season(raws, cfg, spy):
    result = backtest(cfg, raws, spy)
    first = cfg.backtest_seasons()[0]
    assert result["unscored"] == {"M": [first], "W": [first]}
    lines = unscored_lines(result)
    assert len(lines) == 2
    assert all(str(first) in line and "no score" in line for line in lines)


def test_log_result_refuses_an_empty_result(cfg, tmp_path):
    path = tmp_path / "results.csv"
    empty = {"model": "m", "mode": FORWARD, "scores": {"M": {}, "W": {}}}
    with pytest.raises(ValueError, match="no score"):
        log_result(cfg, empty, path)
    assert not path.exists()


def test_log_result_refuses_a_nan_score(cfg, tmp_path):
    path = tmp_path / "results.csv"
    nan = {"model": "m", "mode": FORWARD, "scores": {"M": {2019: float("nan")}}}
    with pytest.raises(ValueError, match="NaN"):
        log_result(cfg, nan, path)
    assert not path.exists()


def test_train_rows_guard_rejects_season_s_and_later():
    data = pd.DataFrame({"season": [2001, 2002, 2003], "y": [0, 1, 0]})
    assert set(train_rows(data, 2002).season) == {2001}
    assert set(train_rows(data, 2002, LOSO).season) == {2001, 2003}
    with pytest.raises(LeakError):
        check_train_seasons([2001, 2002], 2002)
    with pytest.raises(LeakError):
        check_train_seasons([2001, 2002], 2002, LOSO)
    with pytest.raises(LeakError):
        check_train_seasons([2001, 2003], 2002)
    check_train_seasons([2001, 2003], 2002, LOSO)


def test_train_rows_rejects_unknown_mode():
    data = pd.DataFrame({"season": [2001], "y": [0]})
    with pytest.raises(ValueError):
        train_rows(data, 2002, "all")
