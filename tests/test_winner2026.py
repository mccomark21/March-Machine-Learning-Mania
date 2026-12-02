"""Tests for the port of the 2026 winner's model and the conference snapshot field."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from mmlm.harness import backtest
from mmlm.snapshot import LeakError, make_snapshot
from mmlm.winner2026 import WinnerXGB, winner2026_model, winner_features


def with_box_scores(raw, conf_seasons):
    """Add box scores and conferences to the synthetic data."""
    rs = raw.regular_season.copy()
    for side in "WL":
        rs[f"{side}FGA"] = 60
        rs[f"{side}OR"] = 10
        rs[f"{side}TO"] = 12
        rs[f"{side}FTA"] = 20
        rs[f"{side}Blk"] = 3 if side == "W" else 2
    teams = sorted(set(rs.WTeamID) | set(rs.LTeamID))
    conf = pd.DataFrame(
        [(s, t, "acc" if i % 2 else "ivy") for s in conf_seasons for i, t in enumerate(teams)],
        columns=["Season", "TeamID", "ConfAbbrev"],
    )
    return dataclasses.replace(raw, regular_season_detailed=rs, conferences=conf)


def test_snapshot_keeps_only_conferences_of_season(raws, cfg):
    seasons = sorted(raws["M"].regular_season.Season.unique())
    raw = with_box_scores(raws["M"], seasons)
    snap = make_snapshot(raw, 2018, cfg.selection_sunday_cutoff)
    assert set(snap.conferences.Season) == {2018}
    leaky = dataclasses.replace(snap, _conferences=raw.conferences)
    with pytest.raises(LeakError):
        leaky.check()


def test_features_follow_the_notebook_rules(raws, cfg):
    seasons = sorted(raws["W"].regular_season.Season.unique())
    raw = with_box_scores(raws["W"], seasons)
    snap = make_snapshot(raw, 2018, cfg.selection_sunday_cutoff)
    f = winner_features(snap)
    assert list(f.columns) == ["opp_qlty_pts_won", "harry", "avg_blk"]
    # Each game scores 6, 4 or 0.25 points, so each sum is a multiple of 0.25.
    assert np.allclose((f.opp_qlty_pts_won * 4) % 1, 0)
    # The winners have positive net efficiency in every game here, so the best team rates > 0.
    assert f.harry.max() > 0
    men = make_snapshot(with_box_scores(raws["M"], seasons), 2018, cfg.selection_sunday_cutoff)
    assert list(winner_features(men).columns) == ["opp_qlty_pts_won", "harry"]


def test_model_gives_calibrated_bounded_probabilities():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a_diff": rng.normal(size=300)})
    y = (x.a_diff + rng.normal(0, 0.5, 300) > 0).astype(int).to_numpy()
    season = np.repeat([2015, 2016, 2017], 100)
    m = WinnerXGB(name="t", builders=[], gender="M").fit(x, y, season)
    assert len(m._models) == 3
    p = m.predict(pd.DataFrame({"a_diff": [-2.0, 0.0, 2.0]}))
    assert ((p >= 0.001) & (p <= 0.999)).all()
    assert p[0] < p[1] < p[2]
    single = WinnerXGB(name="t", builders=[], gender="W").fit(x, y, np.full(300, 2015))
    assert len(single._models) == 5


def test_backtest_runs_forward_only(raws, cfg):
    seasons = sorted(raws["M"].regular_season.Season.unique())
    data = {g: with_box_scores(r, seasons) for g, r in raws.items()}
    cfg2 = dataclasses.replace(cfg, backtest={**cfg.backtest, "last_season": 2018})
    result = backtest(cfg2, data, winner2026_model)
    assert result["model"] == "winner2026_model"
    assert set(result["scores"]["M"]) == {2016, 2017, 2018}
