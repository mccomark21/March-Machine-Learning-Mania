"""Prove the ranking cutoff and the First Four filter on synthetic data."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from mmlm.harness import ALL_GAMES, NO_FIRST_FOUR, backtest, play_in_mask
from mmlm.models import baseline
from mmlm.snapshot import LeakError, make_snapshot


def with_massey(raw, seasons):
    """Add ranking rows on every day from 0 to the end of the tournament."""
    rows = [
        (s, day, "MOR", t, r)
        for s in seasons
        for day in range(0, 156, 7)
        for r, t in enumerate(sorted(raw.seeds.TeamID.unique())[:4], start=1)
    ]
    rows += [(s, 133, "MOR", 1101, 1) for s in seasons]
    cols = ["Season", "RankingDayNum", "SystemName", "TeamID", "OrdinalRank"]
    return dataclasses.replace(raw, massey=pd.DataFrame(rows, columns=cols))


def test_snapshot_keeps_day_133_ranks_and_drops_tournament_days(raws, cfg):
    seasons = sorted(raws["M"].regular_season.Season.unique())
    raw = with_massey(raws["M"], seasons)
    season = 2018
    snap = make_snapshot(raw, season, cfg.selection_sunday_cutoff, cfg.first_tournament_daynum)
    m = snap.massey
    this = m[m.Season == season]
    assert (raw.massey.RankingDayNum >= cfg.first_tournament_daynum).any()
    assert this.RankingDayNum.max() == cfg.first_tournament_daynum - 1
    assert (this.RankingDayNum < cfg.first_tournament_daynum).all()
    assert m.Season.max() == season
    # Games still stop at Selection Sunday.
    assert snap.regular_season.DayNum.max() < cfg.selection_sunday_cutoff


def test_check_rejects_tournament_day_ranks(raws, cfg):
    seasons = sorted(raws["M"].regular_season.Season.unique())
    raw = with_massey(raws["M"], seasons)
    snap = make_snapshot(raw, 2018, cfg.selection_sunday_cutoff, cfg.first_tournament_daynum)
    leaky = dataclasses.replace(snap, _massey=raw.massey[raw.massey.Season <= 2018])
    with pytest.raises(LeakError):
        leaky.check()


def test_snapshot_without_rankings_has_none(raws, cfg):
    snap = make_snapshot(raws["W"], 2018, cfg.selection_sunday_cutoff)
    assert snap.massey is None


def test_play_in_mask_marks_only_same_slot_games():
    seeds = pd.DataFrame(
        {
            "Season": [2024] * 5,
            "Seed": ["W16a", "W16b", "W01", "X11a", "X11b"],
            "TeamID": [1, 2, 3, 4, 5],
        }
    )
    tourney = pd.DataFrame({"Season": [2024] * 4, "WTeamID": [1, 3, 4, 1], "LTeamID": [2, 1, 5, 4]})
    assert play_in_mask(seeds, tourney).tolist() == [True, False, True, False]


def test_backtest_without_first_four_drops_play_in_games(raws, cfg):
    seeds = raws["M"].seeds.copy()
    first = seeds.groupby("Season").head(2).index
    seeds.loc[first, "Seed"] = ["W16a", "W16b"] * (len(first) // 2)
    raw = dataclasses.replace(raws["M"], seeds=seeds)
    a = backtest(cfg, {"M": raw}, baseline, game_set=ALL_GAMES)
    b = backtest(cfg, {"M": raw}, baseline, game_set=NO_FIRST_FOUR)
    assert b["game_set"] == NO_FIRST_FOUR
    assert set(a["scores"]["M"]) == set(b["scores"]["M"])
    diff = [a["scores"]["M"][s] - b["scores"]["M"][s] for s in a["scores"]["M"]]
    assert not np.allclose(diff, 0)
