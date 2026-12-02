"""Prove that a feature builder cannot see post-cutoff rows or tournament rows of season S."""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from mmlm.features import build_team_features
from mmlm.harness import backtest
from mmlm.models import LogisticModel
from mmlm.snapshot import LeakError, make_snapshot


def test_snapshot_excludes_post_cutoff_and_future(raws, cfg):
    raw = raws["M"]
    season, cutoff = 2018, cfg.selection_sunday_cutoff
    assert (raw.regular_season.DayNum >= cutoff).any(), "Fixture must hold post-cutoff rows."
    snap = make_snapshot(raw, season, cutoff)
    assert snap.regular_season.DayNum.max() < cutoff
    assert set(snap.regular_season.Season) == {season}
    assert snap.past_tourney.Season.max() < season
    assert snap.past_regular_season.Season.max() < season
    assert set(snap.seeds.Season) == {season}


def test_snapshot_has_no_tourney_rows_of_season(raws, cfg):
    raw = raws["M"]
    snap = make_snapshot(raw, 2019, cfg.selection_sunday_cutoff)
    key = ["Season", "DayNum", "WTeamID", "LTeamID"]
    tourney_2019 = raw.tourney[raw.tourney.Season == 2019][key]
    seen = pd.concat([snap.regular_season[key], snap.past_tourney[key]])
    assert seen.merge(tourney_2019, on=key).empty


def test_builder_mutation_does_not_change_snapshot(raws, cfg):
    snap = make_snapshot(raws["M"], 2018, cfg.selection_sunday_cutoff)
    df = snap.regular_season
    df["DayNum"] = 999
    assert snap.regular_season.DayNum.max() < cfg.selection_sunday_cutoff


def test_check_rejects_a_leaky_snapshot(raws, cfg):
    snap = make_snapshot(raws["M"], 2018, cfg.selection_sunday_cutoff)
    leaky = dataclasses.replace(snap, _regular_season=raws["M"].regular_season)
    with pytest.raises(LeakError):
        leaky.check()


def test_every_builder_call_in_backtest_sees_only_pre_cutoff_rows(raws, cfg):
    seen = []

    def spy(snap):
        seen.append(snap)
        rs = snap.regular_season
        return rs.groupby("WTeamID").size().to_frame("wins").rename_axis("TeamID")

    def factory():
        return LogisticModel(name="spy", builders=[spy])

    backtest(cfg, raws, factory)
    assert seen
    for snap in seen:
        assert snap.regular_season.DayNum.max() < cfg.selection_sunday_cutoff
        assert (snap.regular_season.Season == snap.season).all()
        assert (snap.past_tourney.Season < snap.season).all()


def test_builders_receive_a_snapshot_not_raw_data(raws, cfg):
    snap = make_snapshot(raws["M"], 2018, cfg.selection_sunday_cutoff)
    assert not hasattr(snap, "tourney")
    out = build_team_features(snap, [lambda s: pd.DataFrame({"x": [1.0]}, index=[1101])])
    assert list(out.columns) == ["x"]
