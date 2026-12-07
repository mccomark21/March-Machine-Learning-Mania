"""Prove the cutoff of the player box scores and the absence rules on synthetic data."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from mmlm.analysis.availability import absence_effect, late_games, paired_bootstrap
from mmlm.availability import missing_share
from mmlm.harness import season_games
from mmlm.player_box import match_season, team_games
from mmlm.snapshot import LeakError, make_snapshot

BOX_COLS = ["Season", "DayNum", "TeamID", "PlayerID", "Minutes", "Eff"]


def with_box(raw):
    """Add a box with five equal players for every game, tournament games included."""
    k = team_games(pd.concat([raw.regular_season, raw.tourney]))
    rows = [
        (s, d, t, t * 10 + i, 40.0, 10.0)
        for s, d, t in zip(k.Season, k.DayNum, k.TeamID, strict=True)
        for i in range(5)
    ]
    return dataclasses.replace(raw, player_box=pd.DataFrame(rows, columns=BOX_COLS))


@pytest.mark.parametrize("gender", ["M", "W"])
def test_snapshot_player_box_has_no_post_cutoff_row(raws, cfg, gender):
    raw = with_box(raws[gender])
    for season in cfg.backtest_seasons():
        this = raw.player_box[raw.player_box.Season == season]
        assert (this.DayNum >= cfg.first_tournament_daynum).any()
        box = make_snapshot(raw, season, cfg.selection_sunday_cutoff).player_box
        assert len(box) and set(box.Season) == {season}
        assert box.DayNum.max() < cfg.selection_sunday_cutoff


def test_check_rejects_post_cutoff_player_box(raws, cfg):
    raw = with_box(raws["M"])
    season = cfg.backtest_seasons()[1]
    snap = make_snapshot(raw, season, cfg.selection_sunday_cutoff)
    one_season = raw.player_box[raw.player_box.Season == season]
    for bad in (one_season, raw.player_box[raw.player_box.DayNum < cfg.selection_sunday_cutoff]):
        with pytest.raises(LeakError):
            dataclasses.replace(snap, _player_box=bad).check()


def test_post_cutoff_boxes_do_not_change_features(raws, cfg):
    raw = with_box(raws["M"])
    season, cut = cfg.backtest_seasons()[1], cfg.selection_sunday_cutoff
    clean = dataclasses.replace(raw, player_box=raw.player_box[raw.player_box.DayNum < cut])
    a, b = (season_games(r, season, cut, [missing_share]) for r in (raw, clean))
    pd.testing.assert_frame_equal(a, b)


def league(cfg, raws, drop=lambda b: b.DayNum < 0):
    """Two teams play 20 games. Remove the box rows that `drop` selects."""
    season = cfg.backtest_seasons()[0]
    g = pd.DataFrame(
        [(season, d, 1, 80, 2, 70, "N", 0) for d in range(1, 21)],
        columns=raws["M"].regular_season.columns,
    )
    raw = with_box(dataclasses.replace(raws["M"], regular_season=g))
    box = raw.player_box
    raw = dataclasses.replace(raw, player_box=box[~drop(box)])
    return make_snapshot(raw, season, cfg.selection_sunday_cutoff)


def test_absent_regular_counts_and_early_leaver_counts_less(cfg, raws):
    star = league(cfg, raws, lambda b: (b.PlayerID == 10) & (b.DayNum > 17))
    out = missing_share(star).missing_share
    assert out[1] == pytest.approx(0.2) and out[2] == 0.0
    early = league(cfg, raws, lambda b: (b.PlayerID == 10) & (b.DayNum > 6))
    assert missing_share(early).missing_share[1] == pytest.approx(6 / (4 * 17 + 6))


def test_partial_absence_and_one_game_rest(cfg, raws):
    snap = league(cfg, raws, lambda b: (b.PlayerID == 10) & (b.DayNum == 20))
    assert missing_share(snap).missing_share[1] == 0.0
    assert missing_share(snap, window=1).missing_share[1] == pytest.approx(0.2)
    part = missing_share(snap, window=5, partial_absence=True).missing_share
    assert part[1] == pytest.approx(0.2 / 5)


def test_missing_box_is_not_an_absence(cfg, raws):
    one = league(cfg, raws, lambda b: (b.TeamID == 1) & (b.DayNum == 20))
    assert missing_share(one).missing_share[1] == 0.0
    two = league(cfg, raws, lambda b: (b.TeamID == 1) & (b.DayNum >= 19))
    assert np.isnan(missing_share(two).missing_share[1])
    assert np.isnan(missing_share(one, window=1).missing_share[1])


def test_match_season_drops_tournament_and_incomplete_boxes(cfg):
    season, zero = cfg.backtest_seasons()[0], pd.Timestamp("2000-11-01")
    cols = ["Season", "DayNum", "WTeamID", "WScore", "LTeamID", "LScore", "WLoc", "NumOT"]
    games = pd.DataFrame([(season, d, 1, 80 + d, 2, 60, "N", 0) for d in range(1, 9)], columns=cols)
    rows = []
    for d in (*range(1, 9), 140):  # Day 140 is a tournament game.
        for team, opp, a, b in ((77, 88, 80 + d, 60), (88, 77, 60, 80 + d)):
            for i in range(5):
                minutes = 20.0 if (d, team) == (8, 77) else 40.0
                rows.append((d, zero + pd.Timedelta(days=d), team, opp, a, b, i, minutes))
    key = ["game_id", "game_date", "team_id", "opponent_team_id", "team_score"]
    box = pd.DataFrame(rows, columns=[*key, "opponent_team_score", "athlete_id", "minutes"])
    made = ["field_goals_made", "free_throws_made", "turnovers", "points", "rebounds", "assists"]
    for c in [*made, "steals", "blocks", "field_goals_attempted", "free_throws_attempted"]:
        box[c] = 1.0
    out = match_season(box, games, zero)
    assert out.DayNum.max() == 8 and set(out.TeamID) == {1, 2}
    assert set(out[out.DayNum == 8].TeamID) == {2}
    assert (out.Eff == 4.0).all()


def test_paired_bootstrap_and_late_game_effect(cfg, raws):
    mean, lo, hi = paired_bootstrap(np.array([-0.1, 0.1] * 50), n=500)
    assert mean == pytest.approx(0.0) and lo < 0 < hi
    rng = np.random.default_rng(0)
    d = pd.DataFrame(rng.normal(size=(200, 3)), columns=["margin_rating", "home", "eff3"])
    d["margin"] = d.margin_rating + 3 * d.home - 8 * d.eff3
    n, slope, lo, hi = absence_effect(d, "eff3", n=20)
    assert n == 200 and slope == pytest.approx(-0.8)


def test_late_games_use_only_earlier_days(cfg, raws):
    raw = with_box(raws["M"])
    season, day = cfg.backtest_seasons()[0], 120
    rs = raw.regular_season
    flipped = rs.assign(WScore=rs.WScore.where(rs.DayNum < day, rs.WScore + 30))
    a = late_games(raw, [season], day, day + 1)
    b = late_games(dataclasses.replace(raw, regular_season=flipped), [season], day, day + 1)
    assert len(a) == 1 and (a.margin != b.margin).all()
    pd.testing.assert_frame_equal(a.drop(columns="margin"), b.drop(columns="margin"))
