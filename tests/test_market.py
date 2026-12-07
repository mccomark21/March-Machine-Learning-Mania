"""Spread loader, snapshot filter, market rating and season limit, on synthetic data."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from mmlm import market
from mmlm.harness import backtest, paired_bootstrap
from mmlm.market import MissingSpreadsError, fit_lines, market_rating
from mmlm.models import MARKET_VARIANTS, MODELS, baseline
from mmlm.snapshot import LeakError, make_snapshot
from mmlm.spreads import SPREAD_COLS, match_spreads


def with_spreads(raw):
    """Give every game a line, games on and after the cutoff and tournament games included."""
    g = pd.concat([raw.regular_season, raw.tourney], ignore_index=True)
    s = pd.DataFrame(
        {
            "Season": g.Season,
            "DayNum": g.DayNum,
            "TeamA": np.minimum(g.WTeamID, g.LTeamID),
            "TeamB": np.maximum(g.WTeamID, g.LTeamID),
            "HomeA": 0,
        }
    )
    s["Spread"] = (s.TeamB - s.TeamA) / 2.0
    return dataclasses.replace(raw, spreads=s[SPREAD_COLS])


def test_snapshot_spreads_hold_no_post_cutoff_and_no_tournament_row(raws, cfg):
    raw = with_spreads(raws["M"])
    assert (raw.spreads.DayNum >= cfg.selection_sunday_cutoff).any()
    for season in cfg.backtest_seasons():
        s = make_snapshot(raw, season, cfg.selection_sunday_cutoff).spreads
        assert len(s) and (s.Season == season).all()
        assert (s.DayNum < cfg.selection_sunday_cutoff).all()


def test_check_rejects_late_spreads_and_other_seasons(raws, cfg):
    raw = with_spreads(raws["M"])
    season = cfg.backtest_seasons()[1]
    snap = make_snapshot(raw, season, cfg.selection_sunday_cutoff)
    for bad in (raw.spreads[raw.spreads.Season == season], raw.spreads[raw.spreads.DayNum < 100]):
        with pytest.raises(LeakError):
            dataclasses.replace(snap, _spreads=bad).check()


def test_rating_ignores_changes_after_the_cutoff(raws, cfg, monkeypatch):
    monkeypatch.setattr(market, "MIN_LINES", 1)
    raw = with_spreads(raws["M"])
    season = cfg.backtest_seasons()[1]
    late = raw.spreads.copy()
    late.loc[late.DayNum >= cfg.selection_sunday_cutoff, "Spread"] = 99.0
    a, b = (
        market_rating(make_snapshot(r, season, cfg.selection_sunday_cutoff), use_prior=True)
        for r in (raw, dataclasses.replace(raw, spreads=late))
    )
    pd.testing.assert_frame_equal(a, b)


def test_match_uses_schedule_but_not_the_winner():
    espn = pd.DataFrame(
        {
            "season": 2018,
            "home_team_name": ["Miami", "Duke", "Duke", "Duke", "Nobody"],
            "away_team_name": ["Duke", "Miami", "Miami", "Miami", "Duke"],
            "home_team_spread": [3.5, -2.0, 0.0, 6.0, 9.0],
            # Exact day, one day off, zero line, no game near, unknown team.
            "game_date": ["2017-11-10", "2017-12-01", "2017-12-20", "2018-01-30", "2017-11-10"],
        }
    )
    spell = pd.DataFrame({"TeamNameSpelling": ["miami fl", "duke"], "TeamID": [20, 10]})
    seasons = pd.DataFrame({"Season": [2018], "DayZero": ["10/30/2017"]})
    games = pd.DataFrame(
        {
            "Season": 2018,
            "DayNum": [11, 33, 51],
            "WTeamID": [20, 10, 10],
            "LTeamID": [10, 20, 20],
            "WLoc": ["H", "N", "N"],
        }
    )
    out = match_spreads(espn, spell, seasons, games)
    assert out.to_numpy().tolist() == [[2018, 11, 20, 10, 1, 3.5], [2018, 33, 10, 20, 0, -2.0]]
    flipped = games.rename(columns={"WTeamID": "LTeamID", "LTeamID": "WTeamID"})
    flipped["WLoc"] = flipped.WLoc.map({"H": "A", "A": "H", "N": "N"})
    pd.testing.assert_frame_equal(out, match_spreads(espn, spell, seasons, flipped))


def test_fit_lines_recovers_strength_and_home_court():
    rng = np.random.default_rng(0)
    teams = np.arange(10)
    true = rng.normal(0, 8, 10)
    a = rng.integers(0, 10, 2000)
    b = (a + rng.integers(1, 10, 2000)) % 10
    home = rng.integers(-1, 2, 2000)
    spread = true[a] - true[b] + 3 * home
    s = pd.DataFrame({"TeamA": a, "TeamB": b, "HomeA": home, "Spread": spread})
    r, h, _ = fit_lines(s, teams, np.zeros(10))
    assert np.allclose(r - r.mean(), true - true.mean(), atol=0.1)
    assert h == pytest.approx(3, abs=0.05)


def test_a_season_without_spreads_stops_the_run(raws, cfg):
    with pytest.raises(MissingSpreadsError):
        market_rating(make_snapshot(raws["M"], 2018, cfg.selection_sunday_cutoff))


def test_market_models_keep_the_womens_side():
    for name in ["market_v1", *(f"market_{k}" for k in MARKET_VARIANTS)]:
        assert MODELS[name]().for_gender("W") == MODELS["combo_v1"]().for_gender("W")


def test_last_season_drops_later_seasons_and_keeps_earlier_scores(raws, cfg):
    seasons = cfg.backtest_seasons()
    last = seasons[4]
    seen = []

    def spy(snap):
        seen.append(snap.season)
        return baseline().builders[0](snap)

    def factory():
        m = baseline()
        m.builders = [spy, *m.builders[1:]]
        return m

    full = backtest(cfg, {"M": raws["M"]}, baseline)
    part = backtest(cfg, {"M": raws["M"]}, factory, last_season=last)
    assert seen == seasons[:5]
    assert part["scores"]["M"] == {s: full["scores"]["M"][s] for s in seasons[1:5]}
    with pytest.raises(ValueError):
        backtest(cfg, raws, baseline, last_season=seasons[0] - 1)


def test_paired_bootstrap_compares_identical_games():
    b = pd.DataFrame({"season": [1] * 50 + [2] * 50, "y": [1, 0] * 50, "p": 0.5})
    a = b.assign(p=[0.6, 0.4] * 50)
    r = paired_bootstrap(a, b, n_boot=100)
    assert r["diff"] == pytest.approx(0.16 - 0.25)
    assert r["low"] <= r["diff"] + 1e-12 and r["high"] >= r["diff"] - 1e-12
    with pytest.raises(ValueError):
        paired_bootstrap(a.assign(season=3), b)
