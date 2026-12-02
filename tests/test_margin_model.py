"""Tests for the box-score snapshot field, the margin features, and the margin model."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from mmlm.data import RawData
from mmlm.features import adjusted_ratings, box_score_stats, massey_ranks
from mmlm.harness import NON_FEATURES, backtest, season_games, summarize
from mmlm.models import MARGIN_BUILDERS, MarginModel, MarginToProb
from mmlm.snapshot import LeakError, make_snapshot

BOX = ["FGM", "FGA", "FGM3", "FGA3", "FTM", "FTA", "OR", "DR", "Ast", "TO", "Stl", "Blk", "PF"]


def with_box_scores(raw: RawData, seed: int = 0) -> RawData:
    """Add random box scores for every regular-season game, post-cutoff games included."""
    rng = np.random.default_rng(seed)
    d = raw.regular_season.copy()
    for side in ("W", "L"):
        n = len(d)
        d[f"{side}FGA"] = rng.integers(50, 70, n)
        d[f"{side}FGM"] = rng.integers(20, 30, n)
        d[f"{side}FGA3"] = rng.integers(15, 25, n)
        d[f"{side}FGM3"] = rng.integers(4, 10, n)
        d[f"{side}FTA"] = rng.integers(10, 25, n)
        d[f"{side}FTM"] = rng.integers(5, 10, n)
        for c in ("OR", "DR", "Ast", "TO", "Stl", "Blk", "PF"):
            d[f"{side}{c}"] = rng.integers(5, 30, n)
    return dataclasses.replace(raw, regular_season_detailed=d)


def test_snapshot_box_scores_hold_no_post_cutoff_or_tournament_rows(raws, cfg):
    raw = with_box_scores(raws["M"])
    cutoff = cfg.selection_sunday_cutoff
    assert (raw.regular_season_detailed.DayNum >= cutoff).any(), "Fixture needs late rows."
    snap = make_snapshot(raw, 2018, cutoff)
    d = snap.regular_season_detailed
    assert len(d) > 0
    assert d.DayNum.max() < cutoff
    assert set(d.Season) == {2018}
    key = ["Season", "DayNum", "WTeamID", "LTeamID"]
    assert d[key].merge(raw.tourney[key], on=key).empty


def test_check_rejects_leaky_box_scores(raws, cfg):
    raw = with_box_scores(raws["M"])
    snap = make_snapshot(raw, 2018, cfg.selection_sunday_cutoff)
    leaky = dataclasses.replace(snap, _regular_season_detailed=raw.regular_season_detailed)
    with pytest.raises(LeakError):
        leaky.check()


def test_snapshot_without_box_scores_has_none(raws, cfg):
    snap = make_snapshot(raws["W"], 2018, cfg.selection_sunday_cutoff)
    assert snap.regular_season_detailed is None
    assert box_score_stats(snap).empty
    assert massey_ranks(snap).empty


def test_box_score_stats_and_adjusted_ratings(raws, cfg):
    snap = make_snapshot(with_box_scores(raws["M"]), 2018, cfg.selection_sunday_cutoff)
    box = box_score_stats(snap)
    assert box.index.name == "TeamID"
    assert np.allclose(box.net_eff, box.off_eff - box.def_eff)
    assert (box.efg.between(0, 1)).all()
    adj = adjusted_ratings(snap)
    assert {"adj_margin", "adj_off", "adj_def", "adj_net"} <= set(adj.columns)
    # The strongest team by raw margin has a positive adjusted margin.
    rs = snap.regular_season
    wins = rs.groupby("WTeamID").size().reindex(adj.index, fill_value=0)
    assert adj.adj_margin[wins.idxmax()] > 0


def test_massey_ranks_use_the_last_pre_tournament_day(cfg):
    massey = pd.DataFrame(
        {
            "Season": [2018, 2018, 2018, 2018],
            "RankingDayNum": [100, 133, 133, 140],
            "SystemName": ["POM", "POM", "SAG", "POM"],
            "TeamID": [1101, 1101, 1101, 1101],
            "OrdinalRank": [50, 10, 20, 1],
        }
    )
    games = pd.DataFrame(
        columns=["Season", "DayNum", "WTeamID", "WScore", "LTeamID", "LScore", "WLoc", "NumOT"]
    )
    raw = RawData(
        gender="M",
        regular_season=games,
        tourney=games,
        seeds=pd.DataFrame(columns=["Season", "Seed", "TeamID"]),
        massey=massey,
    )
    snap = make_snapshot(raw, 2018, cfg.selection_sunday_cutoff, cfg.first_tournament_daynum)
    out = massey_ranks(snap)
    assert out.loc[1101, "rank_POM"] == 10
    assert out.loc[1101, "massey_median"] == 15


def test_margin_label_is_not_a_feature(raws, cfg):
    games = season_games(raws["M"], 2018, cfg.selection_sunday_cutoff, MARGIN_BUILDERS)
    assert "margin" in NON_FEATURES
    assert ((games.margin > 0) == (games.y == 1)).all()


def test_margin_to_prob_is_monotone_and_symmetric():
    rng = np.random.default_rng(0)
    m = rng.normal(0, 10, 400)
    y = (m + rng.normal(0, 8, 400) > 0).astype(int)
    for kind in ("spline", "logistic", "isotonic"):
        f = MarginToProb(kind).fit(np.concatenate([m, -m]), np.concatenate([y, 1 - y]))
        p = f.predict(np.array([-20.0, 0.0, 20.0]))
        assert p[0] <= p[1] <= p[2]
    with pytest.raises(ValueError):
        MarginToProb("unknown")


def test_margin_model_beats_coin_flip_and_respects_clip(raws, cfg):
    def factory():
        return MarginModel(name="margin_test", builders=MARGIN_BUILDERS, clip=0.05)

    boxed = {g: with_box_scores(r) for g, r in raws.items()}
    result = backtest(cfg, boxed, factory)
    assert summarize(result)["mean_brier"] < 0.25

    games = season_games(boxed["M"], 2018, cfg.selection_sunday_cutoff, MARGIN_BUILDERS)
    cols = [c for c in games.columns if c not in NON_FEATURES]
    m = factory().fit(games[cols], games.y.to_numpy(), margin=games.margin.to_numpy())
    p = m.predict(games[cols])
    assert p.min() >= 0.05 and p.max() <= 0.95
    # Swapping the teams negates the features and gives 1 - p.
    assert np.allclose(m.predict(-games[cols]), 1 - p, atol=1e-3)
