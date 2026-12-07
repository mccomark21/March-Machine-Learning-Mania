"""Tests for the rank simulation: the bracket, the scoring, and the strategies."""

from __future__ import annotations

import numpy as np
import pytest

from mmlm.analysis.rank import (
    GENDERS,
    MODEL_NAMES,
    REGIONS,
    Bracket,
    Field,
    Truth,
    boost,
    bracket_slots,
    entry_matrices,
    field_scores,
    field_titles,
    play,
    sigmoid,
    simulate,
    split_choice,
    strategies,
    summarize_ranks,
    title_chances,
)


def make_seeds() -> dict[str, int]:
    """64 seeds plus one play-in game for the 16 seed of region W. 65 teams."""
    keys = [f"{r}{s:02d}" for r in REGIONS for s in range(1, 17)]
    keys = ["W16a", "W16b"] + [k for k in keys if k != "W16"]
    return {k: i for i, k in enumerate(keys)}


@pytest.fixture
def brackets():
    seeds = make_seeds()
    strength = np.array([(8.5 - int(k[1:3])) / 5 for k in seeds])
    lg = strength[:, None] - strength[None, :]
    b = Bracket(bracket_slots(seeds), np.stack([lg] * len(MODEL_NAMES)))
    return dict.fromkeys(GENDERS, b)


def test_bracket_plays_63_games_and_the_favourites_meet_in_the_right_rounds():
    seeds = make_seeds()
    name = {v: k for k, v in seeds.items()}
    n = len(seeds)
    # The better seed always wins. Between equal seeds, the earlier region wins.
    order = np.array([int(name[i][1:3]) * 10 + REGIONS.index(name[i][0]) for i in range(n)])
    p = (order[:, None] < order[None, :]).astype(float)
    p[seeds["W16b"], seeds["W16a"]] = 1.0
    win, lose = play(bracket_slots(seeds), p, np.random.default_rng(0))
    pairs = [{name[w], name[x]} for w, x in zip(win, lose, strict=True)]
    assert len(pairs) == 63
    assert pairs[0] == {"W01", "W16b"}
    assert {"W08", "W09"} in pairs[:32] and {"X07", "X10"} in pairs[:32]
    assert {"W01", "W08"} in pairs[32:48] and {"W01", "W04"} in pairs[48:56]
    assert pairs[60:] == [{"W01", "X01"}, {"Y01", "Z01"}, {"W01", "Y01"}]


def test_title_chances_match_the_simulated_champions(brackets):
    b = brackets["M"]
    p = sigmoid(b.logits[0])
    exact = title_chances(b.slots, p)
    assert exact.sum() == pytest.approx(1)
    rng = np.random.default_rng(0)
    n = 4000
    champs = np.bincount([play(b.slots, p, rng)[0][-1] for _ in range(n)], minlength=len(p)) / n
    assert np.abs(champs - exact).max() < 0.03


def test_boost_changes_one_team_and_keeps_symmetry(brackets):
    p = sigmoid(brackets["M"].logits[0])
    q = boost(p, 3, 0.5)
    assert np.allclose(q + q.T, 1)
    assert q[3, 7] == pytest.approx(p[3, 7] + 0.5 * (1 - p[3, 7]))
    rest = np.delete(np.arange(len(p)), 3)
    assert np.array_equal(q[np.ix_(rest, rest)], p[np.ix_(rest, rest)])
    assert np.allclose(np.delete(boost(p, 3, 1.0)[3], 3), 1)


def test_strategies_change_only_the_named_gender(brackets):
    mats = entry_matrices(brackets)
    for i, (name, _, _, genders) in enumerate(strategies()):
        for g in GENDERS:
            changed = not np.allclose(mats[g][i], mats[g][0])
            assert changed == (g in genders), name


def test_field_score_is_the_brier_score_of_the_model_without_noise(brackets):
    b = brackets["M"]
    rng = np.random.default_rng(0)
    p = sigmoid(b.logits[0])
    games = {g: play(b.slots, p, rng) for g in GENDERS}
    exact = np.mean([(1 - p[games[g]]) ** 2 for g in GENDERS])
    quiet = Field(serious=1, skill=0, noise=0, casual_noise=0, slope_sd=0, gamblers=0)
    truths = {g: b.logits[0] for g in GENDERS}
    scores, _ = field_scores(brackets, truths, games, field_titles(brackets), quiet, 5, rng)
    assert np.allclose(scores, exact, atol=1e-6)
    # A forced champion changes the score.
    loud = Field(serious=1, skill=0, noise=0, casual_noise=0, slope_sd=0, gamblers=1)
    scores, gambler = field_scores(brackets, truths, games, field_titles(brackets), loud, 5, rng)
    assert gambler.all() and not np.isclose(scores, exact).any()


def test_plain_entry_has_the_lowest_expected_brier_when_its_model_is_the_truth(brackets):
    truth = Truth(tau=0, other=0, slope=1, slope_sd=0)
    r = simulate(brackets, truth, Field(), 1500, 0, n_field=50)
    t = summarize_ranks(r["score"], r["rank"], 50)
    assert (t.cost[1:] + 3 * t.cost_se[1:] > 0).all()
    assert t.set_index("strategy").cost["sharpen 2.0 MW"] > 0
    assert (r["rank"] >= 1).all() and (r["rank"] <= 51).all()


def test_summary_and_split_choice():
    n = len(strategies())
    rank = np.full((8, n), 100)
    rank[:, 2] = [1, 1, 8, 100, 1, 100, 100, 100]
    score = np.tile(np.arange(n) / 100, (8, 1))
    t = summarize_ranks(score, rank, 100)
    assert t.top1[2] == 3 / 8 and t.top10[2] == 4 / 8 and t.d_top10[2] == 4 / 8
    assert t.cost[2] == pytest.approx(0.02) and t.cost_se[2] == pytest.approx(0)
    best, odd = split_choice(rank, 10)
    assert best == 2 and (rank[odd][:, 2] <= 10).mean() == 1 / 4
