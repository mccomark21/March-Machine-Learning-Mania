"""Tests for the per-season style analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mmlm.analysis.style import (
    fit_sharpen,
    forward_sharpen,
    model_upset_rate,
    oof_predictions,
    reliability,
    season_table,
    seed_upset_rate,
    sharpen,
    sharpness,
    top_seed_dominance,
)
from mmlm.models import seed_only


def test_sharpen_is_symmetric_and_a_one_is_a_no_op():
    p = np.array([0.1, 0.3, 0.5, 0.8])
    assert np.allclose(sharpen(p, 1.0), p)
    assert np.allclose(sharpen(1 - p, 1.7), 1 - sharpen(p, 1.7))
    assert sharpness(sharpen(p, 2.0)) > sharpness(p)


def test_fit_sharpen_recovers_a_known_slope():
    rng = np.random.default_rng(0)
    p_true = rng.uniform(0.05, 0.95, 20000)
    y = (rng.uniform(size=p_true.size) < p_true).astype(int)
    # The model is too timid by a slope of 1/1.5, so the fit must give about 1.5.
    p_timid = sharpen(p_true, 1 / 1.5)
    assert abs(fit_sharpen(p_timid, y) - 1.5) <= 0.1


def test_forward_sharpen_uses_only_earlier_seasons():
    rng = np.random.default_rng(1)
    rows = []
    for s in (2016, 2017, 2018):
        p = rng.uniform(0.1, 0.9, 200)
        rows.append(pd.DataFrame({"gender": "M", "season": s, "p": p, "y": (p > 0.5).astype(int)}))
    df = pd.concat(rows, ignore_index=True)
    out = forward_sharpen(df)
    assert (out[out.season == 2016].a == 1.0).all()
    # A change to the labels of 2018 must not change the slope of 2017 or 2018.
    df2 = df.copy()
    df2.loc[df2.season == 2018, "y"] = 1 - df2.loc[df2.season == 2018, "y"]
    out2 = forward_sharpen(df2)
    assert np.allclose(out.a, out2.a)


def test_upset_rates_and_reliability():
    df = pd.DataFrame({"seed_low": [1, 8, 3, 5], "seed_high": [16, 9, 3, 2], "y": [1, 0, 1, 1]})
    # Game 1: the better seed won. Game 2: seed 9 beat seed 8 (upset). Game 3: equal seeds,
    # left out. Game 4: seed 5 beat seed 2 (upset).
    assert seed_upset_rate(df) == 2 / 3
    assert model_upset_rate(np.array([0.9, 0.4, 0.6]), np.array([1, 1, 1])) == 1 / 3
    r = reliability(np.array([0.95, 0.05, 0.55]), np.array([1, 1, 0]))
    assert r.n.sum() == 3
    top = r[r.bin == "0.9-1.0"].iloc[0]
    assert top.n == 2 and top.obs == 0.5


def test_oof_predictions_and_season_table_on_synthetic_data(cfg, raws):
    df = oof_predictions(cfg, raws, seed_only)
    assert set(df.gender) == {"M", "W"}
    first = cfg.backtest_seasons()[0]
    assert first not in set(df.season)
    assert df.p.between(0, 1).all()
    table = season_table({"a": df, "b": df.assign(p=0.5)})
    assert (table.brier_b == 0.25).all()
    assert (table.sharp_b == 0).all()


def test_top_seed_dominance_on_synthetic_data(cfg, raws):
    d = top_seed_dominance(raws["M"], 2018, cfg.selection_sunday_cutoff)
    # The synthetic seeds go to the strongest teams, so the top seeds win more than half.
    assert d["top_winpct"] > 0.5
    assert d["gap_margin"] > 0
