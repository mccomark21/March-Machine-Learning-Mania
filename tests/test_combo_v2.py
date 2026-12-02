"""Tests for combo_v2: quality-win points, forward-only calibration, and ForwardSelect."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from mmlm.data import RawData
from mmlm.features import quality_win_points
from mmlm.harness import backtest
from mmlm.models import (
    CAL_ISOTONIC,
    CAL_NONE,
    MODELS,
    ForwardSelect,
    LogisticModel,
    SymmetricIsotonic,
    combo_v2,
    forward_calibrated,
)
from mmlm.snapshot import make_snapshot


def test_quality_win_points_uses_seed_tiers():
    cols = ["Season", "DayNum", "WTeamID", "WScore", "LTeamID", "LScore", "WLoc", "NumOT"]
    rs = pd.DataFrame(
        [
            (2020, 10, 1, 70, 2, 60, "N", 0),  # 1 beats a 2 seed: 6 points
            (2020, 11, 1, 70, 3, 60, "N", 0),  # 1 beats a 9 seed: 4 points
            (2020, 12, 1, 70, 4, 60, "N", 0),  # 1 beats an unseeded team: 0.25
            (2020, 13, 4, 70, 2, 60, "N", 0),  # 4 beats a 2 seed: 6 points
            (2020, 140, 3, 70, 2, 60, "N", 0),  # after the cutoff: ignored
        ],
        columns=cols,
    )
    raw = RawData(
        gender="M",
        regular_season=rs,
        tourney=rs.iloc[:0],
        seeds=pd.DataFrame(
            [(2020, "W02", 2), (2020, "X09", 3)], columns=["Season", "Seed", "TeamID"]
        ),
    )
    snap = make_snapshot(raw, 2020, 133)
    q = quality_win_points(snap).qw_pts
    assert q[1] == 10.25
    assert q[4] == 6.0
    assert q[2] == 0.0 and q[3] == 0.0


def test_symmetric_isotonic_gives_complementary_probabilities():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=500)
    y = (rng.uniform(size=500) < p).astype(int)
    cal = SymmetricIsotonic().fit(p, y)
    np.testing.assert_allclose(cal.predict(p) + cal.predict(1 - p), 1.0, atol=1e-12)


def test_forward_calibration_uses_only_earlier_seasons():
    rng = np.random.default_rng(1)
    oof = {t: rng.uniform(size=50) for t in range(2010, 2016)}
    oof_y = {t: rng.integers(0, 2, 50) for t in oof}
    a = forward_calibrated(oof, oof_y, min_seasons=2)
    # Too few earlier seasons: no change.
    np.testing.assert_array_equal(a[2010], oof[2010])
    np.testing.assert_array_equal(a[2011], oof[2011])
    # A change to a later season does not change an earlier calibrated season.
    oof_y2 = dict(oof_y)
    oof_y2[2015] = 1 - oof_y[2015]
    b = forward_calibrated(oof, oof_y2, min_seasons=2)
    for t in range(2010, 2015):
        np.testing.assert_array_equal(a[t], b[t])


def test_forward_select_chooses_the_informative_candidate():
    rng = np.random.default_rng(2)
    n = 600
    season = np.repeat(np.arange(2010, 2016), n // 6)
    sig = rng.normal(size=n)
    y = (sig + rng.normal(scale=0.5, size=n) > 0).astype(int)
    x = pd.DataFrame({"k0__noise": rng.normal(size=n), "k1__sig": sig})  # k0 is noise, k1 is signal
    m = ForwardSelect(
        name="t",
        candidates={
            "noise": lambda: LogisticModel(name="n", builders=[]),
            "signal": lambda: LogisticModel(name="s", builders=[]),
        },
    )
    m.fit(x, y, margin=np.zeros(n), season=season)
    assert m.choice[0] == "signal"
    assert m.choice[1] in (CAL_NONE, CAL_ISOTONIC)
    assert m.predict(x).shape == (n,)


def test_combo_v2_runs_forward_backtest(cfg, raws):
    assert "combo_v2" in MODELS
    first = cfg.backtest["first_season"]
    short = {**cfg.backtest, "last_season": first + 3, "skip_seasons": []}
    result = backtest(dataclasses.replace(cfg, backtest=short), raws, combo_v2)
    for g in ("M", "W"):
        vals = list(result["scores"][g].values())
        assert vals and all(0.0 <= v <= 1.0 for v in vals)
