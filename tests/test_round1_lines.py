"""Tests for the round 1 price comparison, on synthetic prices."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mmlm.analysis.round1_lines import nested_weights, power_devig, pre_deadline


def test_power_devig_removes_a_known_margin():
    p = np.array([0.02, 0.3, 0.5, 0.97])
    k = 1.08
    # A book that follows the power model quotes 1 / p^(1/k).
    got = power_devig(p ** (-1 / k), (1 - p) ** (-1 / k))
    assert np.allclose(got, p, atol=1e-9)


def test_power_devig_is_symmetric_and_keeps_fair_prices():
    a, b = np.array([1.01, 1.5, 1.91]), np.array([21.0, 2.7, 1.91])
    assert np.allclose(power_devig(a, b) + power_devig(b, a), 1)
    assert np.isclose(power_devig(1.91, 1.91), 0.5)
    assert np.isclose(power_devig(1.25, 5.0), 0.8)


def test_power_devig_gives_nan_for_an_invalid_price():
    assert np.isnan(power_devig([np.nan, 1.0, 2.0], [1.5, 30.0, 0.0])).all()


def test_pre_deadline_keeps_only_active_prices_changed_before_the_deadline():
    deadline = pd.Series(pd.to_datetime(["2001-03-15T16:00Z", "2002-03-14T16:00Z"]), [2001, 2002])
    rows = [
        ("before", 2001, "2001-03-15T15:59:00Z", True),
        ("at", 2001, "2001-03-15T16:00:00Z", True),
        ("after", 2001, "2001-03-15T16:01:00Z", True),
        ("inactive", 2001, "2001-03-14T10:00:00Z", False),
        ("no_time", 2001, None, True),
        ("no_flag", 2001, "2001-03-14T10:00:00Z", None),
        ("own_season", 2002, "2002-03-14T17:00:00Z", True),
        ("own_season_ok", 2002, "2002-03-14T15:00:00Z", True),
    ]
    odds = pd.DataFrame(rows, columns=["name", "season", "last_update_utc", "line_active"])
    assert list(pre_deadline(odds, deadline).name) == ["before", "own_season_ok"]


def test_nested_weights_use_only_earlier_seasons():
    season = np.repeat([2001, 2002, 2003], 50)
    y = np.tile([0, 1], 75)
    df = pd.DataFrame({"season": season, "y": y, "p": 0.5, "market": np.where(y == 1, 0.9, 0.1)})
    assert nested_weights(df).to_dict() == {2001: 0.5, 2002: 1.0, 2003: 1.0}
    df.loc[df.season == 2003, "y"] = 1 - df.y
    assert nested_weights(df).loc[2003] == 1.0
