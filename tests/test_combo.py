"""Tests for the combo_v1 model and the symmetric ratings v2 model."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mmlm.models import MODELS, BlendModel, combo_v1, ratings_v2_sym
from mmlm.womens import CalibratedLogistic


def test_combo_v1_routes_each_gender():
    m = combo_v1()
    assert isinstance(m.for_gender("M"), BlendModel)
    assert isinstance(m.for_gender("W"), CalibratedLogistic)
    assert "combo_v1" in MODELS and "ratings_v2_sym" in MODELS


def test_ratings_v2_sym_gives_complementary_probabilities():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(400, 3)), columns=["seed_diff", "mr_diff", "massey_diff"])
    y = (x.sum(axis=1) + rng.normal(size=400) > 0.5).astype(int).to_numpy()
    m = ratings_v2_sym().fit(x, y)
    p, q = m.predict(x), m.predict(-x)
    np.testing.assert_allclose(p + q, 1.0, atol=1e-12)
