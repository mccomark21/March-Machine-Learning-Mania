"""Config, harness, experiment log, and submission checks on synthetic data."""

from __future__ import annotations

import csv
import itertools

import pandas as pd

from mmlm.config import available_years, load_config
from mmlm.harness import backtest, log_result, summarize
from mmlm.models import baseline
from mmlm.submission import validate, write_submission


def test_config_loads_latest_year():
    cfg = load_config()
    assert cfg.year == available_years()[-1]
    assert cfg.selection_sunday_cutoff > 0
    assert 2020 not in cfg.backtest_seasons()


def test_baseline_backtest_beats_coin_flip(raws, cfg):
    result = backtest(cfg, raws, baseline)
    s = summarize(result)
    assert set(result["scores"]) == {"M", "W"}
    assert s["mean_brier"] < 0.25


def test_log_result_appends_rows(raws, cfg, tmp_path):
    path = tmp_path / "results.csv"
    result = backtest(cfg, raws, baseline)
    log_result(cfg, result, path)
    log_result(cfg, result, path)
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == 2
    assert rows[0]["model"] == "baseline_seed_elo_margin_lr"


def make_sample(cfg, raws):
    ids = []
    for raw in raws.values():
        teams = sorted(raw.seeds[raw.seeds.Season == cfg.year].TeamID)
        ids += [f"{cfg.year}_{a}_{b}" for a, b in itertools.combinations(teams, 2)]
    return pd.DataFrame({"ID": ids, "Pred": 0.5})


def test_write_submission_is_valid(raws, cfg, tmp_path):
    sample = make_sample(cfg, raws)
    sub = write_submission(cfg, raws, baseline, tmp_path / "sub.csv", sample=sample)
    assert validate(cfg, sub, sample) == []
    assert sub.Pred.between(0, 1).all()


def test_validate_catches_errors(raws, cfg):
    sample = make_sample(cfg, raws)
    bad = sample.copy()
    bad.loc[0, "Pred"] = 1.5
    bad.loc[1, "ID"] = f"{cfg.year}_3200_3101"
    errors = validate(cfg, bad, sample)
    assert any("Pred" in e for e in errors)
    assert any("lower TeamID" in e for e in errors)
