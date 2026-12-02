"""Write and validate a submission file. This module never uploads to Kaggle."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from mmlm.config import CompetitionConfig
from mmlm.data import RawData
from mmlm.features import build_team_features, pair_features
from mmlm.harness import NON_FEATURES, check_train_seasons, fit_model, season_games
from mmlm.snapshot import make_snapshot
from mmlm.womens import gender_factory

# Kaggle TeamIDs: men's IDs start with 1, women's IDs start with 3.
GENDER_ID_PREFIX = {"M": "1", "W": "3"}


def id_regex(cfg: CompetitionConfig) -> re.Pattern:
    fmt = cfg.submission["id_format"]
    pattern = fmt.format(season=r"(\d{4})", low_team=r"(\d{4})", high_team=r"(\d{4})")
    return re.compile(f"^{pattern}$")


def validate(cfg: CompetitionConfig, sub: pd.DataFrame, sample: pd.DataFrame) -> list[str]:
    """Return a list of problems. An empty list means that the submission is valid."""
    idc, pc = cfg.submission["id_column"], cfg.submission["pred_column"]
    if list(sub.columns) != [idc, pc]:
        return [f"Columns must be [{idc}, {pc}], got {list(sub.columns)}."]
    errors: list[str] = []
    ids = sub[idc].astype(str)
    rx = id_regex(cfg)
    bad = [i for i in ids if not rx.match(i)]
    if bad:
        errors.append(f"{len(bad)} IDs do not match the format. First bad ID: {bad[0]}.")
    else:
        parts = ids.str.split("_", expand=True).astype(int)
        if (parts[1] >= parts[2]).any():
            errors.append("Some IDs do not put the lower TeamID first.")
        if (parts[0] != cfg.year).any():
            errors.append(f"Some IDs are not for season {cfg.year}.")
    if ids.duplicated().any():
        errors.append("The file has duplicate IDs.")
    if set(ids) != set(sample[idc].astype(str)):
        errors.append("The set of IDs is not the same as the set in the sample submission.")
    pred = pd.to_numeric(sub[pc], errors="coerce")
    if pred.isna().any() or ((pred < 0) | (pred > 1)).any():
        errors.append("Each Pred must be a number in [0, 1]. Missing values are not allowed.")
    return errors


def write_submission(
    cfg: CompetitionConfig,
    raws: dict[str, RawData],
    model_factory,
    out: Path,
    sample: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Fit on all backtest seasons, predict every ID in the sample file, and write a CSV."""
    idc, pc = cfg.submission["id_column"], cfg.submission["pred_column"]
    if sample is None:
        sample = pd.read_csv(cfg.raw_dir / cfg.submission["sample_file"])
    parts = sample[idc].str.split("_", expand=True).astype(int)
    preds = pd.Series(np.nan, index=sample.index)
    cutoff, rank_cutoff = cfg.selection_sunday_cutoff, cfg.first_tournament_daynum
    for gender, raw in raws.items():
        factory = gender_factory(model_factory, gender)
        builders = factory().builders
        train = pd.concat(
            [season_games(raw, s, cutoff, builders, rank_cutoff) for s in cfg.backtest_seasons()],
            ignore_index=True,
        )
        check_train_seasons(train.season, cfg.year)
        cols = [c for c in train.columns if c not in NON_FEATURES]
        model = fit_model(factory, train, cols)
        team_feats = build_team_features(
            make_snapshot(raw, cfg.year, cutoff, rank_cutoff), builders
        )
        mask = parts[1].astype(str).str[0] == GENDER_ID_PREFIX[gender]
        if not mask.any():
            continue
        x = pair_features(team_feats, parts.loc[mask, 1].to_numpy(), parts.loc[mask, 2].to_numpy())
        preds[mask] = model.predict(x[cols])
    sub = pd.DataFrame({idc: sample[idc], pc: preds.fillna(0.5).clip(0.0, 1.0)})
    errors = validate(cfg, sub, sample)
    if errors:
        raise ValueError("The submission is not valid: " + " ".join(errors))
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    return sub
