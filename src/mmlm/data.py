"""Read raw Kaggle CSV files. Only the snapshot module and the harness may call this."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from mmlm.config import CompetitionConfig


@dataclass(frozen=True)
class RawData:
    """All raw frames for one gender. Do not pass this object to a feature builder."""

    gender: str
    regular_season: pd.DataFrame
    tourney: pd.DataFrame
    seeds: pd.DataFrame


def load_raw(cfg: CompetitionConfig, gender: str, raw_dir: Path | None = None) -> RawData:
    raw_dir = Path(raw_dir or cfg.raw_dir)
    files = cfg.genders[gender]
    missing = [f for k, f in files.items() if k != "teams" and not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing data files in {raw_dir}: {missing}. "
            f"Run `uv run python -m mmlm download --year {cfg.year}`."
        )
    return RawData(
        gender=gender,
        regular_season=pd.read_csv(raw_dir / files["regular_season"]),
        tourney=pd.read_csv(raw_dir / files["tourney"]),
        seeds=pd.read_csv(raw_dir / files["seeds"]),
    )
