"""Read raw Kaggle CSV files. Only the snapshot module and the harness may call this."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from mmlm.config import CompetitionConfig

OPTIONAL_FILES = ("teams", "massey", "regular_season_detailed", "conferences", "player_box")


@dataclass(frozen=True)
class RawData:
    """All raw frames for one gender. Do not pass this object to a feature builder."""

    gender: str
    regular_season: pd.DataFrame
    tourney: pd.DataFrame
    seeds: pd.DataFrame
    # Massey ordinals. Kaggle publishes them for men only, so this is None for women.
    massey: pd.DataFrame | None = None
    # Regular-season box scores. None if the config names no file or the file is missing.
    regular_season_detailed: pd.DataFrame | None = None
    # Conference of each team per season (TeamConferences). None if the file is missing.
    conferences: pd.DataFrame | None = None
    # Player minutes and production per regular-season game, from mmlm.player_box. External
    # data with the Kaggle DayNum. None if the file is missing.
    player_box: pd.DataFrame | None = None


def load_raw(cfg: CompetitionConfig, gender: str, raw_dir: Path | None = None) -> RawData:
    raw_dir = Path(raw_dir or cfg.raw_dir)
    files = cfg.genders[gender]
    missing = [
        f for k, f in files.items() if k not in OPTIONAL_FILES and not (raw_dir / f).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing data files in {raw_dir}: {missing}. "
            f"Run `uv run python -m mmlm download --year {cfg.year}`."
        )

    def optional(key: str) -> pd.DataFrame | None:
        if key in files and (raw_dir / files[key]).exists():
            return pd.read_csv(raw_dir / files[key])
        return None

    return RawData(
        gender=gender,
        regular_season=pd.read_csv(raw_dir / files["regular_season"]),
        tourney=pd.read_csv(raw_dir / files["tourney"]),
        seeds=pd.read_csv(raw_dir / files["seeds"]),
        massey=optional("massey"),
        regular_season_detailed=optional("regular_season_detailed"),
        conferences=optional("conferences"),
        player_box=optional("player_box"),
    )
