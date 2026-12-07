"""Read raw Kaggle CSV files. Only the snapshot module and the harness may call this."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from mmlm.config import CompetitionConfig
from mmlm.spreads import match_spreads, read_spreads

OPTIONAL_FILES = (
    "teams",
    "massey",
    "regular_season_detailed",
    "conferences",
    "spreads",
    "team_spellings",
    "season_dates",
)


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
    # Point spreads mapped to Kaggle games (mmlm.spreads.SPREAD_COLS), tournament games
    # included. The snapshot filters them. None if the gender has no spread file.
    spreads: pd.DataFrame | None = None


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

    regular_season = pd.read_csv(raw_dir / files["regular_season"])
    tourney = pd.read_csv(raw_dir / files["tourney"])
    spreads = None
    espn = None
    if "spreads" in files and (raw_dir / files["spreads"]).exists():
        try:
            espn = read_spreads(raw_dir / files["spreads"])
        except ImportError:
            warnings.warn(
                "The spreads were not loaded, because pyarrow is not installed. Only the "
                "market models need them. Run `uv run --group market python -m mmlm ...`.",
                stacklevel=2,
            )
    if espn is not None:
        spreads = match_spreads(
            espn,
            pd.read_csv(raw_dir / files["team_spellings"], encoding="utf-8"),
            pd.read_csv(raw_dir / files["season_dates"]),
            pd.concat([regular_season, tourney], ignore_index=True),
        )

    return RawData(
        gender=gender,
        regular_season=regular_season,
        tourney=tourney,
        seeds=pd.read_csv(raw_dir / files["seeds"]),
        massey=optional("massey"),
        regular_season_detailed=optional("regular_season_detailed"),
        conferences=optional("conferences"),
        spreads=spreads,
    )
