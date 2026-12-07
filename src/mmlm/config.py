"""Load a per-year competition config from competitions/<year>/config.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPETITIONS_DIR = REPO_ROOT / "competitions"


@dataclass(frozen=True)
class CompetitionConfig:
    year: int
    kaggle_slug: str
    metric: str
    selection_sunday_cutoff: int
    first_tournament_daynum: int
    submission: dict[str, Any]
    genders: dict[str, dict[str, str]]
    backtest: dict[str, Any]
    # Upload guard. `mmlm upload` refuses unless kaggle_slug is in upload_allowlist and
    # late_submission_allowed is true. Only a human decision adds these keys to a config.
    upload_allowlist: tuple[str, ...] = ()
    late_submission_allowed: bool = False
    # Season -> Kaggle slug of each past leaderboard scored by Brier on played games.
    brier_leaderboards: dict[int, str] = field(default_factory=dict)

    @property
    def raw_dir(self) -> Path:
        return REPO_ROOT / "data" / "raw" / str(self.year)

    def backtest_seasons(self) -> list[int]:
        b = self.backtest
        skip = set(b.get("skip_seasons", []))
        return [s for s in range(b["first_season"], b["last_season"] + 1) if s not in skip]


def available_years() -> list[int]:
    return sorted(int(p.name) for p in COMPETITIONS_DIR.iterdir() if (p / "config.yaml").exists())


def load_config(year: int | None = None, path: Path | None = None) -> CompetitionConfig:
    """Load the config for `year`. With no year, load the latest configured year."""
    if path is None:
        if year is None:
            year = available_years()[-1]
        path = COMPETITIONS_DIR / str(year) / "config.yaml"
    data = yaml.safe_load(Path(path).read_text())
    if year is not None and data["year"] != year:
        raise ValueError(f"Config {path} has year {data['year']}, expected {year}.")
    return CompetitionConfig(
        year=int(data["year"]),
        kaggle_slug=data["kaggle_slug"],
        metric=data["metric"],
        selection_sunday_cutoff=int(data["selection_sunday_cutoff"]),
        first_tournament_daynum=int(data["first_tournament_daynum"]),
        submission=data["submission"],
        genders=data["genders"],
        backtest=data["backtest"],
        upload_allowlist=tuple(data.get("upload_allowlist") or ()),
        late_submission_allowed=data.get("late_submission_allowed") is True,
        brier_leaderboards=data.get("brier_leaderboards") or {},
    )
