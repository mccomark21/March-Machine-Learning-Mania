"""Pre-cutoff views of the data. Feature builders receive only a SeasonSnapshot.

A SeasonSnapshot for season S holds:
- regular-season games of season S with DayNum < cutoff,
- the tournament seeds of season S (published on Selection Sunday),
- complete game data (regular season and tournament) for seasons before S.

It never holds a tournament game of season S or any row with Season > S.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from mmlm.data import RawData


class LeakError(AssertionError):
    """A snapshot contains a row that was not available before Selection Sunday."""


@dataclass(frozen=True)
class SeasonSnapshot:
    season: int
    gender: str
    cutoff: int
    _regular_season: pd.DataFrame
    _seeds: pd.DataFrame
    _past_regular_season: pd.DataFrame
    _past_tourney: pd.DataFrame

    # Each accessor returns a copy, so a builder cannot change the shared frames.
    @property
    def regular_season(self) -> pd.DataFrame:
        return self._regular_season.copy()

    @property
    def seeds(self) -> pd.DataFrame:
        return self._seeds.copy()

    @property
    def past_regular_season(self) -> pd.DataFrame:
        return self._past_regular_season.copy()

    @property
    def past_tourney(self) -> pd.DataFrame:
        return self._past_tourney.copy()

    def check(self) -> None:
        """Raise LeakError if any row breaks the no-leak rule."""
        rs = self._regular_season
        if len(rs) and ((rs.Season != self.season).any() or (rs.DayNum >= self.cutoff).any()):
            raise LeakError(f"Snapshot {self.season}: regular season has post-cutoff rows.")
        for name in ("_past_regular_season", "_past_tourney"):
            df = getattr(self, name)
            if len(df) and (df.Season >= self.season).any():
                raise LeakError(f"Snapshot {self.season}: {name} has rows from season >= S.")
        if len(self._seeds) and (self._seeds.Season != self.season).any():
            raise LeakError(f"Snapshot {self.season}: seeds from another season.")


def make_snapshot(raw: RawData, season: int, cutoff: int) -> SeasonSnapshot:
    rs = raw.regular_season
    snap = SeasonSnapshot(
        season=season,
        gender=raw.gender,
        cutoff=cutoff,
        _regular_season=rs[(rs.Season == season) & (rs.DayNum < cutoff)].reset_index(drop=True),
        _seeds=raw.seeds[raw.seeds.Season == season].reset_index(drop=True),
        _past_regular_season=rs[rs.Season < season].reset_index(drop=True),
        _past_tourney=raw.tourney[raw.tourney.Season < season].reset_index(drop=True),
    )
    snap.check()
    return snap
