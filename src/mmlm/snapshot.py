"""Pre-cutoff views of the data. Feature builders receive only a SeasonSnapshot.

A SeasonSnapshot for season S holds:
- regular-season games of season S with DayNum < cutoff, as compact results and, if the
  data has them, as box scores (detailed results),
- the tournament seeds of season S (published on Selection Sunday),
- complete game data (regular season and tournament) for seasons before S,
- ranking rows (Massey ordinals) of season S with RankingDayNum < ranking_cutoff, plus
  complete ranking rows of seasons before S,
- the conference of each team in season S. The conferences are fixed before the season
  starts, so they hold no game result,
- player box scores of season S with DayNum < cutoff, if the data has them.

The game cutoff keeps DayNum <= 132 (Selection Sunday). The ranking cutoff is the first
tournament DayNum (134), so it keeps the final pre-tournament ranks at RankingDayNum 133.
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
    ranking_cutoff: int = 0
    _massey: pd.DataFrame | None = None
    _regular_season_detailed: pd.DataFrame | None = None
    _conferences: pd.DataFrame | None = None
    _player_box: pd.DataFrame | None = None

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

    @property
    def massey(self) -> pd.DataFrame | None:
        """Massey ordinals, or None if the gender has no ranking file."""
        return None if self._massey is None else self._massey.copy()

    @property
    def regular_season_detailed(self) -> pd.DataFrame | None:
        """Box scores of the pre-cutoff games of season S, or None if the data has none."""
        d = self._regular_season_detailed
        return None if d is None else d.copy()

    @property
    def conferences(self) -> pd.DataFrame | None:
        """Conference of each team in season S, or None if the data has none."""
        c = self._conferences
        return None if c is None else c.copy()

    @property
    def player_box(self) -> pd.DataFrame | None:
        """Player box scores of the pre-cutoff games of season S, or None if there are none."""
        p = self._player_box
        return None if p is None else p.copy()

    def check(self) -> None:
        """Raise LeakError if any row breaks the no-leak rule."""
        for name in ("_regular_season", "_regular_season_detailed", "_player_box"):
            rs = getattr(self, name)
            if rs is None or not len(rs):
                continue
            if (rs.Season != self.season).any() or (rs.DayNum >= self.cutoff).any():
                raise LeakError(f"Snapshot {self.season}: {name} has post-cutoff rows.")
        for name in ("_past_regular_season", "_past_tourney"):
            df = getattr(self, name)
            if len(df) and (df.Season >= self.season).any():
                raise LeakError(f"Snapshot {self.season}: {name} has rows from season >= S.")
        if len(self._seeds) and (self._seeds.Season != self.season).any():
            raise LeakError(f"Snapshot {self.season}: seeds from another season.")
        c = self._conferences
        if c is not None and len(c) and (c.Season != self.season).any():
            raise LeakError(f"Snapshot {self.season}: conferences from another season.")
        m = self._massey
        if m is not None and len(m):
            late = (m.Season > self.season) | (
                (m.Season == self.season) & (m.RankingDayNum >= self.ranking_cutoff)
            )
            if late.any():
                raise LeakError(f"Snapshot {self.season}: rankings have post-cutoff rows.")


def make_snapshot(
    raw: RawData, season: int, cutoff: int, ranking_cutoff: int | None = None
) -> SeasonSnapshot:
    """Build the snapshot of `season`. Games need DayNum < cutoff.

    Ranking rows need RankingDayNum < ranking_cutoff. With no ranking_cutoff, use cutoff.
    """
    rs = raw.regular_season
    if ranking_cutoff is None:
        ranking_cutoff = cutoff
    massey = None
    if raw.massey is not None:
        m = raw.massey
        keep = (m.Season < season) | ((m.Season == season) & (m.RankingDayNum < ranking_cutoff))
        massey = m[keep].reset_index(drop=True)
    detailed = None
    if raw.regular_season_detailed is not None:
        d = raw.regular_season_detailed
        detailed = d[(d.Season == season) & (d.DayNum < cutoff)].reset_index(drop=True)
    conferences = None
    if raw.conferences is not None:
        c = raw.conferences
        conferences = c[c.Season == season].reset_index(drop=True)
    player_box = None
    if raw.player_box is not None:
        p = raw.player_box
        player_box = p[(p.Season == season) & (p.DayNum < cutoff)].reset_index(drop=True)
    snap = SeasonSnapshot(
        season=season,
        gender=raw.gender,
        cutoff=cutoff,
        _regular_season=rs[(rs.Season == season) & (rs.DayNum < cutoff)].reset_index(drop=True),
        _seeds=raw.seeds[raw.seeds.Season == season].reset_index(drop=True),
        _past_regular_season=rs[rs.Season < season].reset_index(drop=True),
        _past_tourney=raw.tourney[raw.tourney.Season < season].reset_index(drop=True),
        ranking_cutoff=ranking_cutoff,
        _massey=massey,
        _regular_season_detailed=detailed,
        _conferences=conferences,
        _player_box=player_box,
    )
    snap.check()
    return snap
