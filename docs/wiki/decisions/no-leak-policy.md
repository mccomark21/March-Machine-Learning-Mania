# No-leak policy

## Decision (2026-12-02)

For season S, a feature may use only data that was available before Selection Sunday of
season S. Complete data from seasons before S is allowed.

## The cutoff

As of `mccomark21/March-Machine-Learning-Mania@224dd5e` (2026-12-02),
`competitions/2026/config.yaml` sets `selection_sunday_cutoff: 133`. The snapshot keeps rows
with `DayNum < 133`, so it keeps DayNum 132 and earlier.

Source: the Kaggle data description for this competition series states that DayNum 132 is
Selection Sunday. On 2026-12-02 the download of the 2026 data failed with HTTP 403, because
the account had not accepted the competition rules. Thus nobody checked the value against
the 2026 data page or the data files on that date. Do this check when the data is available:

1. Read the "Data Section 1" text on the competition data page.
2. Confirm that `MRegularSeasonCompactResults.csv` and `WRegularSeasonCompactResults.csv`
   have no DayNum above 132.
3. Confirm that the smallest DayNum in each tournament results file is 133 or higher.

Some conference final games occur on Selection Sunday (DayNum 132). The cutoff includes them,
because they end before the selection show. The seeds of season S are allowed, because the
selection committee publishes them on Selection Sunday.

## How the code enforces it

As of `mccomark21/March-Machine-Learning-Mania@224dd5e` (2026-12-02):

- `mmlm.snapshot.make_snapshot` builds a `SeasonSnapshot` from the raw frames. The snapshot
  holds the pre-cutoff regular season of S, the seeds of S, and all games of earlier seasons.
- `SeasonSnapshot.check` raises `LeakError` if a row breaks the rule. `make_snapshot` calls it.
- Each snapshot accessor returns a copy. A builder cannot change shared frames.
- Feature builders receive only the snapshot. The harness holds the tournament results and
  uses them only as labels.
- `tests/test_no_leak.py` wraps a spy builder around a full backtest. The test proves that
  every snapshot holds no post-cutoff row and no tournament row of season S.

## Known limit

As of `mccomark21/March-Machine-Learning-Mania@224dd5e` (2026-12-02), the backtest is
leave-one-season-out. The model weights for held-out season S are fit on tournament games
of other seasons, which include later seasons. The features obey the cutoff. The model
weights can still carry a small amount of information from after season S. A forward-only
backtest (train on seasons before S only) would remove this. Nobody built it on that date.
