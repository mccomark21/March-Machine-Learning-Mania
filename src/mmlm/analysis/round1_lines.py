"""Compare combo_v1 with betting prices on men's NCAA tournament round 1 games.

This is an analysis for the 2027 track only. The prices postdate Selection Sunday, so they
must never enter a SeasonSnapshot, a feature builder, or a benchmark model.

Run `python -m mmlm.analysis.round1_lines --coverage` to count the games without a score.
Run `python -m mmlm.analysis.round1_lines` for the full comparison. The choices were fixed
before the first scored run. See docs/wiki/experiments/round1-lines.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mmlm.config import REPO_ROOT, CompetitionConfig, load_config
from mmlm.data import RawData, load_raw

ODDS_DIR = REPO_ROOT / "data" / "external" / "march-madness-results-and-closing-odds"
ROUND_1 = "1/32-finals"
DEADLINE_HOUR_UTC = 16
WEIGHT_GRID = np.round(np.arange(0, 1.01, 0.05), 2)
DEFAULT_WEIGHT = 0.5
N_BOOT = 10_000
SCORED_GAMES = 130  # Approximate number of men's and women's games in one Kaggle score.
ROUND_1_GAMES = 32
# Names in the odds file that MTeamSpellings.csv does not hold.
ALIASES = {
    "chattanooga mocs": "chattanooga",
    "east tennessee st": "east tennessee state",
    "east. washington": "eastern washington",
    "louisiana lafayette": "louisiana-lafayette",
    "middle tenn. st.": "middle tennessee",
    "nebraska o.": "nebraska-omaha",
    "north dakota st": "north dakota state",
    "richmond spiders": "richmond",
    "smu mustangs": "smu",
    "saint josephs hawks": "saint joseph's",
    "st. john's (n.y.)": "st. john's",
    "st. louis billikens": "saint louis",
    "st. marys (ca)": "saint mary's",
    "st. peters": "saint peter's",
    "ucf knights": "ucf",
    "umbc retrievers": "umbc",
    "utah utes": "utah",
    "vcu rams": "vcu",
    "wisc. green bay": "green bay",
}


def power_devig(odds_a, odds_b) -> np.ndarray:
    """Return p(A wins) from two decimal prices, without the bookmaker margin.

    The power method finds k so that (1 / odds_a)^k + (1 / odds_b)^k = 1. A price that is
    missing or not above 1 gives NaN.
    """
    a, b = np.broadcast_arrays(np.asarray(odds_a, float), np.asarray(odds_b, float))
    ok = (a > 1) & (b > 1)
    qa, qb = 1 / np.where(ok, a, 2.0), 1 / np.where(ok, b, 2.0)
    # The sum falls as k rises. Bisect on log k, so that k covers e^-12 to e^12.
    lo, hi = np.full(a.shape, -12.0), np.full(a.shape, 12.0)
    for _ in range(80):
        mid = (lo + hi) / 2
        too_big = qa ** np.exp(mid) + qb ** np.exp(mid) > 1
        lo, hi = np.where(too_big, mid, lo), np.where(too_big, hi, mid)
    return np.where(ok, qa ** np.exp((lo + hi) / 2), np.nan)


def pre_deadline(odds: pd.DataFrame, deadline: pd.Series) -> pd.DataFrame:
    """Keep active prices whose last change came before the deadline of their season.

    Such a price was the bookmaker's price at the deadline. A row with no time, with no
    active flag, or with a change at or after the deadline does not pass.
    """
    active = odds.line_active.astype(str) == "True"
    changed = pd.to_datetime(odds.last_update_utc, utc=True)
    return odds[active & (changed < odds.season.map(deadline))]


def round1_games(raw: RawData, day_zero: pd.Series, seasons: list[int]) -> pd.DataFrame:
    """Return round 1 games: same region and seeds that sum to 17. Add the season's deadline."""
    t = raw.tourney[raw.tourney.Season.isin(seasons)]
    seed = raw.seeds.set_index(["Season", "TeamID"]).Seed
    w = seed.loc[list(zip(t.Season, t.WTeamID, strict=True))].to_numpy().astype(str)
    lo = seed.loc[list(zip(t.Season, t.LTeamID, strict=True))].to_numpy().astype(str)
    keep = [a[0] == b[0] and int(a[1:3]) + int(b[1:3]) == 17 for a, b in zip(w, lo, strict=True)]
    t = t[keep]
    low_won = t.WTeamID < t.LTeamID
    out = pd.DataFrame(
        {
            "season": t.Season,
            "low": np.minimum(t.WTeamID, t.LTeamID),
            "high": np.maximum(t.WTeamID, t.LTeamID),
            "score_low": np.where(low_won, t.WScore, t.LScore),
            "score_high": np.where(low_won, t.LScore, t.WScore),
        }
    )
    first_day = t.groupby("Season").DayNum.min()
    start = pd.to_datetime(day_zero.loc[first_day.index], format="%m/%d/%Y", utc=True)
    deadline = start + pd.to_timedelta(first_day, unit="D")
    out["deadline"] = out.season.map(deadline + pd.Timedelta(hours=DEADLINE_HOUR_UTC))
    return out.reset_index(drop=True)


def load_odds_games(odds_dir: Path, spellings: pd.DataFrame, seasons: list[int]) -> pd.DataFrame:
    """Return the round 1 games of the odds file with Kaggle team IDs."""
    g = pd.read_csv(odds_dir / "games.csv")
    g["season"] = g.season.str[:4].astype(int) + 1
    g = g[(g["round"] == ROUND_1) & g.season.isin(seasons)].copy()
    ids = dict(zip(spellings.TeamNameSpelling, spellings.TeamID, strict=True))
    for side in ("home", "away"):
        name = g[f"{side}_team"].str.lower().replace(ALIASES)
        unknown = sorted(set(name) - set(ids))
        if unknown:
            raise ValueError(f"The odds file has team names with no Kaggle team: {unknown}.")
        g[side] = name.map(ids)
    g["low"], g["high"] = g[["home", "away"]].min(axis=1), g[["home", "away"]].max(axis=1)
    return g


def market_table(cfg: CompetitionConfig, raw: RawData, odds_dir: Path = ODDS_DIR) -> pd.DataFrame:
    """One row per round 1 game. `market` is NaN if no price is provably pre-deadline.

    Each bookmaker price loses its margin first. The median over bookmakers then gives
    `market` (pre-deadline prices) and `closing` (all prices that are not inactive).
    """
    seasons = cfg.backtest_seasons()[1:]
    day_zero = pd.read_csv(cfg.raw_dir / "MSeasons.csv").set_index("Season").DayZero
    spellings = pd.read_csv(cfg.raw_dir / "MTeamSpellings.csv", encoding="latin-1")
    games = round1_games(raw, day_zero, seasons)
    listed = load_odds_games(odds_dir, spellings, seasons)
    df = games.merge(listed.drop(columns="date"), on=["season", "low", "high"], validate="1:1")
    if not len(df) == len(games) == len(listed):
        raise ValueError(f"Matched {len(df)} of {len(games)} Kaggle and {len(listed)} odds games.")
    home_low = df.home == df.low
    same = df.score_low == np.where(home_low, df.home_score, df.away_score)
    same &= df.score_high == np.where(home_low, df.away_score, df.home_score)
    df["score_match"] = same
    odds = pd.read_csv(odds_dir / "closing_odds.csv")
    odds = odds[odds.market == "moneyline"].merge(df[["game_id", "season", "home", "low"]])
    p_home = power_devig(odds.home_odds, odds.away_odds)
    odds["p_low"] = np.where(odds.home == odds.low, p_home, 1 - p_home)
    odds = odds.dropna(subset=["p_low"])
    early = pre_deadline(odds, games.groupby("season").deadline.first())
    late = odds[odds.line_active.astype(str) != "False"]
    df["market"] = df.game_id.map(early.groupby("game_id").p_low.median())
    df["books"] = df.game_id.map(early.groupby("game_id").size()).fillna(0).astype(int)
    df["closing"] = df.game_id.map(late.groupby("game_id").p_low.median())
    keep = ["season", "low", "high", "deadline", "score_match", "market", "books", "closing"]
    return df[keep]


def nested_weights(df: pd.DataFrame, market: str = "market") -> pd.Series:
    """Return the market weight of each season, chosen on the rows of earlier seasons only."""
    out = {}
    for s in sorted(df.season.unique()):
        past = df[df.season < s]
        if past.empty:
            out[s] = DEFAULT_WEIGHT
            continue
        loss = [np.mean((w * past[market] + (1 - w) * past.p - past.y) ** 2) for w in WEIGHT_GRID]
        out[s] = float(WEIGHT_GRID[int(np.argmin(loss))])
    return pd.Series(out)


def bootstrap(d: np.ndarray, season: np.ndarray | None = None, seed: int = 0):
    """Return the 95% percentile interval of the mean. With `season`, resample seasons."""
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    if season is None:
        means = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(axis=1)
    else:
        g = pd.Series(d).groupby(np.asarray(season)).agg(["sum", "size"]).to_numpy()
        pick = g[rng.integers(0, len(g), (N_BOOT, len(g)))].sum(axis=1)
        means = pick[:, 0] / pick[:, 1]
    return tuple(np.percentile(means, [2.5, 97.5]))


def compare(df: pd.DataFrame, market: str) -> None:
    """Print the comparison of combo_v1 with one market column on the rows of `df`."""
    w = nested_weights(df, market)
    ws = df.season.map(w)
    probs = {
        "combo_v1": df.p,
        "market": df[market],
        "nested": ws * df[market] + (1 - ws) * df.p,
        "half": 0.5 * df[market] + 0.5 * df.p,
    }
    loss = pd.DataFrame({k: (p - df.y) ** 2 for k, p in probs.items()})
    print(f"n = {len(df)}. Market weight per season: {w.to_dict()}")
    print(loss.mean().round(5).to_dict())
    pairs = [("market", "combo_v1"), ("nested", "combo_v1"), ("half", "combo_v1")]
    for a, b in [*pairs, ("nested", "market"), ("half", "market")]:
        d = loss[a] - loss[b]
        lo, hi = bootstrap(d)
        slo, shi = bootstrap(d, df.season)
        k = ROUND_1_GAMES / SCORED_GAMES
        print(
            f"{a} - {b}: {d.mean():+.5f} games [{lo:+.5f}, {hi:+.5f}] "
            f"seasons [{slo:+.5f}, {shi:+.5f}] Kaggle {d.mean() * k:+.5f} "
            f"[{lo * k:+.5f}, {hi * k:+.5f}]"
        )
    per = loss.groupby(df.season).mean()
    per.insert(0, "n", df.groupby("season").size())
    print(per.round(4).to_string())
    won = np.where((df.seed_low < df.seed_high) == (df.y == 1), "better seed won", "upset")
    split = loss.groupby(won).mean()
    split.insert(0, "n", pd.Series(won).value_counts())
    print(split.round(4).to_string())


def combo_predictions(cfg: CompetitionConfig, raw: RawData) -> pd.DataFrame:
    """Forward-only combo_v1 predictions. Raise if they do not give the harness scores."""
    from mmlm.analysis.style import oof_predictions
    from mmlm.harness import backtest
    from mmlm.models import MODELS

    preds = oof_predictions(cfg, {"M": raw}, MODELS["combo_v1"])
    want = pd.Series(backtest(cfg, {"M": raw}, MODELS["combo_v1"])["scores"]["M"])
    got = ((preds.p - preds.y) ** 2).groupby(preds.season).mean()
    if not np.allclose(got, want.loc[got.index], atol=1e-9):
        raise ValueError("The predictions do not give the scores of mmlm.harness.backtest.")
    print("Harness men's Brier per season:", want.round(5).to_dict())
    return preds


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--coverage", action="store_true", help="Count the games. Score nothing.")
    a = ap.parse_args(argv)
    cfg = load_config()
    raw = load_raw(cfg, "M")
    table = market_table(cfg, raw)
    table["covered"] = table.market.notna()
    print(table.groupby("season").covered.agg(["sum", "size"]).T.to_string())
    print(f"Covered: {table.covered.sum()} of {len(table)}. Closing: {table.closing.count()}.")
    print(f"Score mismatches: {(~table.score_match).sum()}.")
    print("Bookmakers per covered game:", table[table.covered].books.describe().to_dict())
    print(table.groupby("season").deadline.first().to_string())
    if a.coverage:
        return 0
    preds = combo_predictions(cfg, raw)
    df = table.merge(preds, on=["season", "low", "high"], validate="1:1")
    df["seed_gap"] = (df.seed_low - df.seed_high).abs()
    df["brier_combo"] = (df.p - df.y) ** 2
    df["brier_closing"] = (df.closing - df.y) ** 2
    cols = ["seed_gap", "brier_combo", "brier_closing"]
    print("\nCovered and uncovered games")
    print(df.groupby("covered")[cols].mean().round(4).to_string())
    print(pd.crosstab(df.covered, df.seed_gap).to_string())
    print("\nPRIMARY: pre-deadline price, covered games")
    compare(df[df.covered].reset_index(drop=True), "market")
    print("\nUPPER BOUND: closing price, all round 1 games")
    compare(df.reset_index(drop=True), "closing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
