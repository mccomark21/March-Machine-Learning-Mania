"""Simulate the Kaggle rank of an entry, with and without a deliberate variance strategy.

One simulated world has three steps:
1. Truth. Draw the true win chances (`draw_truth`) and play both tournaments on a
   pre-cutoff bracket (`play`).
2. Field. Draw the other entries (`field_scores`). All entries score on the same games.
3. Entry. Score every strategy of `strategies()` and count the field entries that beat it.

Nothing here trains a submission model or writes a submission file.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from mmlm.analysis.style import _logit, sharpen
from mmlm.config import REPO_ROOT, CompetitionConfig
from mmlm.data import RawData
from mmlm.features import build_team_features, pair_features
from mmlm.harness import NON_FEATURES, fit_model, season_games, train_rows
from mmlm.snapshot import make_snapshot
from mmlm.womens import gender_factory

# Our entry is ENTRY. The truth and the field use mixtures of all models in MODEL_NAMES.
ENTRY = "combo_v1"
MODEL_NAMES = (ENTRY, "winner2026_model", "ratings", "ratings_seed_only")
GENDERS = ("M", "W")
REGIONS = "WXYZ"
SEED_ORDER = (1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15)
TOPS = (1, 5, 10)
N_FIELD = 3500


@dataclass(frozen=True)
class Bracket:
    """One gender and season. `slots` holds 64 rows of two team indexes. A slot without a
    play-in game holds the same team twice. `logits` maps a model to a matrix L, where
    sigmoid(L[i, j]) is the chance that team i beats team j."""

    slots: np.ndarray
    logits: np.ndarray  # models x teams x teams, in the order of MODEL_NAMES


@dataclass(frozen=True)
class Truth:
    """Assumptions about the true win chances.

    tau: SD of the error in each team's strength, in log-odds.
    other: the weight of the non-entry model in the truth is uniform on [0, other].
    slope: how sharp the truth is, compared with the models. 1 = the models are calibrated.
    slope_sd: SD of log(slope) between tournaments. At 0.1 the real scores of the entry
    vary more between seasons than the simulated ones. At 0.3 the two spreads are closer.
    """

    tau: float = 0.35
    other: float = 1.0
    slope: float = 1.0
    slope_sd: float = 0.3


@dataclass(frozen=True)
class Field:
    """Assumptions about the other entries. `fit_field` fits all values but `crowd`.

    serious: share of entries built on a rating model. The rest are casual.
    skill: a serious entry knows a share of the hidden truth, uniform on [0, skill].
    noise, casual_noise: SD of the private error in each team's strength, in log-odds.
    slope_sd: SD of the log sharpness of an entry.
    gamblers: share of entries that force a champion in the men's, women's, or both brackets.
    crowd: a gambler picks a team in proportion to (title chance) ^ crowd.
    """

    serious: float = 0.5
    skill: float = 0.5
    noise: float = 0.3
    casual_noise: float = 0.8
    slope_sd: float = 0.2
    gamblers: float = 0.1
    crowd: float = 1.0


def strategies() -> list[tuple[str, str, float, str]]:
    """The fixed list of (name, kind, strength, genders). Written before the first run.

    sharpen: p' = sigmoid(strength x logit(p)) for every game.
    champ1, champ2: the team with the highest or second-highest title chance under the
    entry's own model gets p' = p + strength x (1 - p) in each of its games.
    """
    out = [("plain", "sharpen", 1.0, "")]
    for g in ("M", "W", "MW"):
        out += [(f"sharpen {a} {g}", "sharpen", a, g) for a in (1.1, 1.25, 1.5, 2.0)]
        out += [(f"champ1 {s} {g}", "champ1", s, g) for s in (0.25, 0.5, 1.0)]
        out += [(f"champ2 1.0 {g}", "champ2", 1.0, g)]
    return out


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def bracket_slots(seeds: dict[str, int]) -> np.ndarray:
    """Map the seeds of one season ({"W01": team, "X16a": team}) to 64 bracket slots.

    Neighbours meet in round 1. Region W meets X, and Y meets Z, in the semifinals.
    """
    out = []
    for r in REGIONS:
        for s in SEED_ORDER:
            key = f"{r}{s:02d}"
            out.append(
                (seeds[key], seeds[key]) if key in seeds else (seeds[key + "a"], seeds[key + "b"])
            )
    return np.array(out)


def play(slots: np.ndarray, p: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Play one tournament. Return (winners, losers) of the 63 games after the First Four."""
    a, b = slots[:, 0], slots[:, 1]
    alive = np.where((a == b) | (rng.random(len(a)) < p[a, b]), a, b)
    win, lose = [], []
    while len(alive) > 1:
        a, b = alive[::2], alive[1::2]
        first = rng.random(len(a)) < p[a, b]
        alive = np.where(first, a, b)
        win.append(alive)
        lose.append(np.where(first, b, a))
    return np.concatenate(win), np.concatenate(lose)


def title_chances(slots: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Return the exact chance of each team to win the tournament under the matrix p."""
    n = len(p)
    blocks = []
    for a, b in slots:
        r = np.zeros(n)
        r[a] += 1.0 if a == b else p[a, b]
        if a != b:
            r[b] += p[b, a]
        blocks.append(r)
    while len(blocks) > 1:
        blocks = [x * (p @ y) + y * (p @ x) for x, y in zip(blocks[::2], blocks[1::2], strict=True)]
    return blocks[0]


def boost(p: np.ndarray, team: int, s: float) -> np.ndarray:
    """Move the win chance of `team` toward 1 by the share s in each game. Keep symmetry."""
    q = p.copy()
    q[team] = p[team] + s * (1 - p[team])
    q[:, team] = 1 - q[team]
    q[team, team] = 0.5
    return q


def apply_strategy(p: np.ndarray, titles: np.ndarray, kind: str, strength: float) -> np.ndarray:
    if kind == "sharpen":
        return p if strength == 1.0 else sharpen(p, strength)
    order = np.argsort(-titles)
    return boost(p, int(order[{"champ1": 0, "champ2": 1}[kind]]), strength)


def entry_matrices(brackets: dict[str, Bracket]) -> dict[str, np.ndarray]:
    """Return, per gender, an array strategies x teams x teams of win chances."""
    out = {}
    for g, b in brackets.items():
        p = sigmoid(b.logits[0])
        titles = title_chances(b.slots, p)
        out[g] = np.stack(
            [apply_strategy(p, titles, k, s) if g in gs else p for _, k, s, gs in strategies()]
        )
    return out


def draw_truth(b: Bracket, t: Truth, rng) -> np.ndarray:
    """Draw the true log-odds matrix of one world.

    The strength error alone would make every model too sharp on average. The factor
    sqrt(1 + pi/8 x 2 tau^2) removes most of that effect, so `slope` keeps its meaning.
    """
    w = rng.uniform(0, t.other)
    base = (1 - w) * b.logits[0] + w * b.logits[rng.integers(1, 3)]
    c = t.slope * np.exp(rng.normal(0, t.slope_sd)) * np.sqrt(1 + np.pi / 4 * t.tau**2)
    e = rng.normal(0, t.tau, len(base))
    return np.clip(c * base + e[:, None] - e[None, :], -7, 7)


def field_scores(brackets, truths, games, titles, f: Field, n: int, rng):
    """Return (Brier score, gambler flag) of n field entries on the played games.

    log-odds of an entry = sharpness x ((1 - k) x own model mix + k x truth + private error).
    """
    serious = rng.random(n) < f.serious
    k = np.where(serious, rng.uniform(0, f.skill, n), 0.0).astype(np.float32)[:, None]
    mix = rng.exponential(size=(n, len(MODEL_NAMES)))
    mix[:, 3] *= np.where(serious, 0.0, 3.0)
    mix = (mix / mix.sum(1, keepdims=True)).astype(np.float32)
    # Entries differ in how noisy they are. The mean of the uniform factor is 1.
    sd = np.where(serious, f.noise, f.casual_noise) * rng.uniform(0, 2, n)
    sharp = np.exp(rng.normal(0, f.slope_sd, n)).astype(np.float32)[:, None]
    gambler = rng.random(n) < f.gamblers
    which = rng.integers(0, 3, n)  # 0 = men, 1 = women, 2 = both
    total, count = np.zeros(n), 0
    for gi, g in enumerate(GENDERS):
        win, lose = games[g]
        own = mix @ brackets[g].logits[:, win, lose].astype(np.float32)
        v = (
            rng.standard_normal((n, len(truths[g])), dtype=np.float32)
            * sd.astype(np.float32)[:, None]
        )
        x = (1 - k) * own + k * truths[g][win, lose].astype(np.float32) + v[:, win] - v[:, lose]
        miss = 1 / (1 + np.exp(np.clip(sharp * x, -30, 30)))  # 1 - p(winner)
        idx = np.flatnonzero(gambler & ((which == gi) | (which == 2)))
        popular = titles[g] ** f.crowd
        pick = rng.choice(len(popular), size=len(idx), p=popular / popular.sum())[:, None]
        m = miss[idx]
        m[pick == win[None]] = 0.0
        m[pick == lose[None]] = 1.0
        miss[idx] = m
        total += (miss**2).sum(1)
        count += len(win)
    return total / count, gambler


def field_titles(brackets: dict[str, Bracket]) -> dict[str, np.ndarray]:
    out = {}
    for g, b in brackets.items():
        t = title_chances(b.slots, sigmoid(b.logits[:3].mean(0)))
        out[g] = t / t.sum()
    return out


def simulate(brackets, truth: Truth, field: Field, n_sims: int, seed, n_field=N_FIELD) -> dict:
    """Simulate n_sims worlds on one season's brackets.

    Return arrays with one row per world: `score` and `rank` (per strategy), `field` (the
    sorted field scores at the ranks of `target_ranks`), and `gamblers` (their share of
    the field's top 10).
    """
    rng = np.random.default_rng(seed)
    mats, titles = entry_matrices(brackets), field_titles(brackets)
    ranks = target_ranks(n_field)
    out = {"score": [], "rank": [], "field": [], "gamblers": []}
    for _ in range(n_sims):
        truths = {g: draw_truth(b, truth, rng) for g, b in brackets.items()}
        games = {g: play(b.slots, sigmoid(truths[g]), rng) for g, b in brackets.items()}
        miss = np.concatenate([1 - mats[g][:, games[g][0], games[g][1]] for g in GENDERS], axis=1)
        score = (miss**2).mean(1)
        fs, gambler = field_scores(brackets, truths, games, titles, field, n_field, rng)
        order = np.argsort(fs)
        fs = fs[order]
        out["score"].append(score)
        out["rank"].append(1 + np.searchsorted(fs, score))
        out["field"].append(fs[ranks - 1])
        out["gamblers"].append(gambler[order[:10]].mean())
    return {k: np.array(v) for k, v in out.items()}


# Calibration to the real leaderboards.


def target_ranks(n: int) -> np.ndarray:
    """Ranks 1, 5, 10, then the top 1%, 10%, 25%, 50% and 75%."""
    return np.array([1, 5, 10] + [max(1, round(q * n)) for q in (0.01, 0.1, 0.25, 0.5, 0.75)])


TARGET_LABELS = ("1st", "5th", "10th", "top 1%", "top 10%", "top 25%", "median", "75%")


def load_leaderboards(slugs: dict, root: Path = REPO_ROOT / "data" / "leaderboards") -> dict:
    """Read only the Score column. The result holds no team name and no user name."""
    out = {}
    for s, slug in slugs.items():
        for f in sorted((root / slug).glob("*.csv")):
            out[s] = np.sort(pd.read_csv(f, usecols=["Score"]).Score.dropna().to_numpy())
    return out


def season_brackets(
    cfg: CompetitionConfig, raws: dict[str, RawData], factory, seasons
) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
    """Return {(gender, season): (slots, logits)} for one model.

    The fit for season S uses only backtest seasons before S. The features of S come from
    the pre-cutoff snapshot.
    """
    out = {}
    cut, rank_cut = cfg.selection_sunday_cutoff, cfg.first_tournament_daynum
    for gender, raw in raws.items():
        fac = gender_factory(factory, gender)
        builders = fac().builders
        data = pd.concat(
            [season_games(raw, s, cut, builders, rank_cut) for s in cfg.backtest_seasons()],
            ignore_index=True,
        )
        cols = [c for c in data.columns if c not in NON_FEATURES]
        for s in seasons:
            model = fit_model(fac, train_rows(data, s), cols)
            snap = make_snapshot(raw, s, cut, rank_cut)
            sd = snap.seeds.sort_values("TeamID")
            teams = sd.TeamID.to_numpy()
            i, j = np.triu_indices(len(teams), 1)
            x = pair_features(build_team_features(snap, builders), teams[i], teams[j])
            lg = np.zeros((len(teams), len(teams)))
            lg[i, j] = _logit(model.predict(x[cols]))
            lg[j, i] = -lg[i, j]
            slots = bracket_slots({k: n for n, k in enumerate(sd.Seed)})
            out[gender, s] = (slots, lg)
    return out


def _model_brackets(name: str, cfg, raws, seasons):
    from mmlm.models import MODELS

    return season_brackets(cfg, raws, MODELS[name], seasons)


def load_brackets(cfg, raws, seasons, pool) -> dict[int, dict[str, Bracket]]:
    parts = list(
        pool.map(partial(_model_brackets, cfg=cfg, raws=raws, seasons=seasons), MODEL_NAMES)
    )
    return {
        s: {g: Bracket(parts[0][g, s][0], np.stack([p[g, s][1] for p in parts])) for g in GENDERS}
        for s in seasons
    }


def real_entry_scores(brackets, raws, seasons) -> dict[int, float]:
    """Brier score of the plain entry on the real games, without the First Four."""
    from mmlm.harness import play_in_mask

    out = {}
    for s in seasons:
        sq = []
        for g in GENDERS:
            raw = raws[g]
            t = raw.tourney[raw.tourney.Season == s]
            t = t[~play_in_mask(raw.seeds, t)]
            teams = np.sort(raw.seeds[raw.seeds.Season == s].TeamID.to_numpy())
            w, lo = np.searchsorted(teams, t.WTeamID), np.searchsorted(teams, t.LTeamID)
            sq.append(sigmoid(brackets[s][g].logits[0][lo, w]) ** 2)
        if len(sq[0]):
            out[s] = float(np.concatenate(sq).mean())
    return out


def field_stats(field: np.ndarray, entry: np.ndarray, top: np.ndarray) -> np.ndarray:
    """Level-free statistics of a leaderboard: gaps to the top-10% cut, the entry's gap to
    that cut, and the raw level of the cut."""
    cut = field[:, [4]]
    return np.column_stack([np.delete(field - cut, 4, axis=1), entry - cut[:, 0], cut, top])


STAT_LABELS = tuple(f"{x} - cut" for x in TARGET_LABELS if x != "top 10%") + (
    "entry - cut",
    "top-10% cut",
    "gamblers in top 10",
)


def _sim_stats(job) -> np.ndarray:
    brackets, truth, field, n_sims, seed, n_field = job
    r = simulate(brackets, truth, field, n_sims, seed, n_field)
    return field_stats(r["field"], r["score"][:, 0], r["gamblers"])


def real_stats(boards: dict, entry: dict[int, float]) -> dict[int, np.ndarray]:
    """The same statistics for the real leaderboards. The gambler share is not known (NaN)."""
    return {
        s: field_stats(b[target_ranks(len(b)) - 1][None], np.array([entry[s]]), np.array([np.nan]))[
            0
        ]
        for s, b in boards.items()
    }


# The wiki lists forced picks or sharpening in 3 of 8 (2023), 6 of 8 (2025) and 3 of 5
# (2026) top entries. Most are unverified, so the target is wide.
GAMBLER_TARGET = (0.5, 0.2)


def field_loss(sims: dict[int, np.ndarray], real: dict[int, np.ndarray]) -> float:
    """Gaussian negative log likelihood of the real statistics under the simulated ones.

    The median and the 75% point are left out. They depend on the share of untouched
    sample files, which differs by year and does not affect the ranks near the top.
    """
    loss = 0.0
    use = [i for i, lab in enumerate(STAT_LABELS[:-1]) if lab not in ("median - cut", "75% - cut")]
    for s, x in sims.items():
        mu, sd = x[:, use].mean(0), x[:, use].std(0) + 2e-4
        z = (real[s][use] - mu) / sd
        loss += float(np.sum(z**2 / 2 + np.log(sd)))
        loss += ((x[:, -1].mean() - GAMBLER_TARGET[0]) / GAMBLER_TARGET[1]) ** 2 / 2
    return loss


def fit_field(
    brackets, boards, real, truth: Truth, pool, n_points=360, n_sims=80, seed=0, max_skill=1.0
):
    """Random search for the Field with the lowest `field_loss`. Return a sorted frame."""
    rng = np.random.default_rng(seed)
    fields = [
        Field(
            serious=rng.uniform(0.1, 0.95),
            skill=rng.uniform(0, max_skill),
            noise=rng.uniform(0.02, 0.6),
            casual_noise=rng.uniform(0.2, 1.5),
            slope_sd=rng.uniform(0.02, 0.6),
            gamblers=rng.uniform(0, 0.4),
        )
        for _ in range(n_points)
    ]
    jobs = [
        (brackets[s], truth, f, n_sims, (seed, s), len(boards[s])) for f in fields for s in boards
    ]
    stats = list(pool.map(_sim_stats, jobs, chunksize=3))
    k = len(boards)
    rows = [
        {"loss": field_loss(dict(zip(boards, stats[i * k : i * k + k], strict=True)), real)}
        | vars(f)
        for i, f in enumerate(fields)
    ]
    return pd.DataFrame(rows).sort_values("loss", ignore_index=True)


def fit_table(sims: dict[int, np.ndarray], real: dict[int, np.ndarray]) -> pd.DataFrame:
    """Real value, simulated mean and 5-95% range of each statistic per real season."""
    rows = []
    for s, x in sims.items():
        lo, hi = np.percentile(x, [5, 95], axis=0)
        for i, lab in enumerate(STAT_LABELS):
            rows.append((s, lab, real[s][i], x[:, i].mean(), lo[i], hi[i]))
    return pd.DataFrame(rows, columns=["season", "stat", "real", "sim", "p05", "p95"])


# Results.


def summarize_ranks(score: np.ndarray, rank: np.ndarray, n_field=N_FIELD) -> pd.DataFrame:
    """One row per strategy: the chance of each finish, the change from plain, and the cost.

    Each `_se` column is the Monte Carlo standard error. The changes are paired by world.
    """
    n = len(rank)
    cols = {f"top{k}": rank <= k for k in TOPS} | {"top10pct": rank <= n_field // 10}
    out = {"strategy": [s[0] for s in strategies()]}
    for c, hit in cols.items():
        d = hit.astype(float) - hit[:, [0]]
        out |= {c: hit.mean(0), f"{c}_se": hit.std(0) / n**0.5}
        out |= {f"d_{c}": d.mean(0), f"d_{c}_se": d.std(0) / n**0.5}
    d = score - score[:, [0]]
    out |= {"brier": score.mean(0), "cost": d.mean(0), "cost_se": d.std(0) / n**0.5}
    return pd.DataFrame(out)


def split_choice(rank: np.ndarray, k: int) -> tuple[int, np.ndarray]:
    """Choose the best strategy for a top-k finish on the even worlds.

    Return its index and the mask of the odd worlds, which give an unbiased estimate.
    """
    odd = np.arange(len(rank)) % 2 == 1
    return int((rank[~odd] <= k).mean(0).argmax()), odd


def scenarios(t: Truth, f: Field, no_skill: Field) -> dict[str, tuple[Truth, Field]]:
    """One change at a time from the default. `no_skill` is a second fit with skill = 0."""
    return {
        "truth: tau 0": (replace(t, tau=0.0), f),
        "truth: tau 0.6": (replace(t, tau=0.6), f),
        "truth: entry model only": (replace(t, other=0.0), f),
        "truth: entry model only, tau 0, slope_sd 0": (Truth(0.0, 0.0, 1.0, 0.0), f),
        "truth: slope 0.9": (replace(t, slope=0.9), f),
        "truth: slope 1.1": (replace(t, slope=1.1), f),
        "truth: slope_sd 0.1": (replace(t, slope_sd=0.1), f),
        "field: no gamblers": (t, replace(f, gamblers=0.0)),
        "field: gamblers x2": (t, replace(f, gamblers=min(1.0, 2 * f.gamblers))),
        "field: gamblers crowd on favourites": (t, replace(f, crowd=2.0)),
        "field: skill halved": (t, replace(f, skill=f.skill / 2)),
        "field: skill 0, refit": (t, no_skill),
    }


def _sim_ranks(job):
    r = simulate(*job)
    return r["score"], r["rank"]


def run_scenario(brackets, truth, field, n_sims, seed, pool, chunk=250):
    """Simulate about n_sims worlds, split evenly over the seasons."""
    per = max(1, round(n_sims / len(brackets) / chunk))
    jobs = [(b, truth, field, chunk, (seed, s, i)) for s, b in brackets.items() for i in range(per)]
    parts = list(pool.map(_sim_ranks, jobs))
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def make_pool() -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2))


# The columns of the printed tables.
SHOW = ["strategy"] + [
    c for k in ("top1", "top5", "top10", "top10pct") for c in (k, f"{k}_se", f"d_{k}", f"d_{k}_se")
]


def run(cfg: CompetitionConfig, raws: dict[str, RawData], n_sims: int) -> None:
    """Fit the field, simulate the default and the scenarios, and print every table."""
    from mmlm.upload import SCORES_CSV

    # The last 6 brackets: each fold then has at least 5 training seasons.
    seasons = [*cfg.backtest_seasons(), cfg.year][-6:]
    boards = load_leaderboards(cfg.brier_leaderboards)
    truth = Truth()
    with make_pool() as pool:
        brackets = load_brackets(cfg, raws, seasons, pool)
        entry = real_entry_scores(brackets, raws, seasons)
        kaggle = pd.read_csv(SCORES_CSV)
        kaggle = kaggle[(kaggle.competition == cfg.kaggle_slug) & (kaggle.model == ENTRY)]
        if len(kaggle):
            entry[cfg.year] = float(kaggle.private_score.iloc[0])
        boards = {s: b for s, b in boards.items() if s in entry}
        real = real_stats(boards, entry)
        fields = {}
        for label, max_skill in (("default", 1.0), ("no skill", 0.0)):
            fit = fit_field(brackets, boards, real, truth, pool, max_skill=max_skill)
            # The mean of the 10 best points is less noisy than the best point.
            fields[label] = f = Field(**fit.drop(columns=["loss", "crowd"]).head(10).mean())
            print(f"\nField fit, {label}:\n{fit.head(10).round(3).to_string()}\n{f}")
            jobs = [(brackets[s], truth, f, 1000, (9, s), len(boards[s])) for s in boards]
            sims = dict(zip(boards, pool.map(_sim_stats, jobs), strict=True))
            print(f"Loss {field_loss(sims, real):.1f}")
            print(fit_table(sims, real).round(4).to_string(index=False))

        score, rank = run_scenario(brackets, truth, fields["default"], n_sims, 1, pool)
        print(f"\nEntry: real Brier {entry}, simulated {score[:, 0].mean():.4f}")
        table = summarize_ranks(score, rank)
        print(f"\nDefault, {len(rank)} worlds\n{(table[SHOW[1:]] * 100).round(3).to_string()}")
        print(table[["strategy", "brier", "cost", "cost_se"]].round(5).to_string())
        for k in (*TOPS, N_FIELD // 10):
            best, odd = split_choice(rank, k)
            row = summarize_ranks(score[odd], rank[odd]).iloc[best]
            c = f"top{k}" if k in TOPS else "top10pct"
            print(
                f"Best for {c} on the even worlds: {row.strategy}. Odd worlds: "
                f"{row[c]:.4%} (se {row[f'{c}_se']:.4%}), change {row[f'd_{c}']:+.4%} "
                f"(se {row[f'd_{c}_se']:.4%}), cost {row.cost:+.5f} (se {row.cost_se:.5f})"
            )
        chosen = split_choice(rank, 10)[0]
        print(f"\nScenarios. Columns `chosen` use {table.strategy[chosen]}, top-10 chance in %.")
        rows = []
        for name, (t, f) in scenarios(truth, fields["default"], fields["no skill"]).items():
            sc, rk = run_scenario(brackets, t, f, n_sims // 4, 2, pool)
            x = summarize_ranks(sc, rk)
            best = x.iloc[split_choice(rk, 10)[0]]
            odd = summarize_ranks(sc[1::2], rk[1::2]).set_index("strategy").loc[best.strategy]
            a, b = x.iloc[0], x.iloc[chosen]
            rows.append(
                {
                    "scenario": name,
                    "plain": 100 * a.top10,
                    "plain_se": 100 * a.top10_se,
                    "chosen": 100 * b.top10,
                    "chosen_se": 100 * b.top10_se,
                    "cost": b.cost,
                    "plain_top10pct": 100 * a.top10pct,
                    "chosen_top10pct": 100 * b.top10pct,
                    "best": best.strategy,
                    "best_odd": 100 * odd.top10,
                    "best_odd_se": 100 * odd.top10_se,
                    "best_cost": odd.cost,
                }
            )
        print(pd.DataFrame(rows).round(4).to_string(index=False))
