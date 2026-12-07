"""Command line entry point: `uv run mmlm <command> --year <year>`."""

from __future__ import annotations

import argparse
import sys
import zipfile
from functools import partial
from pathlib import Path

import pandas as pd

from mmlm.config import load_config
from mmlm.data import load_raw


def cmd_download(cfg) -> int:
    # Import here, because the kaggle package reads the API token on import.
    from kaggle.api.kaggle_api_extended import KaggleApi

    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    try:
        api.competition_download_files(cfg.kaggle_slug, path=str(cfg.raw_dir), quiet=False)
    except Exception as exc:
        if "403" in str(exc):
            print(
                "Kaggle refused the download (403). Accept the competition rules at "
                f"https://www.kaggle.com/competitions/{cfg.kaggle_slug}/rules. Then run again.",
                file=sys.stderr,
            )
            return 2
        raise
    for z in cfg.raw_dir.glob("*.zip"):
        with zipfile.ZipFile(z) as f:
            f.extractall(cfg.raw_dir)
    print(f"The data is in {cfg.raw_dir}.")
    return 0


def main(argv: list[str] | None = None) -> int:
    from mmlm.harness import (
        ALL_GAMES,
        FORWARD,
        LOSO,
        NO_FIRST_FOUR,
        backtest,
        log_result,
        paired_bootstrap,
        summarize,
        unscored_lines,
    )
    from mmlm.models import MODELS
    from mmlm.submission import validate, write_submission

    p = argparse.ArgumentParser(prog="mmlm")
    p.add_argument(
        "command", choices=["download", "backtest", "submit", "validate", "upload", "style"]
    )
    p.add_argument("--year", type=int, default=None, help="Config year. Default: latest.")
    p.add_argument("--model", default="baseline", choices=sorted(MODELS))
    p.add_argument("--no-log", action="store_true", help="Do not append to results.csv.")
    p.add_argument(
        "--leave-one-season-out",
        action="store_true",
        help="Backtest only. Also train on seasons after the scored season. Default: forward-only.",
    )
    p.add_argument(
        "--holdout-season",
        type=int,
        default=None,
        help="Backtest only. Score only this season. Train on the backtest seasons before it.",
    )
    p.add_argument(
        "--last-season",
        type=int,
        default=None,
        help="Backtest only. Leave out every backtest season after this one.",
    )
    p.add_argument(
        "--gender",
        choices=["M", "W"],
        default=None,
        help="Backtest only. Score one gender. Default: every gender in the config.",
    )
    p.add_argument(
        "--compare",
        default=None,
        choices=sorted(MODELS),
        help="Backtest only. Also run this model on the same games, and print the paired "
        "difference. The log gets one row per model.",
    )
    p.add_argument(
        "--exclude-first-four",
        action="store_true",
        help="Backtest only. Leave First Four (play-in) games out of the score.",
    )
    p.add_argument(
        "--other",
        default="winner2026_model",
        choices=sorted(MODELS),
        help="Style only. The second model to compare with --model, season by season.",
    )
    p.add_argument("--file", type=Path, help="Submission file for validate and upload.")
    p.add_argument("--message", default=None, help="Upload only. The Kaggle submission message.")
    a = p.parse_args(argv)
    cfg = load_config(a.year)

    if a.command == "download":
        return cmd_download(cfg)
    if a.command == "validate":
        if a.file is None:
            p.error("validate needs --file.")
        sample = pd.read_csv(cfg.raw_dir / cfg.submission["sample_file"])
        errors = validate(cfg, pd.read_csv(a.file), sample)
        print("\n".join(errors) or "The submission is valid.")
        return 1 if errors else 0

    if a.command == "upload":
        if a.file is None or not a.message:
            p.error("upload needs --file and --message.")
        from mmlm.upload import UploadRefused, upload

        try:
            row = upload(cfg, a.file, a.message)
        except UploadRefused as exc:
            print(f"Upload refused: {exc}", file=sys.stderr)
            return 2
        print(
            f"Kaggle scored {row['file']}: public {row['public_score']}, "
            f"private {row['private_score']}. The row is in experiments/kaggle_scores.csv."
        )
        return 0

    raws = {g: load_raw(cfg, g) for g in cfg.genders}
    factory = MODELS[a.model]
    if a.command == "style":
        from mmlm.analysis.style import oof_predictions, season_table

        preds = {m: oof_predictions(cfg, raws, MODELS[m]) for m in (a.model, a.other)}
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(season_table(preds).round(4).to_string(index=False))
        return 0
    if a.command == "backtest":
        if a.leave_one_season_out and a.holdout_season is not None:
            p.error("Use --holdout-season or --leave-one-season-out, not both.")
        mode = LOSO if a.leave_one_season_out else FORWARD
        game_set = NO_FIRST_FOUR if a.exclude_first_four else ALL_GAMES
        if a.last_season is not None and a.holdout_season is not None:
            p.error("Use --holdout-season or --last-season, not both.")
        if a.gender:
            raws = {a.gender: raws[a.gender]}
        run = partial(
            backtest,
            cfg,
            raws,
            mode=mode,
            holdout_season=a.holdout_season,
            game_set=game_set,
            last_season=a.last_season,
        )
        result = run(model_factory=factory)
        for g, d in result["scores"].items():
            for s, v in d.items():
                print(f"{g} {s}: {v:.5f}")
        for line in unscored_lines(result):
            print(line)
        print(summarize(result))
        if not a.no_log:
            log_result(cfg, result)
        if a.compare:
            other = run(model_factory=MODELS[a.compare])
            print(a.compare, summarize(other))
            if not a.no_log:
                log_result(cfg, other)
            for g, pred in result["preds"].items():
                print(g, f"{a.model} minus {a.compare}", paired_bootstrap(pred, other["preds"][g]))
        return 0
    out = Path("submissions") / str(cfg.year) / f"{a.model}.csv"
    write_submission(cfg, raws, factory, out)
    print(f"Wrote {out}. This command does not upload to Kaggle.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
