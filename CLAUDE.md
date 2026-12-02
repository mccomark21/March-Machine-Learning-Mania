# March Machine Learning Mania

This repo prepares for the Kaggle March Machine Learning Mania competitions. It backtests
models under a strict no-leak rule and writes submission files.

## Run

On this machine, Windows Application Control blocks the `.exe` shims that `uv` creates.
Use `python -m` forms.

```
uv sync
uv run python -m mmlm download --year 2026   # needs accepted competition rules on Kaggle
uv run python -m mmlm backtest --year 2026   # forward-only; appends one row to experiments/results.csv
uv run python -m mmlm backtest --year 2026 --holdout-season 2026   # score 2026 only, train on earlier seasons
uv run python -m mmlm submit --year 2026     # writes submissions/<year>/<model>.csv, no upload
uv run python -m mmlm validate --year 2026 --file submissions/2026/baseline.csv
uv run python -m mmlm upload --year 2026 --file submissions/2026/baseline.csv --message "..."   # guarded, see below
uv run python -m pytest
uv run ruff check . && uv run ruff format --check .
```

With no `--year`, the commands use the latest folder in `competitions/`.

## Rules

- No leak: for season S, features use only rows with `DayNum < selection_sunday_cutoff`
  of season S, plus earlier seasons. Feature builders receive a `SeasonSnapshot`, never raw
  frames. See `docs/wiki/decisions/no-leak-policy.md`.
- Never upload a submission to Kaggle without approval. One standing exception: late
  submissions to the closed 2026 competition, from a model that passed the no-leak
  backtest. See `docs/wiki/decisions/kaggle-uploads.md`. Every other upload needs the
  user's approval.
- Never print or copy the Kaggle token at `~/.kaggle/access_token`.
- `import mmlm` sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` to 1
  if they are not set, so parallel backtests do not compete for cores. A value in the
  environment wins. XGBoost uses `n_jobs=1`.
- Follow `CODING_STANDARDS.md`.
- Prose follows Simplified Technical English, tier 2 structural rules.

## Wiki

`docs/wiki/index.md` lists every page. Wiki pages record history. Date every claim and
cite the commit at which it was true.
