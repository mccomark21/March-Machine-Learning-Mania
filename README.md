# March Machine Learning Mania

![Python 3.11](https://img.shields.io/badge/python-3.11-blue) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

<p align="center">
  <img src="assets/ascii/laettner-1992.svg" alt="ASCII animation: Grant Hill throws a full-court pass to Christian Laettner, who catches the ball, turns, and hits the buzzer-beater to win the 1992 East Regional Final, Duke 104, Kentucky 103. The crowd celebrates, a slow-motion replay shows the shot again, and the crowd celebrates again." width="100%">
</p>

<p align="center"><sub>Christian Laettner, 1992 East Regional Final. Run it in a terminal: <code>python assets/ascii/laettner-1992.py</code></sub></p>

This repo is a workbench for the yearly Kaggle
[March Machine Learning Mania](https://www.kaggle.com/competitions?search=march+machine+learning+mania)
competitions. One code base serves every year. Each year gets its own config folder in
`competitions/<year>/`. The code backtests models under a strict no-leak rule, logs each run,
and writes submission files that match the format of that year. Per-year targets, results,
and notes live in `competitions/<year>/` and in the wiki at [`docs/wiki/`](docs/wiki/index.md).

## What the repo contains

- **Winner history.** The wiki has one page per competition year from 2014 on. Each page
  records the winner, the score, and the method, where the sources state them.
- **Methods catalog.** The wiki describes the methods that past entries used, such as Elo,
  efficiency ratings, margin regression, calibration, blending, and manual overrides.
- **No-leak backtest harness.** The `mmlm` package builds features from data that was
  available before Selection Sunday. It scores models season by season and trains only on
  earlier seasons by default.
- **Per-year configs.** Each `competitions/<year>/config.yaml` sets the Kaggle slug, the data
  file names, the submission format, the metric, the Selection Sunday cutoff, and the
  backtest seasons.

## Quick start

### Requirements

- Python 3.11
- [uv](https://docs.astral.sh/uv/)
- A Kaggle account with an API token at `~/.kaggle/access_token`. Do not commit the token.
  The `.gitignore` file excludes `access_token` and `kaggle.json`.

### Steps

1. Install the dependencies.

   ```
   uv sync
   ```

2. Accept the competition rules for the year on the Kaggle website. Without this step, the
   download fails with HTTP 403.

3. Download the data. The files go to `data/raw/<year>/`.

   ```
   uv run python -m mmlm download --year <year>
   ```

4. Run the backtest. Each run appends one row to `experiments/results.csv`.

   ```
   uv run python -m mmlm backtest --year <year>
   ```

5. Write a submission file. The command writes `submissions/<year>/<model>.csv`. It does not
   upload the file.

   ```
   uv run python -m mmlm submit --year <year>
   ```

6. Validate the submission file against the format of that year.

   ```
   uv run python -m mmlm validate --year <year> --file submissions/<year>/baseline.csv
   ```

7. Run the tests and the linter.

   ```
   uv run python -m pytest
   uv run ruff check .
   uv run ruff format --check .
   ```

When you omit `--year`, the commands use the latest folder in `competitions/`.

### Backtest options

| Option | Effect |
| --- | --- |
| `--model NAME` | Select a model from the registry in `mmlm.models`. |
| `--holdout-season S` | Score only season S. Train on the backtest seasons before S. |
| `--leave-one-season-out` | Also train on seasons after the scored season. Do not compare these scores to a Kaggle leaderboard. |
| `--no-log` | Do not append a row to `experiments/results.csv`. |

Run `uv run python -m mmlm --help` for the full list.

### Note for Windows

Some Windows machines use Application Control to block the `.exe` shims that `uv` creates.
For this reason, every command above uses the `uv run python -m ...` form. On other systems,
`uv run mmlm ...` and `uv run pytest` also work.

### Uploads

No code in this repo uploads to Kaggle. Review each submission file, then upload it by hand.

## Repo layout

```
competitions/<year>/config.yaml   per-year config: slug, files, metric, cutoff, seasons
src/mmlm/                         package: CLI, config, data, snapshot, features, models,
                                  harness, submission
tests/                            pytest suite, including no-leak and forward-only tests
experiments/results.csv           one row per backtest run
docs/wiki/                        decisions, how-to pages, winners, methods, targets
docs/research/                    source notes for the winner pages
data/                             downloaded data (not in git)
submissions/                      generated submission files (not in git)
CODING_STANDARDS.md               rules that every change must follow
```

## The no-leak rule

For season S, a feature may use only data that was available before Selection Sunday of
season S. Complete data from earlier seasons is allowed. The config sets the cutoff as
`selection_sunday_cutoff`, a Kaggle `DayNum`.

The code enforces the rule in three places:

1. Feature builders receive a `SeasonSnapshot`, never the raw data. The snapshot raises
   `LeakError` if it holds a row from after the cutoff or a tournament row of season S.
2. The default backtest is forward-only. To score season S, the harness trains only on
   earlier seasons.
3. Tests run a full backtest with spy builders and spy models to prove both rules.

The full policy, with its sources and history, is in
[`docs/wiki/decisions/no-leak-policy.md`](docs/wiki/decisions/no-leak-policy.md).

## Adding a new year

A new year needs a new `competitions/<year>/config.yaml` and no code change. Follow the
steps in [`docs/wiki/adding-a-new-year.md`](docs/wiki/adding-a-new-year.md). The wiki also
records the leaderboard target for each year.

## How results are tracked

Each backtest run appends one row to `experiments/results.csv`. The row records the time,
the git commit, the config year, the model, the backtest mode, the mean Brier score overall
and by gender, and the score of each season. Rows are never edited or deleted. Run the
backtest from a clean tree, so that the commit column has no `-dirty` suffix.

## Documentation

- [Wiki index](docs/wiki/index.md): the list of all wiki pages.
- Competition winners: one page per year in [`docs/wiki/winners/`](docs/wiki/winners/).
- Methods: one page per method in [`docs/wiki/methods/`](docs/wiki/methods/).
- [Strategy backlog](docs/wiki/strategy-backlog.md): experiments to run against the harness.
- [Repo layout decision](docs/wiki/decisions/repo-layout.md): where each kind of file goes.

Wiki pages record history. Each claim has a date and the commit at which it was true.

## Contributing

Read [`CODING_STANDARDS.md`](CODING_STANDARDS.md) before you make a change. A change that
breaks a rule in that file does not merge.

## License

This project uses the [MIT License](LICENSE).
