# Coding standards

A reviewer can check each rule below against a diff. A change that breaks a rule does not merge.

## Years and config

1. Do not hard-code a competition year outside `competitions/<year>/`. Code reads the year,
   the file names, the cutoff, and the seasons from `CompetitionConfig`.
2. Tests may use years only through the config fixture or through synthetic data.
3. A new year needs only a new `competitions/<year>/config.yaml`. If it needs a code change,
   make the code read the new value from config.

## No leak

4. A feature builder takes one `SeasonSnapshot` and returns a frame indexed by `TeamID`.
5. A feature builder does not read files, does not import `mmlm.data`, and does not
   receive `RawData`.
6. Only `mmlm.snapshot`, `mmlm.harness`, and `mmlm.submission` may touch `RawData`.
7. Do not add a field to `SeasonSnapshot` without a test that proves the field holds no
   post-cutoff row and no tournament row of season S.
8. External data (for example, rankings) must carry a date or a DayNum. The snapshot must
   filter it by the cutoff before a builder sees it.

## Models and results

9. Every model goes through `mmlm.harness.backtest`. A score from another path does not count.
10. Register each model in `mmlm.models.MODELS` under a unique name.
11. Every backtest run that a change reports appends one row to `experiments/results.csv`.
    Commit that row with the change. Do not edit or delete earlier rows.
12. Run the backtest from a clean tree, so that `git_commit` has no `-dirty` suffix.
13. Notebooks are not a source of truth. Move code that matters into `src/mmlm` with a test.

## Submissions

14. Every submission file passes `mmlm.submission.validate`.
15. Only `mmlm upload` uploads to Kaggle. It refuses unless the competition slug is in
    `upload_allowlist` and `late_submission_allowed` is true in the year's config. Only a
    human decision adds these keys. Every upload appends one row to
    `experiments/kaggle_scores.csv`. Commit that row.

## Code and tests

16. `uv run ruff check .` and `uv run ruff format --check .` pass.
17. `uv run python -m pytest` passes. New features get tests.
18. Keep dependencies small. Add a package only when a model in the harness needs it.
19. Never commit `data/`, a Kaggle token, or a submission file.
20. Wiki pages date every claim and cite a commit. See `docs/wiki/index.md`.
