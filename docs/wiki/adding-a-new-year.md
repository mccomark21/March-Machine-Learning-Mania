# Adding a new year

These steps were written on 2026-12-02 against
`mccomark21/March-Machine-Learning-Mania@224dd5e`. Check them against the code at a later commit.

1. Copy `competitions/2026/` to `competitions/<year>/`.
2. In the new `config.yaml`, set `year`, `kaggle_slug`, and `url`.
3. Set `backtest.last_season` to `<year> - 1`. Add a season to `skip_seasons` if it had no tournament.
4. Read the new competition's data page. Update the data file names, the sample submission
   file name, the submission ID format, and the metric if they changed.
5. Confirm the Selection Sunday DayNum on the data page. Update `selection_sunday_cutoff`
   if it changed. Record the source in `docs/wiki/decisions/no-leak-policy.md`.
6. Accept the competition rules on the Kaggle website.
7. Run `uv run python -m mmlm download --year <year>`.
8. Run `uv run python -m pytest`.
9. Run `uv run python -m mmlm backtest --year <year>`. Commit the new row in `experiments/results.csv`.
10. Run `uv run python -m mmlm submit --year <year>`. Ask the user before an upload to Kaggle.

The commands use the latest year folder when `--year` is absent.
