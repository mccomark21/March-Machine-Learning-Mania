# winner2026_model: the 2026 winner's model without his manual moves (2026-12-02)

All claims on this page are true at `63707ed` (2026-12-02). The backtest rows are in
`experiments/results.csv`, logged at `63707ed`.

## Question

The 2026 winner, harry (harrisonhoran), scored a private Brier of 0.1097454. His notebook
adds two manual moves to a model: injury deductions and "edge sharpening". This experiment
ports only the model into the harness. It measures the model under the forward-only backtest.
See [winners 2026 research](../../research/winners-2026-top10.md).

## Source

The public notebook `harrisonhoran/harry-march-mania-2026-notebook`, pulled with the Kaggle
API `kernels_pull` on 2026-12-02 into a scratch folder outside the repo. Nobody executed it.
The notebook loads pickled fold models. Its training code is in a commented-out cell. The
port follows that cell and the feature cells.

## Code

`src/mmlm/winner2026.py`, registered as `winner2026_model` (a `GenderSplitModel`).

- Features, all pair differences: `seed_diff`, `opp_qlty_pts_won_diff`, `harry_diff`.
  Women also get `avg_blk_diff`.
- Net efficiency per game: points per 70 possessions minus points allowed per 70
  opponent possessions. Possessions = FGA - OR + TO + 0.475 x FTA. The net efficiency and
  the blocks are divided by (40 + 5 x NumOT) / 40. The season value is the 2%-trimmed mean.
- Opponent quality points per game: 6 for a seed of 4 or better, 4 for another seeded
  team, 0.25 for other teams.
- `harry` = net efficiency x (1 + MinMax(mean opponent points)) x power-conference factor
  x AP top-12 factor (men only). The fixed ranges are his: men (-0.55, 0.55), (1, 1.3),
  (1, 1.2). Women (-0.5, 0.5), (1, 1.1). Power conferences: big_ten, acc, sec, big_twelve,
  big_east, pac_twelve.
- Model: `XGBRegressor` on the 0/1 label, RMSE, 4,000 trees, learning rate 0.003, early
  stopping after 100 rounds, `max_depth=2`, `colsample_bytree=0.8`, `reg_alpha=0.1`,
  `reg_lambda=1`. Men `min_child_weight=5`, `subsample=0.7`. Women 3 and 0.8.
  Each game is used in both team orders, as in his notebook.
- Folds: one model per training season g, fit on the other training seasons, early stopping
  on g. The prediction is the mean of the fold models.
- Calibration: one isotonic regression per gender (bounds 0.001 and 0.999), fit on the
  out-of-fold predictions of the folds above, clipped to [0.01, 0.99] as in his notebook.
- The snapshot now holds the conference of each team in season S (`SeasonSnapshot.conferences`).
  `SeasonSnapshot.check` raises `LeakError` for a conference row of another season.
  `tests/test_winner2026.py` proves this.

## Deviations from his notebook

1. No injury deductions (men, 2026 only). Left out on purpose.
2. No edge sharpening (p^2.5 at p <= 0.03 or p >= 0.97). Left out on purpose.
3. Training seasons. He trained on tournaments 2003–2025, leave-one-season-out. The harness
   trains only on backtest seasons before S, from 2015. The 2016 fold has one training
   season, so its folds are 5 random groups of games.
4. Folds and calibration are inside the training seasons before S. His folds and his
   calibrator used every season, the scored season included. The out-of-fold predictions
   here are leave-one-season-out inside the training seasons. No row of S or later reaches
   them. Each fold still uses its held-out season for early stopping, as his did, so the
   calibration data can be slightly optimistic.
5. Fold models are not loaded from his pickles. They are refit, so the trees differ.
6. AP poll week 6. He read the AP poll from the external dataset
   `nishaanamin/march-madness-data`. The Kaggle file `MMasseyOrdinals.csv` holds the AP
   poll as `SystemName == "AP"` for every season from 2003 to 2026. The port uses the last
   AP rank with RankingDayNum <= 44 (about mid-December). This day is an approximation of
   "week 6". Nobody checked it against the external dataset's week numbers.
7. Secondary tournament tier left out. He gave 2 points for an opponent in the NIT or
   WBIT. The field of these events is announced after the snapshot cutoff, and the Kaggle
   file `MSecondaryTourneyTeams.csv` ends at 2025. He typed the 2026 lists by hand. Here
   these opponents give 0.25, like other unseeded teams.
8. The MinMax of mean opponent points is fit over the teams of season S. He fit it over
   all team-seasons of a gender, 2003–2026, which uses later seasons. The power-conference
   and AP factors are 0/1 flags, so their MinMax gives the same values as his.
9. `opp_qlty_pts_won`. His code sums the opponent points over all games, not only wins,
   despite the column name. The port follows the code. The research page describes it as
   "over wins only". That description does not match the code.
10. No final symmetrization. Like his notebook, the model predicts in the order lower
    TeamID versus higher TeamID only.

## Result

Forward-only backtest, seasons 2016 to 2025 without 2020.

| Model | Game set | Mean | Men | Women |
| --- | --- | --- | --- | --- |
| winner2026_model | all | 0.17450 | 0.19771 | 0.15128 |
| combo_v1 | all | 0.16563 | 0.18856 | 0.14269 |
| winner2026_model | no First Four | 0.17088 | 0.19358 | 0.14818 |
| combo_v1 | no First Four | 0.16273 | 0.18625 | 0.13921 |

The port is worse than `combo_v1` by 0.0089 on all games, for men and for women. Its
backtest does not support a 2026 late submission over `combo_v1`. The chief of staff
decides uploads. This experiment did not upload.

The harness trains on 2015 and later only, and he trained on 2003 and later. Thus the
port may lose more from fewer training seasons than `combo_v1` does. This experiment did
not test that.

## Submission

`uv run python -m mmlm submit --year 2026 --model winner2026_model` wrote
`submissions/2026/winner2026_model.csv` (trained on seasons up to 2025). It passed
`mmlm validate`. The file is not committed and was not uploaded.
