# Women's-specific models

## Model (2026-12-02)

As of `6ad1348` (2026-12-02), `src/mmlm/womens.py` held the women's experiment. Each
`womens_*` model is a `GenderSplitModel`. It uses `ratings_lr_full` for the men, so the
men's scores do not change. The harness and `write_submission` call `gender_factory` to
get the model of each gender.

The women's model is `CalibratedLogistic`:

1. For each C in (0.1, 0.3, 1, 3, 10), get out-of-fold logits by 5-fold over the training rows.
2. Keep the C with the lowest out-of-fold Brier score.
3. Fit p = sigmoid(a * logit) on those out-of-fold logits, with no intercept.
4. Refit on all training rows.

The training rows are only the seasons before the scored season. The scaler does not
center, and the logistic regression has no intercept. So p(A beats B) = 1 - p(B beats A).

New feature builders (each takes a `SeasonSnapshot`):

- `recency_margin_rating`: the ridge margin rating, with game weight
  0.5 ** ((last day - day) / 30).
- `schedule_strength`: the mean margin rating of each team's opponents.

## Result (2026-12-02)

Forward-only backtest, seasons 2016 to 2025 without 2020. Code at `6ad1348`. The rows are
in `experiments/results.csv`.

| Model | Women's features | Mean | Men | Women | Mean, no FF | Women, no FF |
| --- | --- | --- | --- | --- | --- | --- |
| `ratings_lr_full` (reference) | seed, Elo, margin rating | 0.16778 | 0.19014 | 0.14542 | 0.16488 | 0.14189 |
| `womens_margin_cal` | seed, margin rating | 0.16642 | 0.19014 | 0.14269 | 0.16354 | 0.13921 |

`womens_margin_cal` improves the women's score by 0.0027 (all games) and the mean by 0.0014.

## Exploratory runs, not logged (2026-12-02)

These runs used an earlier `CalibratedLogistic` with a centering scaler and an intercept.
That form was not symmetric. They used `--no-log`, so they are not in `results.csv`.
Do not compare them with the logged rows as equals.

| Women's model | Women, all games |
| --- | --- |
| seed, margin, recency margin, adjusted efficiency, SOS, no slope | 0.14797 |
| same features, C and slope tuned | 0.14790 |
| seed, margin rating, C and slope tuned | 0.14550 |
| seed, recency margin, SOS, C and slope tuned | 0.14576 |

## Findings (2026-12-02)

- The symmetric form (no intercept, no centering) gave most of the gain. The same
  features with an intercept scored 0.14550. The symmetric form scored 0.14269.
- In the non-symmetric runs, the box-score efficiency features and SOS made the women's
  score worse by about 0.0025. The recency weight did not help.
- The C and slope tuning changed the score by less than 0.0001 in the non-symmetric runs.
- Nobody ran the symmetric form with the efficiency, recency, or SOS features. The
  registered models `womens_eff_lr`, `womens_eff_cal`, and `womens_recency_cal` have no
  logged row. The run stopped at the time limit.
