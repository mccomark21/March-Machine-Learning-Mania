# combo_v3: nested blend of combo_v1 and winner2026_model (2026-12-02)

All claims on this page are true at `bcd3064` (2026-12-02). The backtest rows are in
`experiments/results.csv`, logged at `bcd3064`.

## Result in one line

combo_v3 does not beat combo_v1. Mean Brier 0.16602 against 0.16563 on all games. The
2016 fold, where the weight is a fixed 0.5, causes most of the loss.

## Question

The 2026 private scores rank `winner2026_model` above `combo_v1`, but the 2016–2025
backtest ranks them in the opposite order. See [target 2026](../target-2026.md), section
"the winner's model without manual moves". The two styles win in different seasons, so a
blend may reduce risk. No 2026 score was used for any choice on this page.

## Code

- `BlendModel` (`src/mmlm/models.py`) has a new field `spaces`. `prob` mixes
  probabilities: w * p0 + (1 - w) * p1. `logit` mixes log-odds with the same weights, then
  maps the result back to a probability. With more than one space, the nested fit chooses
  the (space, w) pair with the lowest out-of-fold Brier score. Ties go to the earlier space
  and the smaller w.
- `BlendModel` now passes the season labels to a component that has `uses_season`. No
  earlier blend has such a component, so no earlier model changes.
- `combo_v3_variant` builds one `BlendModel` per gender. Component 0 is the combo_v1 model
  of that gender (men: `blend_sym_margin_ratings`, women: `womens_margin_cal`). Component 1
  is the `WinnerXGB` model of that gender.
- Registered models: `combo_v3` (spaces prob and logit, chosen per fold), `combo_v3_prob`,
  and `combo_v3_logit`.
- Tests: `tests/test_combo_v3.py`.

## How the weights were chosen

The weight comes from the nested forward selection of `BlendModel`. For scored season S,
both components train on the seasons before t and predict t, for each training season
t < S after the first. The (space, w) pair on the grid w = 0, 0.05, ..., 1 with the lowest
Brier score over these predictions wins. No row of S or later reaches the choice. The 2016
fold has one training season, so w is the default 0.5 and the space is the first one.
This rule was fixed before any run.

## Variants tried

Three registered models. Each ran once with all games and once without the First Four.
That is 6 logged runs. No setting changed after a run.

## Result

Forward-only backtest, seasons 2016 to 2025 without 2020.

| Model | Game set | Mean | Men | Women |
| --- | --- | --- | --- | --- |
| `combo_v1` (`f9d01a2`) | all | **0.16563** | **0.18856** | **0.14269** |
| `winner2026_model` (`63707ed`) | all | 0.17450 | 0.19771 | 0.15128 |
| `combo_v3` | all | 0.16602 | 0.18871 | 0.14334 |
| `combo_v3_prob` | all | 0.16609 | 0.18886 | 0.14331 |
| `combo_v3_logit` | all | 0.16644 | 0.18958 | 0.14330 |
| `combo_v1` (`f9d01a2`) | no_first_four | **0.16273** | 0.18625 | **0.13921** |
| `combo_v3` | no_first_four | 0.16304 | **0.18615** | 0.13992 |
| `combo_v3_prob` | no_first_four | 0.16308 | 0.18626 | 0.13990 |
| `combo_v3_logit` | no_first_four | 0.16351 | 0.18717 | 0.13985 |

Change of `combo_v3` against `combo_v1` per season, all games (negative is better):

| Season | 2016 | 2017 | 2018 | 2019 | 2021 | 2022 | 2023 | 2024 | 2025 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Men | +0.0043 | -0.0003 | +0.0010 | +0.0002 | -0.0009 | -0.0001 | -0.0010 | -0.0008 | -0.0013 |
| Women | +0.0048 | -0.0022 | +0.0025 | +0.0019 | -0.0009 | +0.0006 | -0.0006 | +0.0003 | -0.0006 |

- The 2016 fold costs about 0.0045 per gender. There, w is 0.5 because no out-of-fold
  season exists.
- Without 2016, the mean change is -0.00013. This is a post-hoc observation. It does not
  count as a result, because the 2016 rule was part of the model.
- The men's blend helps in each fold from 2021 to 2025. The women's blend is mixed.

## Weight path

The weight is w for combo_v1. A diagnostic script, not committed, wrapped the model factory
in `mmlm.harness.backtest` and read `space_` and `weight_` after each fold. The paths are
the same for both game sets, because training uses all games.

| Model | Gender | 2016 | 2017 | 2018 | 2019 | 2021 | 2022 | 2023 | 2024 | 2025 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `combo_v3` | M | prob 0.50 | logit 0.95 | logit 0.95 | logit 0.95 | logit 0.95 | logit 0.95 | logit 0.95 | prob 0.85 | prob 0.80 |
| `combo_v3` | W | prob 0.50 | logit 0.90 | logit 0.70 | logit 0.80 | prob 0.85 | prob 0.80 | prob 0.85 | prob 0.85 | prob 0.85 |
| `combo_v3_prob` | M | 0.50 | 0.85 | 0.85 | 1.00 | 1.00 | 0.90 | 0.90 | 0.85 | 0.80 |
| `combo_v3_prob` | W | 0.50 | 0.95 | 0.70 | 0.80 | 0.85 | 0.80 | 0.85 | 0.85 | 0.85 |
| `combo_v3_logit` | M | 0.50 | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 | 0.90 |
| `combo_v3_logit` | W | 0.50 | 0.90 | 0.70 | 0.80 | 0.85 | 0.85 | 0.90 | 0.90 | 0.90 |

After the first fold, the nested selection gives `winner2026_model` a weight of 0.05 to
0.30. The men's weight on it grows to 0.20 by 2025. The weight of the 2026 submission fit
was not recorded.

## Decision

Keep combo_v1 as the best model. combo_v3 does not pass the bar on the mean or for either
gender with all games. Without the First Four, its men's score (0.18615) is 0.0001 better
than combo_v1, but its mean is worse.

## Submission

`uv run python -m mmlm submit --year 2026 --model combo_v3` wrote
`submissions/2026/combo_v3.csv` (trained on seasons up to 2025). `mmlm validate` passed.
The file is not committed and not uploaded.

2026-12-02: not uploaded, because it did not beat combo_v1 on the backtest.
