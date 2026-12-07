# Rank simulation: does a variance strategy help combo_v1? (2026-12-06)

All claims on this page are true at `53b3927` (2026-12-06), the commit of the full run.
This is analysis only, under the [two-track decision](../decisions/two-track-proposal.md).
It wrote no submission file and uploaded nothing.

## Verdict

**It does not help enough to matter.** In the default simulation, the plain
[combo_v1](combo-v1.md) entry finishes in the top 10 of 3,500 in 0.010% of worlds
(SE 0.004). The best of 24 strategies raises that to 0.51% (SE 0.04). That is about 1 top-10
finish in 200 tournaments. It costs 0.0063 in expected Brier.

The gain is real in relative terms: a plain consensus entry almost never reaches the top 10.
But the assumption about what the field knows moves the result more than the strategies do.
If the field knows nothing that our models do not know, the same strategy reaches 2.8%.

## Method

Code: `src/mmlm/analysis/rank.py`, tested in `tests/test_rank_simulation.py`.
`uv run python -m mmlm rank` fits the field and prints every table. The run took about
7 minutes on 16 cores, with other work in parallel.

1. **Brackets.** The last 6 brackets: 2021 to 2026. Each model for season S trains only on
   seasons before S and uses the pre-cutoff snapshot of S. Scores leave out the First Four,
   so each world has 126 games. Whether Kaggle scores the First Four is
   [not known](../target-2026.md#open-question-first-four-games).
2. **Truth.** Each world mixes combo_v1 with `winner2026_model` or `ratings` (the model
   `ratings_lr_full`). The weight of the other model is uniform on 0 to 1. Then each team's
   strength gets an error with SD `tau` = 0.35 in log-odds. The sharpness of each
   tournament also varies, with SD `slope_sd` = 0.3 in log slope. The value of `tau` is a
   judgment, not a fit.
3. **Field.** 3,500 entries score on the same games. A serious entry mixes the three rating
   models and knows a share of the hidden truth, uniform on 0 to `skill`. Casual entries
   add the seed-only model and more noise. Entries differ in sharpness. Gamblers force one
   champion in the men's, women's, or both brackets. They pick a team in proportion to its
   title chance.
4. **Entry.** Every strategy scores in the same worlds, so each change is paired.

### Strategies

Commit `d6cb7db` fixed the list before any strategy had a result. Each one runs for men (M),
women (W), or both (MW).

- `sharpen a`: p' = sigmoid(a × logit(p)), a = 1.1, 1.25, 1.5, 2.0.
- `champ1 s`: the title favourite under combo_v1 gets p' = p + s × (1 − p) in each of its
  games, s = 0.25, 0.5, 1.0.
- `champ2 1.0`: the same for the second favourite, at full strength.

### What the real scores decided

- No strategy was chosen by its real 2026 score. No strategy was scored on real games.
- The field fit uses the real leaderboards and the real scores of the plain entry. These
  include its 2026 Kaggle score (0.1263665).
- `slope_sd` started at 0.1. At that value the plain entry's 6 real scores varied too much
  for the simulation (mean squared z = 2.55, where 1 is expected). At 0.3 the value is 1.45.
  This change came **after** a 6,000-world trial run had shown strategy results at 0.1. The
  higher value favours sharpening. The scenario table shows the result at 0.1.

## Fit to the real leaderboards

Only 2023, 2025 and 2026 used the Brier score on played games. 2024 used a bracket metric.
Earlier years used log loss. The fit is a random search over 360 fields. The default field
is the mean of the 10 best: 31% serious, `skill` 0.67, 23% gamblers.

The table gives gaps to the top-10% cut-off of the same leaderboard. The range is the
simulated 5% to 95% range. Each simulated field has the real number of teams of that year.

| Gap to cut-off | 2023 real | 2023 sim (range) | 2025 real | 2025 sim (range) | 2026 real | 2026 sim (range) |
| --- | --- | --- | --- | --- | --- | --- |
| 1st | −0.0075 | −0.0099 (−0.0162, −0.0057) | −0.0086 | −0.0106 (−0.0167, −0.0065) | −0.0178 | −0.0117 (−0.0193, −0.0069) |
| 5th | −0.0050 | −0.0061 (−0.0092, −0.0038) | −0.0052 | −0.0068 (−0.0100, −0.0044) | −0.0101 | −0.0077 (−0.0112, −0.0050) |
| 10th | **−0.0027** | −0.0049 (−0.0079, −0.0029) | −0.0048 | −0.0056 (−0.0087, −0.0036) | −0.0083 | −0.0064 (−0.0093, −0.0044) |
| Top 1% | **−0.0027** | −0.0049 (−0.0079, −0.0029) | −0.0035 | −0.0048 (−0.0076, −0.0029) | −0.0061 | −0.0045 (−0.0070, −0.0029) |
| Top 25% | 0.0060 | 0.0058 (0.0029, 0.0099) | **0.0110** | 0.0057 (0.0029, 0.0095) | 0.0053 | 0.0053 (0.0028, 0.0086) |
| Median | 0.0177 | 0.0239 (0.0160, 0.0332) | **0.0419** | 0.0233 (0.0160, 0.0323) | 0.0159 | 0.0218 (0.0151, 0.0302) |
| Plain combo_v1 | 0.0107 | 0.0072 (0.0005, 0.0153) | 0.0064 | 0.0070 (0.0003, 0.0152) | **−0.0012** | 0.0061 (0.0002, 0.0132) |

Bold marks a real value outside the range.

- **Top 1%:** 10 of 12 real values are inside the range. The simulated tail is too wide for
  2023 and 2025 and too narrow for 2026. The fit is a compromise between three years. The
  2023 top 1% is rank 10, so those two rows are the same number.
- **Below the top 25%:** the fit is poor. It leaves out the median and the 75% point. The
  2025 table has many entries at 0.25, the score of a constant 0.5.
- **Score level:** the 2025 cut-off (0.1127) is below the simulated range (0.1226 to
  0.1905). The 2023 and 2026 cut-offs are inside.
- **Plain entry:** its real scores would beat 62%, 83% and 93% of the 2023, 2025 and 2026
  tables. One of three is in the top 10%. The simulation gives 4.4%, so it may be too
  pessimistic about combo_v1.
- **Gamblers:** they hold 26%, 38% and 48% of the simulated top 10. The target was 50% with
  an SD of 20%, from mostly unverified notes in
  [manual overrides](../methods/manual-overrides-and-gambling.md).

## Result: default, 60,000 worlds

Chances in %. The number in brackets is the Monte Carlo standard error. Cost is the rise in
expected Brier. The SE of each cost is 0.00004 or less.

| Strategy | Top 1 | Top 5 | Top 10 | Top 10% | Cost |
| --- | --- | --- | --- | --- | --- |
| plain | 0.000 | 0.002 (0.002) | 0.010 (0.004) | 4.44 (0.08) | 0 |
| sharpen 1.1 M | 0.000 | 0.007 (0.003) | 0.018 (0.006) | 4.76 (0.09) | 0.0002 |
| sharpen 1.25 M | 0.000 | 0.017 (0.005) | 0.058 (0.010) | 5.35 (0.09) | 0.0008 |
| sharpen 1.5 M | 0.013 (0.005) | 0.072 (0.011) | 0.180 (0.017) | 6.06 (0.10) | 0.0024 |
| sharpen 2.0 M | 0.065 (0.010) | 0.270 (0.021) | 0.498 (0.029) | 5.59 (0.09) | 0.0063 |
| champ1 0.25 M | 0.000 | 0.007 (0.003) | 0.025 (0.006) | 4.55 (0.09) | 0.0001 |
| champ1 0.5 M | 0.000 | 0.013 (0.005) | 0.063 (0.010) | 4.81 (0.09) | 0.0004 |
| champ1 1.0 M | 0.002 (0.002) | 0.042 (0.008) | 0.122 (0.014) | 4.72 (0.09) | 0.0015 |
| champ2 1.0 M | 0.012 (0.004) | 0.067 (0.011) | 0.210 (0.019) | 4.63 (0.09) | 0.0019 |
| sharpen 1.1 W | 0.000 | 0.005 (0.003) | 0.027 (0.007) | 4.84 (0.09) | 0.0003 |
| sharpen 1.25 W | 0.000 | 0.017 (0.005) | 0.063 (0.010) | 5.34 (0.09) | 0.0009 |
| sharpen 1.5 W | 0.007 (0.003) | 0.068 (0.011) | 0.182 (0.017) | 5.84 (0.10) | 0.0024 |
| sharpen 2.0 W | 0.045 (0.009) | 0.213 (0.019) | 0.393 (0.026) | 5.46 (0.09) | 0.0058 |
| champ1 0.25 W | 0.000 | 0.002 (0.002) | 0.020 (0.006) | 4.60 (0.09) | 0.0001 |
| champ1 0.5 W | 0.000 | 0.007 (0.003) | 0.050 (0.009) | 4.87 (0.09) | 0.0003 |
| champ1 1.0 W | 0.000 | 0.022 (0.006) | 0.085 (0.012) | 4.99 (0.09) | 0.0012 |
| champ2 1.0 W | 0.000 | 0.053 (0.009) | 0.193 (0.018) | 5.18 (0.09) | 0.0020 |
| sharpen 1.1 MW | 0.000 | 0.005 (0.003) | 0.022 (0.006) | 5.04 (0.09) | 0.0004 |
| sharpen 1.25 MW | 0.000 | 0.015 (0.005) | 0.078 (0.011) | 5.81 (0.10) | 0.0017 |
| sharpen 1.5 MW | 0.013 (0.005) | 0.087 (0.012) | 0.207 (0.019) | 5.76 (0.10) | 0.0048 |
| sharpen 2.0 MW | 0.053 (0.009) | 0.177 (0.017) | 0.298 (0.022) | 3.77 (0.08) | 0.0121 |
| champ1 0.25 MW | 0.000 | 0.012 (0.004) | 0.042 (0.008) | 4.76 (0.09) | 0.0002 |
| champ1 0.5 MW | 0.000 | 0.052 (0.009) | 0.135 (0.015) | 5.13 (0.09) | 0.0007 |
| champ1 1.0 MW | 0.005 (0.003) | 0.133 (0.015) | 0.318 (0.023) | 4.54 (0.09) | 0.0027 |
| champ2 1.0 MW | 0.038 (0.008) | 0.220 (0.019) | 0.387 (0.025) | 4.03 (0.08) | 0.0039 |

A value of 0.000 means no hit in 60,000 worlds. The 95% upper bound is then about 0.005%.

The best of 24 looks too good in the worlds that choose it. So the even worlds chose, and the
odd worlds gave these estimates:

| Goal | Chosen | Chance | Change from plain | Cost |
| --- | --- | --- | --- | --- |
| Top 1 | sharpen 2.0 MW | 0.047% (0.013) | +0.047 (0.013) | 0.0121 |
| Top 5 | sharpen 2.0 M | 0.283% (0.031) | +0.283 (0.031) | 0.0063 |
| Top 10 | sharpen 2.0 M | 0.513% (0.041) | +0.503 (0.041) | 0.0063 |
| Top 10% | sharpen 1.5 M | 6.17% (0.14) | +1.69 (0.14) | 0.0023 |

The simulation does not separate the best strategies for a top-1 finish.

## Sensitivity

Each row changes one thing and has 15,000 worlds. The first two number columns are top-10
chances in %. "Best" was chosen on the even worlds and measured on the odd worlds.

| Scenario | Plain | sharpen 2.0 M | Best of 24 | Plain top 10% | sharpen 2.0 M top 10% |
| --- | --- | --- | --- | --- | --- |
| Truth: `tau` 0 | 0.05 (0.02) | 1.61 (0.10) | sharpen 2.0 W: 1.56 (0.14) | 21.2 | 14.8 |
| Truth: `tau` 0.6 | 0.00 | 0.03 (0.01) | sharpen 2.0 W: 0.04 (0.02) | 0.5 | 0.8 |
| Truth: centred on combo_v1 only | 0.01 (0.01) | 0.61 (0.06) | champ2 1.0 MW: 0.48 (0.08) | 7.2 | 7.9 |
| Truth: combo_v1 exactly (`tau` 0, `slope_sd` 0) | 0.01 (0.01) | 2.10 (0.12) | champ1 1.0 MW: 3.32 (0.21) | 55.9 | 18.3 |
| Truth: slope 0.9 (more upsets) | 0.00 | 0.31 (0.05) | champ2 1.0 MW: 0.25 (0.06) | 4.5 | 4.1 |
| Truth: slope 1.1 (fewer upsets) | 0.01 (0.01) | 0.46 (0.06) | sharpen 2.0 MW: 0.48 (0.08) | 4.6 | 6.5 |
| Truth: `slope_sd` 0.1 | 0.00 | 0.32 (0.05) | champ2 1.0 MW: 0.52 (0.08) | 6.8 | 4.8 |
| Field: no gamblers | 0.03 (0.01) | 0.63 (0.06) | sharpen 2.0 M: 0.63 (0.09) | 3.9 | 5.0 |
| Field: twice the gamblers | 0.00 | 0.30 (0.04) | sharpen 2.0 W: 0.27 (0.06) | 5.8 | 6.3 |
| Field: gamblers crowd on favourites | 0.01 (0.01) | 0.45 (0.05) | sharpen 2.0 W: 0.44 (0.08) | 4.6 | 5.2 |
| Field: `skill` halved | 0.01 (0.01) | 0.72 (0.07) | champ2 1.0 MW: 0.61 (0.09) | 10.0 | 9.8 |
| Field: `skill` 0, fitted again | 0.17 (0.03) | 2.77 (0.13) | sharpen 2.0 W: 3.17 (0.20) | 37.2 | 18.5 |

## Which conclusions depend on the assumptions

Holds in every scenario:

- The plain entry reaches the top 10 in less than 0.3% of worlds.
- The best strategy reaches the top 10 in less than 4% of worlds.

Depends on the field or truth assumptions:

- **The size of the gain.** It runs from 0.03 to about 3 percentage points. `skill` and
  `tau` drive it. `skill` is the weakest assumption. A wide top 1% can come from knowledge
  or from luck, and three leaderboards do not separate the two. The `skill` 0 field fits
  somewhat worse (loss −98 vs. −106). It puts the 2023 entry score outside its range.
- **The top-10% chance.** In the default, mild sharpening raises it. If the field has no
  extra knowledge, or if combo_v1 is exact, sharpen 2.0 M cuts it by half or more.
- **Which strategy is best.** Strong sharpening and a forced second favourite change places
  between scenarios, often within the Monte Carlo error.

## Limits

- The field has no copies of public notebooks, no market data as a separate source, and no
  best-of-two entries (2023 and 2025 allowed two).
- The field fit has 6 free values and 3 leaderboards. The scenarios do not refit the field,
  except for the last row.
- `winner2026_model` is in the truth and the field because it won in 2026. That is hindsight.
- The 2027 field may be stronger. A stronger field lowers every chance on this page.
