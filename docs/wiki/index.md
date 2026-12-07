# Wiki index

Wiki pages record history. Each claim has a date and the commit at which it was true.
Do not write "currently" about code without a date and a commit.

## Decisions

- [2027 entry](decisions/2027-entry.md): 2026-12-06, combo_v1 is the 2027 entry, the feature search stops, and the work left.
- [No-leak policy](decisions/no-leak-policy.md): the Selection Sunday cutoff and how the code enforces it.
- [Kaggle uploads](decisions/kaggle-uploads.md) â€” 2026-12-02: standing approval for 2026 late submissions, and its conditions.
- [Two tracks](decisions/two-track-proposal.md): proposed 2026-12-02, approved 2026-12-06. A strict benchmark track, and a 2027 track that allows pre-deadline market data and a variance strategy.
- [Repo layout](decisions/repo-layout.md): where the config, code, data, results, and docs go.

## How-to

- [Adding a new year](adding-a-new-year.md): the steps to add a competition year, such as 2027.

## Experiments

- [Baseline](experiments/baseline.md): the seed, Elo, and margin logistic regression model and its backtest status.
- [Player availability](experiments/player-availability.md): combo_v1 plus the share of a team's usual production that is missing before Selection Sunday, from player box scores. No measured gain: men 0.18897 vs. 0.18856, women (2017 to 2025) 0.14035 vs. 0.13896. The feature does predict late regular-season margins. 2026-12-06 (`60d677b`).
- [Rating features](experiments/ratings.md): carryover Elo, ridge margin rating, and Massey aggregate with seed in a logistic regression. Mean Brier 0.16778 vs. baseline 0.17459 (2026-12-02, `cf3d7db`), with ablation.
- [Women's-specific models](experiments/womens.md): a symmetric logistic regression with tuned C and slope for the women, `ratings_lr_full` for the men. Women 0.14269 vs. 0.14542, mean 0.16642 (2026-12-02, `6ad1348`).
- [Ratings v2](experiments/ratings-v2.md): tuned margin rating without Elo (ridge strength, cap, recency, per-possession, offense/defense, nested selection). Best mean Brier 0.16647 (men 0.18960, women 0.14334), `ratings_v2_a01_poss` (2026-12-02, `42a33c7`).
- [Margin regression plus map](experiments/margin-spline.md): XGBoost on point margin with box-score, adjusted, and Massey features, 2026-12-02. Best mean Brier 0.17138 (men 0.19224, women 0.15051).
- [Blend and combined margin model](experiments/blend.md): nested forward-only blend weights and the margin model with rating features, 2026-12-02 (`28583b5`). Best mean Brier 0.16727 (men 0.18890, women 0.14564).
- [combo_v1](experiments/combo-v1.md): per-gender routing. Men: nested blend of a symmetric ratings v2 model and the margin model. Women: `womens_margin_cal`. Mean Brier 0.16563 (men 0.18856, women 0.14269), 2026-12-02 (`f9d01a2`).
- [winner2026_model](experiments/winner2026-model.md): port of the 2026 winner's model without injury deductions or edge sharpening. Mean Brier 0.17450 (men 0.19771, women 0.15128) vs. combo_v1 0.16563, 2026-12-02 (`63707ed`).
- [Style by season](experiments/style-by-season.md): per-season Brier, upset rate, sharpness and reliability of winner2026_model vs. combo_v1 on 2016–2025. The winner model wins 4 of 18 gender-seasons. The AP flag explains the men's wins best. Sharpening combo_v1 does not help. 2026-12-02.
- [combo_v2](experiments/combo-v2.md): combo_v1 plus quality-win points, forward-only isotonic calibration, and a women's logistic + XGBoost blend, chosen by nested forward selection. No gain: mean Brier 0.16582 (men 0.18856, women 0.14307), 2026-12-02 (`1652558`).
- [combo_v3](experiments/combo-v3.md): per-gender nested blend of combo_v1 and winner2026_model, in probability or log-odds space. No gain: mean Brier 0.16602 (men 0.18871, women 0.14334), 2026-12-02 (`bcd3064`).
- [combo_v4](experiments/combo-v4.md): combo_v1 plus GLM quality, Colley, SRS, overtime scaling, nested time decay, seed averaging, and nested backward elimination, chosen by nested forward selection, with a 6-idea ablation. No gain: mean Brier 0.16631 (men 0.18886, women 0.14377), 2026-12-02 (`38a9049`).

## Targets and plans

- [Target 2026](target-2026.md): the 2026 leaderboard numbers, the rules for a fair no-leak comparison, the First Four question, the 2026 late submission scores (2026-12-02), and where the leaderboard CSVs are stored.
- [Strategy backlog](strategy-backlog.md): experiments to run against the harness, ranked by judgment. Re-ranked on 2026-12-02 after the 2026 top-10 research.

## Competition winners

Sources: the research notes [winners 2014â€“2019](../research/winners-2014-2019.md) and
[winners 2021â€“2026](../research/winners-2021-2026.md), both dated 2026-12-02.
On 2026-12-02 the note [2026 top 10](../research/winners-2026-top10.md) (`2bfbb98`) added the 2026 top-10 methods.

- [2014](winners/2014.md): Lopez and Matthews, log loss 0.52951, spread and KenPom logistic regressions.
- [2015](winners/2015.md): Zach Bradshaw. Score and method not confirmed.
- [2016](winners/2016.md): Miguel Alomar. Efficiency-based, details not found.
- [2017](winners/2017.md): Andrew Landgraf. Modeled the competitors to maximize top-5 chance.
- [2018](winners/2018.md): men's winner not found. Women's: raddar, XGBoost margin plus spline.
- [2019](winners/2019.md): men's and women's winners both used overrides on top of margin models.
- [2020](winners/2020.md): cancelled.
- [2021](winners/2021.md): Eule (men's) and Bojan Tunguz (women's). Methods not found.
- [2022](winners/2022.md): Amir Ghazi (men's, reused raddar's code) and thatdataanalyst (women's, overrides). Unverified methods.
- [2023](winners/2023.md): RustyB, Brier 0.17371, raddar's code without overrides.
- [2024](winners/2024.md): Jared Cross, bracket Brier 0.05313, champion override.
- [2025](winners/2025.md): mohammad odeh, Brier 0.10411, raddar-style XGBoost plus overrides.
- [2026](winners/2026.md): harry, Brier 0.1097454. Method not found (superseded 2026-12-02). Top-10 methods added 2026-12-02 from [2026 top 10](../research/winners-2026-top10.md): small XGBoost, isotonic calibration, and 2026 overrides.

## Methods

- [Margin regression plus spline](methods/margin-regression-plus-spline.md): raddar's XGBoost margin model with a spline map to probability.
- [Calibration](methods/calibration.md): maps from a model score to a probability.
- [Efficiency ratings](methods/efficiency-ratings.md): opponent-adjusted efficiency, KenPom, Massey ordinals, and other published ratings.
- [Elo](methods/elo.md): Elo ratings as a model or a feature.
- [External odds](methods/external-odds.md): point spreads and bookmaker odds.
- [Simple linear models](methods/simple-linear-models.md): logistic, probit, and linear regressions that won or placed.
- [Model blending and seed averaging](methods/model-blending-and-seed-averaging.md): blends of models and averages over random seeds.
- [Season-split validation](methods/season-split-validation.md): validation splits by season.
- [Women's vs. men's differences](methods/womens-vs-mens.md): predictability, overrides, and data by gender.
- [Manual overrides and gambling](methods/manual-overrides-and-gambling.md): hand-set probabilities and their record.
- [Quality-win points](methods/quality-win-points.md): 2026-12-02, the 2026 winner's opponent-quality points summed over wins.
- [Injury adjustments](methods/injury-adjustments.md): 2026-12-02, the 2026 winner's hand-entered injury deductions. An override, not adoptable.
- [Two-entry hedging](methods/two-entry-hedging.md): two final entries that differ on purpose.
- [Rank optimization](methods/rank-optimization.md): entries chosen for rank, not expected loss.
