# Kaggle uploads

## 2026-12-02: standing approval for 2026 late submissions

On 2026-12-02 the user gave standing approval for late submissions to the closed
`march-machine-learning-mania-2026` competition. Late submissions do not change the
leaderboard.

Conditions:

1. The model must pass the forward-only no-leak backtest. See [no-leak policy](no-leak-policy.md).
2. The model must not use manual overrides.
3. The agent reports each private score to the user.
4. Kaggle limits submissions per day. Use them on candidates, not on small tweaks.

Every upload to any other competition, including 2027, still needs the user's approval.

**Why:** On 2026-12-02 a data check found that the Kaggle 2026 data (dated 2026-03-16) holds
no 2026 tournament games. So the harness cannot score 2026 locally. A late submission is the
only exact comparison with the 2026 winner's private Brier score of 0.1097454. See
[target-2026](../target-2026.md).

## 2026-12-02: the 2026 score is a final check, not a selection tool

On 2026-12-02 the chief of staff added this rule, after the first three 2026 late
submissions (see [target-2026](../target-2026.md), as of `b0c909b`).

1. Choose models, features and settings only by the forward-only backtest (2016–2025).
2. Upload a model to 2026 only after the backtest has chosen it.
3. Never tune a setting by comparing 2026 late-submission scores.
4. Experiment agents do not upload. The chief of staff decides each upload.

**Why:** A choice made by looking at 2026 scores leaks the 2026 results into the model. The
comparison with the 2026 winner is fair only if 2026 stays unseen during selection.
