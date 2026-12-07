# The 2027 entry

## 2026-12-06: combo_v1 is the 2027 entry

On 2026-12-06 the user agreed to two things:

1. Stop the search for new features.
2. Make [combo_v1](../experiments/combo-v1.md) the 2027 entry.

**Why:** Four tests on 2026-12-06 gave no proven, useful gain over combo_v1. Each pull request
holds the result page of its test:

| Test | Result | Source |
| --- | --- | --- |
| Men's market ratings | No gain | [PR 2](https://github.com/mccomark21/March-Machine-Learning-Mania/pull/2) |
| Variance strategies | Simulated top-10 chance rises from 0.01% to 0.51%, at a cost of 0.0063 Brier | [PR 3](https://github.com/mccomark21/March-Machine-Learning-Mania/pull/3) |
| Men's round 1 lines | Not proven. About 0.0008 better on the combined score if the gain held. | [PR 4](https://github.com/mccomark21/March-Machine-Learning-Mania/pull/4) |
| Player availability | No measured gain | [PR 5](https://github.com/mccomark21/March-Machine-Learning-Mania/pull/5) |

Earlier rounds also reached a [plateau](../strategy-backlog.md#2026-12-02-plateau-on-kaggle-only-data).

**What stays open:** This decision does not approve an upload. The 2027 upload needs the user's
approval. See [Kaggle uploads](kaggle-uploads.md).

## Work left for 2027

1. When Kaggle opens the 2027 competition, read its rules, metric, and deadline.
2. Ask the user to accept the rules on Kaggle.
3. Follow [adding a new year](../adding-a-new-year.md).
4. Rehearse the full run from download to a validated file before Selection Sunday.
5. After Selection Sunday, download the final data and build the combo_v1 file.
6. Ask the user to approve the upload. Upload before the deadline.
