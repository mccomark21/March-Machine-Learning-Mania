# Repo layout

## Decision (2026-12-02)

As of `mccomark21/March-Machine-Learning-Mania@224dd5e` (2026-12-02), the repo had this layout:

| Path | Contents |
| --- | --- |
| `competitions/<year>/config.yaml` | One config per competition year. It is the only place that names a year. |
| `src/mmlm/config.py` | Loads a config. With no year, it loads the latest year folder. |
| `src/mmlm/data.py` | Reads the raw CSV files into `RawData`. |
| `src/mmlm/snapshot.py` | `SeasonSnapshot`, the pre-cutoff view that feature builders receive. |
| `src/mmlm/features.py` | Feature builders: seed number, Elo, mean margin. |
| `src/mmlm/models.py` | Models and the `MODELS` registry. |
| `src/mmlm/harness.py` | Leave-one-season-out backtest, Brier score, experiment log. |
| `src/mmlm/submission.py` | Submission writer and validator. It does not upload. |
| `src/mmlm/cli.py` | The `download`, `backtest`, `submit`, and `validate` commands. |
| `tests/` | Tests on synthetic data. They do not need the Kaggle files. |
| `experiments/results.csv` | The experiment log. Each backtest run appends one row. It is committed. |
| `data/raw/<year>/` | Kaggle data. It is gitignored. |
| `submissions/<year>/` | Submission files. They are gitignored. |
| `docs/wiki/` | This wiki. |
| `docs/research/` | Research notes. Other agents own this folder. |

## Reasons

- One config folder per year lets a new year start with a new folder and the same commands.
- The snapshot module is the only path from raw data to features. This makes a leak a
  visible change to one module, not a quiet change in a feature.
- The committed results file gives agents one leaderboard to compare against.
