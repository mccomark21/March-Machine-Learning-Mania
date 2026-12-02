"""A guarded upload to Kaggle. Only `mmlm upload` calls this module.

The guard refuses an upload unless the competition config allows it. See
docs/wiki/decisions/kaggle-uploads.md. This module never reads or prints the Kaggle token.
"""

from __future__ import annotations

import csv
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from mmlm.config import REPO_ROOT, CompetitionConfig
from mmlm.harness import git_commit
from mmlm.submission import validate

SCORES_CSV = REPO_ROOT / "experiments" / "kaggle_scores.csv"
SCORES_FIELDS = [
    "timestamp",
    "git_commit",
    "competition",
    "model",
    "file",
    "public_score",
    "private_score",
    "message",
]


class UploadRefused(Exception):
    """The guard or the validator stopped the upload. Nothing went to Kaggle."""


def check_allowed(cfg: CompetitionConfig) -> None:
    """Raise UploadRefused unless the config allows an upload to its competition."""
    if cfg.kaggle_slug not in cfg.upload_allowlist:
        raise UploadRefused(
            f"The competition {cfg.kaggle_slug} is not in upload_allowlist in "
            f"competitions/{cfg.year}/config.yaml. Only a human decision can add it."
        )
    if not cfg.late_submission_allowed:
        raise UploadRefused(
            f"late_submission_allowed is not true in competitions/{cfg.year}/config.yaml. "
            "Only a human decision can set it."
        )


def _status_name(sub) -> str:
    status = getattr(sub, "status", None)
    return str(getattr(status, "name", status)).upper()


def _find(api, slug: str, ref) -> object | None:
    for sub in api.competition_submissions(slug) or []:
        if sub is not None and str(sub.ref) == str(ref):
            return sub
    return None


def upload(
    cfg: CompetitionConfig,
    file: Path,
    message: str,
    api=None,
    sample: pd.DataFrame | None = None,
    scores_path: Path = SCORES_CSV,
    poll_seconds: float = 15.0,
    timeout_seconds: float = 900.0,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Validate, upload, wait for the score, and append one row to the scores log."""
    check_allowed(cfg)
    if not message.strip():
        raise UploadRefused("The upload needs a message.")
    file = Path(file)
    if not file.exists():
        raise UploadRefused(f"The file {file} does not exist.")
    if sample is None:
        sample = pd.read_csv(cfg.raw_dir / cfg.submission["sample_file"])
    errors = validate(cfg, pd.read_csv(file), sample)
    if errors:
        raise UploadRefused("The submission is not valid: " + " ".join(errors))

    if api is None:
        # Import here, because the kaggle package reads the API token on import.
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
    commit = git_commit()
    response = api.competition_submit(str(file), message, cfg.kaggle_slug, quiet=True)
    ref = getattr(response, "ref", None)

    waited, sub = 0.0, None
    while True:
        sub = _find(api, cfg.kaggle_slug, ref)
        status = _status_name(sub) if sub is not None else "PENDING"
        if status.endswith("COMPLETE"):
            break
        if status.endswith("ERROR"):
            detail = getattr(sub, "error_description", "") or "no detail"
            raise RuntimeError(f"Kaggle could not score submission {ref}: {detail}")
        if waited >= timeout_seconds:
            raise TimeoutError(f"Kaggle did not score submission {ref} in {timeout_seconds} s.")
        sleep(poll_seconds)
        waited += poll_seconds

    try:
        rel = file.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel = file.as_posix()
    row = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "competition": cfg.kaggle_slug,
        "model": file.stem,
        "file": rel,
        "public_score": getattr(sub, "public_score", "") or "",
        "private_score": getattr(sub, "private_score", "") or "",
        "message": message,
    }
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    new = not scores_path.exists()
    with scores_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SCORES_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row
