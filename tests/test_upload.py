"""The upload guard. A mock stands in for the Kaggle API, so no test reaches Kaggle."""

from __future__ import annotations

import csv
import dataclasses
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from mmlm.upload import UploadRefused, upload


def _allowed(cfg):
    return dataclasses.replace(
        cfg, upload_allowlist=(cfg.kaggle_slug,), late_submission_allowed=True
    )


def _files(cfg, tmp_path, pred=0.5):
    idc, pc = cfg.submission["id_column"], cfg.submission["pred_column"]
    ids = [f"{cfg.year}_1101_1102", f"{cfg.year}_3101_3102"]
    sample = pd.DataFrame({idc: ids, pc: 0.5})
    path = tmp_path / "model_a.csv"
    pd.DataFrame({idc: ids, pc: pred}).to_csv(path, index=False)
    return sample, path


def _api(status="COMPLETE"):
    api = MagicMock()
    api.competition_submit.return_value = SimpleNamespace(ref=7)
    sub = SimpleNamespace(
        ref=7,
        status=SimpleNamespace(name=status),
        public_score="0.2",
        private_score="0.1",
        error_description="",
    )
    api.competition_submissions.return_value = [sub]
    return api


def _run(cfg, tmp_path, api, **kw):
    sample, path = _files(cfg, tmp_path, kw.pop("pred", 0.5))
    return upload(cfg, path, "msg", api=api, sample=sample, scores_path=tmp_path / "s.csv", **kw)


def test_refuses_slug_not_in_allowlist(cfg, tmp_path):
    api = _api()
    bad = dataclasses.replace(_allowed(cfg), upload_allowlist=("other-slug",))
    with pytest.raises(UploadRefused, match="upload_allowlist"):
        _run(bad, tmp_path, api)
    api.competition_submit.assert_not_called()


def test_refuses_without_late_submission_flag(cfg, tmp_path):
    api = _api()
    bad = dataclasses.replace(_allowed(cfg), late_submission_allowed=False)
    with pytest.raises(UploadRefused, match="late_submission_allowed"):
        _run(bad, tmp_path, api)
    api.competition_submit.assert_not_called()


def test_default_config_fields_refuse(cfg, tmp_path):
    api = _api()
    bare = dataclasses.replace(cfg, upload_allowlist=(), late_submission_allowed=False)
    with pytest.raises(UploadRefused):
        _run(bare, tmp_path, api)
    api.competition_submit.assert_not_called()


def test_refuses_invalid_submission(cfg, tmp_path):
    api = _api()
    with pytest.raises(UploadRefused, match="not valid"):
        _run(_allowed(cfg), tmp_path, api, pred=1.5)
    api.competition_submit.assert_not_called()


def test_scored_upload_appends_one_row(cfg, tmp_path):
    api = _api()
    row = _run(_allowed(cfg), tmp_path, api, sleep=lambda s: None)
    assert row["private_score"] == "0.1"
    assert row["model"] == "model_a"
    with (tmp_path / "s.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 1


def test_error_status_raises_and_logs_nothing(cfg, tmp_path):
    with pytest.raises(RuntimeError):
        _run(_allowed(cfg), tmp_path, _api("ERROR"), sleep=lambda s: None)
    assert not (tmp_path / "s.csv").exists()
