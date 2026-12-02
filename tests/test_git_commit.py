"""The dirty check ignores the experiment log and nothing else."""

import subprocess

from mmlm.harness import git_commit


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "test")
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "results.csv").write_text("a\n")
    (tmp_path / "code.py").write_text("x = 1\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def test_clean_tree_has_no_dirty_suffix(tmp_path):
    assert not git_commit(_repo(tmp_path)).endswith("-dirty")


def test_change_to_results_csv_only_is_clean(tmp_path):
    repo = _repo(tmp_path)
    (repo / "experiments" / "results.csv").write_text("a\nb\n")
    assert not git_commit(repo).endswith("-dirty")


def test_change_to_other_tracked_file_is_dirty(tmp_path):
    repo = _repo(tmp_path)
    (repo / "experiments" / "results.csv").write_text("a\nb\n")
    (repo / "code.py").write_text("x = 2\n")
    assert git_commit(repo).endswith("-dirty")
