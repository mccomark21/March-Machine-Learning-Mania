"""Importing mmlm limits math-library threads to 1, unless the user set a value."""

import os
import subprocess
import sys

VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
PROBE = "import mmlm, os; print(','.join(os.environ[v] for v in mmlm.THREAD_ENV_VARS))"


def _run(env):
    out = subprocess.run(
        [sys.executable, "-c", PROBE], env=env, check=True, capture_output=True, text=True
    )
    return out.stdout.strip()


def _clean_env():
    return {k: v for k, v in os.environ.items() if k not in VARS}


def test_defaults_to_one_thread():
    assert _run(_clean_env()) == "1,1,1"


def test_user_value_wins():
    env = _clean_env() | {"OMP_NUM_THREADS": "4"}
    assert _run(env) == "4,1,1"


def test_set_before_numpy_loads():
    probe = "import mmlm, sys; print('numpy' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", probe], env=_clean_env(), check=True, capture_output=True, text=True
    )
    assert out.stdout.strip() == "False"
