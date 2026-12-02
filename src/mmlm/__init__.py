"""March Machine Learning Mania toolkit."""

import os

# Each math library starts one thread per core by default. With several backtests at
# once, the threads compete and runs become much slower. Use one thread unless the
# user sets a value. This must run before numpy, scikit-learn, or xgboost load.
THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
for _name in THREAD_ENV_VARS:
    os.environ.setdefault(_name, "1")
