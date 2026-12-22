"""BioGym OS v9.0 engines.

Import order matters on macOS: lightgbm/xgboost must load their libomp before torch, otherwise
unpickling LightGBM boosters segfaults.
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import lightgbm  # noqa: F401,E402
import xgboost  # noqa: F401,E402

import torch  # noqa: F401,E402
