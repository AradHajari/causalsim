"""Mechanistic-Neural Hybrid Drug Combination & Cell-Response Simulator (Phase C)."""

import os

# On macOS arm64, lightgbm/xgboost link Homebrew libomp while torch bundles its own
# libomp. Preloading lightgbm/xgboost before torch prevents OMP Error #179 / SIGSEGV
# when unpickling or invoking tree boosters in the same process as PyTorch.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
try:
    import lightgbm  # noqa: F401
    import xgboost  # noqa: F401
except ImportError:
    pass

__version__ = "0.1.0"
