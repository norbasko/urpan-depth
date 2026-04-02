"""urpan-depth depth pipeline package."""

import os

# Keep linear algebra threading deterministic and avoid MKL/OpenMP runtime aborts
# that can occur in some environments when NumPy LAPACK is invoked by tests/stages.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")

__all__ = ["__version__"]

__version__ = "0.1.0"
