"""Configure local numerical workers before NumPy and SciPy load their BLAS libraries."""

import os

# Local landmark systems are small. Giving each HTTP and reconstruction worker its
# own BLAS thread pool can stall a simultaneous model open and workspace listing.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
