import os, sys
from pathlib import Path

os.umask(0o077)
sys.dont_write_bytecode = True
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ML = PROJECT / "rca_ml_v2"
V5 = PROJECT / "rca_fast_v5"
COL = V5 / "rca_6h"
STATE = Path.home() / ".local/state/rca-desktop"
sys.path[:0] = [str(COL / "collector"), str(COL), str(ML), str(V5)]
