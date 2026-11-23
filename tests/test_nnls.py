### THIS FILE WAS FULLY WRITTEN BY CLAUDE CODE AS A SIMPLE TEST

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.optimize import nnls as scipy_nnls
from source.sparse_coding import nnls

rng = np.random.default_rng(0)
for trial in range(200):
    D = int(rng.integers(5, 30))
    K = int(rng.integers(3, 15))
    W = rng.standard_normal((D, K))
    x = rng.standard_normal(D)

    mine = nnls(x, W)
    ref, _ = scipy_nnls(W, x)

    assert np.all(mine >= -1e-9), f"trial {trial}: negative entry"
    assert np.allclose(mine, ref, atol=1e-6), f"trial {trial}: mismatch"

print("ok")