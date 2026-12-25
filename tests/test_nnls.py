### THIS FILE WAS FULLY WRITTEN BY CLAUDE CODE AS A SIMPLE TEST

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.optimize import nnls as scipy_nnls
from source.nnls import nnls, _nnls

rng = np.random.default_rng(0)

np.set_printoptions(precision=9, suppress=True, linewidth=150)

max_batch = 0.0
max_lq    = 0.0

for trial in range(200):
    D = int(rng.integers(5, 30))
    K = int(rng.integers(3, 15))
    W = rng.standard_normal((D, K))
    x = rng.standard_normal(D)

    ref, _ = scipy_nnls(W, x)
    mine_batch = nnls(x, W)
    mine_lq = _nnls(x.reshape(-1, 1), W)[:, 0]

    diff_batch  = np.abs(mine_batch - ref).max()
    diff_lq     = np.abs(mine_batch - mine_lq).max()
    max_batch   = max(max_batch, diff_batch)
    max_lq      = max(max_lq, diff_lq)

    if trial < 3:
        print(f"trial {trial}: D={D}, K={K}")
        print("  scipy:", ref)
        print("  batch:", mine_batch)
        print("  lstsq:", mine_lq)
        print(f"  max. Abweichung: batch {diff_batch:.1e}, lstsq {diff_lq:.1e}")


    assert np.all(mine_batch >= -1e-9), f"trial {trial}: negative entry"
    assert np.allclose(mine_batch, ref, atol=1e-6), f"trial {trial}: mismatch"
    assert np.allclose(mine_lq, ref, atol=1e-6), f"trial {trial}: lstsq mismatch"

print(f"max. Abweichung von SciPy über 200 Trials: batch {max_batch:.1e}, lstsq {max_lq:.1e}")
print("ok")