import itertools, os, sys, time
import numpy as np
from source.nmf_l0_h import nmf_l0_h

K_VALUES = [100, 250, 500]            # number of atoms
L_VALUES = [5, 10, 20]                # nonzeros per column of H
MASTER_SEED = 2026
SEEDS = [int(s) for s in np.random.SeedSequence(MASTER_SEED).generate_state(10)]
UPDATES  = ["ANLS", "multiplicative"]
GRID = list(itertools.product(K_VALUES, L_VALUES, UPDATES, SEEDS))
INNER = {"ANLS": 10, "multiplicative": 16}
K, L, update, seed = GRID[int(sys.argv[1])]          # index 0..179

out = f"results/l0h_K{K}_L{L}_{update}_seed{seed}.npz"
if os.path.exists(out):                               # resubmitting reruns only missing results
    sys.exit(0)

X = np.load("data/grid_s1_2min.npy")
start = time.perf_counter()
W, H = nmf_l0_h(X, K, L, basis_update=update, basis_update_iterations=INNER[update],
                iterations=200, seed=seed)
seconds = time.perf_counter() - start

tmp = out.replace(".npz", ".tmp.npz")                 # a run killed while saving leaves no "finished" file
np.savez(tmp, W=W, H=H, K=K, L=L, update=update, seed=seed, seconds=seconds)
os.replace(tmp, out)