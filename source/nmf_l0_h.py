import numpy as np
from .utils_and_dbg import check_basis, check_init, INITS, check_coder, valid_nmf_l0_h_input, valid_warm_start, Status, warning
###################################################################################

#####   ALGORITHM 2     #####
#
# NMF with ℓ⁰-sparseness constraints on the columns of H
# NMFℓ⁰-H
#
# Pseudocode:
#
# [1]	:	Initialize W randomly
# [2]	:	for i = 1 : numIter do
# [3]	:	    Nonnegative Sparse Coding: Sparsely encode data X, using fixed basis 
#               matrix W, resulting in a sparse, nonnegative matrix H.
# [4]	:	    Basis Matrix Update: Enhance basis matrix W and coding matrix H, 
#               maintaining the sparse structure of H.
# [5]	:	end for
#
# Dimensions:
#   X: D x N
#   W: D x K
#   H: K x N



def nmf_l0_h(X, K, L, tol=None, 
            sparse_coder="rsnnls", iterations=320, 
            basis_update="multiplicative", basis_update_iterations=16, 
            seed=None, callback=None, warm_start=True, init="random"):

    rng = np.random.default_rng(seed)

    X, K, L, tol, iterations, basis_update_iterations = valid_nmf_l0_h_input(X, K, L, tol, iterations, basis_update_iterations)
    warm_start = valid_warm_start(warm_start)
    init = check_init(init)

    D, N = X.shape

    coder_fn = check_coder(sparse_coder)
    update_fn = check_basis(basis_update)

    if K >= N:
        
        warning(Status.WARN_TRIVIAL_SOLUTION, (K, N))

        norms = np.linalg.norm(X, axis = 0)
        used = np.flatnonzero(norms > 0)
        
        W = np.zeros((D, K))
        H = np.zeros((K, N))
        W[:, used] = X[:, used] / norms[used]
        H[used, used] = norms[used]
        
        return W, H

    replacement_candidates = np.flatnonzero(np.linalg.norm(X, axis = 0) > 0)

    if init == "random":
        W = rng.random((D, K))
    else:
        chosen_ones = rng.choice(replacement_candidates, K, replace = K > replacement_candidates.size)
        W = X[:, chosen_ones]

    for i in range(iterations):
        norm = np.linalg.norm(W, axis = 0)
        dead_atoms = (norm == 0)
        amount_dead = dead_atoms.sum()

        if amount_dead > 0:
            selected = rng.choice(replacement_candidates, amount_dead, 
                                  replace = amount_dead > replacement_candidates.size)
            W[:, dead_atoms] = X[:, selected]
            norm[dead_atoms] = np.linalg.norm(W[:, dead_atoms], axis = 0)

        W = W / norm

        H = coder_fn(X, W, L, tol)
        H, W = update_fn(W, X, H, basis_update_iterations, tol=tol, warm_start=warm_start)

        if callback is not None:
            callback(i, W, H)

    norm = np.linalg.norm(W, axis = 0)
    H[norm == 0] = 0
    norm[norm == 0] = 1
    W = W / norm
    H = H * norm[:, None]
    
    return W, H

