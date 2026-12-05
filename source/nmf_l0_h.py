import numpy as np
from .utils_and_dbg import check_basis, check_coder, error, is_vector, is_matrix, Status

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

# @TODO ADD INPUT CHECKS FOR L, ITERATIONS, NEGATIVE X, NaN in X
#       DO VIA UTILS & DBG

def nmf_l0_h(X, K, L, tol=None, 
            sparse_coder="rsnnls", iterations=320, 
            basis_update="multiplicative", basis_update_iterations=16, 
            seed=None):

    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)

    if is_vector(X):
        X = X.reshape (-1, 1)
    elif not is_matrix(X):
        error(Status.DIMENSION_ERROR)

    D, N = X.shape
    
    coder_fn = check_coder(sparse_coder)
    update_fn = check_basis(basis_update)

    # @TODO decide on whether random should be randomly picked or random random (current)
    W = rng.random((D, K))

    replacement_candidates = np.flatnonzero(np.linalg.norm(X, axis = 0) > 0)
    
    for _ in range(iterations):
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
        H, W = update_fn(W, X, H, basis_update_iterations, tol=tol)

    norm = np.linalg.norm(W, axis = 0)
    H[norm == 0] = 0
    norm[norm == 0] = 1
    W = W / norm
    H = H * norm[:, None]
    
    return W, H

