import numpy as np
from .utils_and_dbg import error, is_vector, is_matrix, Status, foo, check_W_updates
from .nnls import nnls
from .updates import W_UPDATES

###################################################################################

#####   ALGORITHM 5   #####
#
# NMF with ℓ⁰-sparseness constraints on the columns of W
# NMFℓ⁰-W
#
# Pseudocode:
#
# [1]	:	Initialize H randomly
# [2]	:	for i = 1 : numIter do
# [3]	:	    W^T = NNLS(X^T, H^T)
# [4]	:	    for j = 1 : K do
# [5]	:	        Set D-L smalles values in w_j to 0
# [6]   :       end for
# [7]   :       Coding Matrix Update: enhance Coding Matrix H and Basis Matrix W, 
#               maintaining sparse structure of W
# [8]   :   end for
#
# Dimensions:
#   X: D x N
#   W: D x K
#   H: K x N

# @TODO ADD INPUT CHECKS FOR L, ITERATIONS, NEGATIVE X, NaN in X
#       DO VIA UTILS & DBG

def nmf_l0_w(X, K, L, tol=None, iterations=320, 
            coding_update="multiplicative", coding_update_iterations=16, 
            eps=1e-12, seed=None):

    X = np.asarray(X, dtype=float)

    if is_vector(X):
        X = X.reshape (-1, 1)
    elif not is_matrix(X):
        error(Status.DIMENSION_ERROR)
    
    D, N = X.shape

    rng = np.random.default_rng(seed)
    update_fn = check_W_updates(coding_update)

    H = rng.random((K, N))
    n_zero = max(D - L, 0)
    
    for _ in range(iterations):

        W = nnls(X.T, H.T, tol).T

        for j in range(K):
            indices = np.argsort(W[:, j])[:n_zero]
            W[indices, j] = 0
        H, W = update_fn(W, X, H, coding_update_iterations, tol=tol, eps=eps)

    return W, H

