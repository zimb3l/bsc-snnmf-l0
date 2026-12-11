import numpy as np
from .utils_and_dbg import valid_nmf_l0_w_input, check_W_updates, valid_warm_start
from .nnls import _nnls_gram_batch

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
            eps=1e-12, seed=None, callback=None, warm_start=True):

    X, K, L, tol, iterations, coding_update_iterations, eps  =  valid_nmf_l0_w_input(X, K, L, tol,                      
                                                                iterations, coding_update_iterations, eps)

    warm_start = valid_warm_start(warm_start)
    
    D, N = X.shape

    rng = np.random.default_rng(seed)
    update_fn = check_W_updates(coding_update)

    H = rng.random((K, N))
    n_zero = max(D - L, 0)
    
    for i in range(iterations):

        W = _nnls_gram_batch(X.T, H.T, tol).T

        for j in range(K):
            indices = np.argsort(W[:, j])[:n_zero]
            W[indices, j] = 0
        H, W = update_fn(W, X, H, coding_update_iterations, tol=tol, eps=eps, warm_start=warm_start)

        if callback is not None:
            callback(i, W, H)

    norm = np.linalg.norm(W, axis = 0)
    H[norm == 0] = 0
    norm[norm == 0] = 1
    W = W / norm
    H = H * norm[:, None]

    return W, H

