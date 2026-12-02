import numpy as np
from .utils_and_dbg import check_basis, check_coder, error, is_vector, is_matrix, Status, foo
from .nnls import nnls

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


# TODO mostly still just copied from nmf_l0_h.py instead of what it actually should do

def nmf_l0_w(X, K, L, tol=None, 
            sparse_coder="rsnnls", iterations=320, 
            basis_update="multiplicative", basis_update_iterations=16, 
            seed=None):

    X = np.asarray(X, dtype=float)

    if is_vector(X):
        X = X.reshape (-1, 1)
    elif not is_matrix(X):
        error(Status.DIMENSION_ERROR)
    
    D, N = X.shape

    rng = np.random.default_rng(seed)

    H = rng.random((K, N))
    W = np.zeros((D, K))

    coder_fn = check_coder(sparse_coder)

    update_fn = check_basis(basis_update)
    
    
    for _ in range(iterations):

        W = coder_fn(X.T, H.T, tol).T

        for j in range(K):
            foo()


    
    return W, H

