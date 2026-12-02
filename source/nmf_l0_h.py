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

# TODO:
# X, Y  = Z.shape
# above line returns garbage if Z is not a (NxM) MATRIX. DOES NOT WORK FOR VECTORS
# this is very stupid design in my opinion but I need to adapt.


# TODO check below if better with switch case because of L in rsnnls

def nmf_l0_h(X, K, L, tol=None, 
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

    W = rng.random((D, K))

    coder_fn = check_coder(sparse_coder)

    update_fn = check_basis(basis_update)
    
    for _ in range(iterations):

        H = coder_fn(X, W, L, tol)
        H, W = update_fn(W, X, H, basis_update_iterations)

        #W /= np.linalg.norm(W, axis=0)
    
    return W, H

