import sparse_coding as sc
import updates as bu
import numpy as np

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
# [3]	:	    Nonnegative Sparse Coding: Sparsely encode data X, using fixed basis matrix W, resulting in a sparse, nonnegative matrix H.
# [4]	:	    Basis Matrix Update: Enhance basis matrix W and coding matrix H, maintaining the sparse structure of H.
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

def is_matrix(M):
    dim = M.ndim
    return dim > 0



# TODO check below if better with switch case because of L in rsnnls

def nmf_l0_h(X, K, L, tol=None, 
            sparse_coder="rsnnls", iterations=200, 
            basis_update="multiplicative", basis_update_iterations=7, 
            seed=None):
    
    D, N = X.shape
    rng = np.random.default_rng(seed)

    W = rng.random(D, K)

    try:
        coder_fn = sc.SPARSE_CODERS[sparse_coder]
    except KeyError:
        raise ValueError(f"unknown sparse coder: {sparse_coder!r}") from None
    
    try:
        update_fn = bu.BASIS_UPDATES[basis_update]
    except KeyError:
        raise ValueError(f"unknown basis update: {basis_update!r}") from None

    for _ in range(iterations):

        H = coder_fn(X, W, L, tol)
        H, W = update_fn(W, X, H, basis_update_iterations)

        #W /= np.linalg.norm(W, axis=0)
    
    return W, H

