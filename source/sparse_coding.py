# Placeholder functions for when I want to introduce functionality at a later time
def foo():
    print("foo!\n")

def bar():
    print("bar!\n")

# Algorithm 1. Active-set NNLS [27].
# 1:    Z = {1, . . . ,K}, P = ∅
# 2:    h = 0
# 3:    r = x-Wh
# 4:    a = W^Tr
# 5:    while |Z| and ∃ i ∈ Z : a_i > 0 do
# 6:        i* = arg max a
# 7:        Z <- Z\i*
# 8:        P <- P ∪ i*
# 9:        z_P = W†_P x
# 10:       z_Z = 0
# 11:       while ∃ j ∈ P : z_j < 0 do
# 12:           a = min(k ∈ P) h_k / (h_k - z_k)
# 13:           h <- h + α(z - h)
# 14:           Z <- {i | h_i = 0}
# 15:           P <- {i | h_i > 0}
# 16:           z_P = W†_P x
# 17:           z_Z = 0
# 18:       end while
# 19:       h <- z
# 20:       r = x - Wh
# 21:       a = W^T r
# 22:   end while
#
# († is pseudo-inverse)
#
# X = WH (exact);  X ≈ WH (approx)
#
# Dimensions:
#   X: D x N
#   W: D x K
#   H: K x N
#
# The algorithm MINIMIZES approx error between X and WH
# l0 constraints are imposed on columns of H
# 

import numpy as np


def nnls_vector(x, W, tol=None):
    W = np.asarray(W, dtype=float)
    x = np.asarray(x, dtype=float)

    D, K = W.shape

    P = np.zeros(K, dtype=bool)
    Z = ~P
    if tol is None:
        tol = 10 * np.finfo(W.dtype).eps * np.linalg.norm(W, 1) * K

    h = np.zeros(K)

    r = x - W @ h

    a = W.T @ r

    while (Z & (a > tol)).any():
        i_star = np.argmax(np.where(Z, a, -np.inf))
                           
        P[i_star] = True
        Z = ~P

        W_P = W[:, P]
        z = np.zeros(K)
        z[P] = np.linalg.lstsq(W_P, x, rcond=None)[0]

        h, z, P = correct_tentative(x, W, h, z, P, tol)
        Z = ~P

        h = z
        r = x - W @ h
        a = W.T @ r
    return h

# Inner while loop of Alg 1:
# reused often so written as own func

def correct_tentative(x, W, h, z, P, tol):

    K = W.shape[1]

    while (z[P] < -tol ).any():
        neg = np.zeros(K, dtype=bool)
        neg[P] = z[P] < -tol
        alpha = np.min(h[neg] / (h[neg] - z[neg]))
    
        h = h + alpha * (z - h)
    
        P = h > tol
        Z = ~P
    
        W_P = W[:, P]
        z = np.zeros(K)
        z[P] = np.linalg.lstsq(W_P, x, rcond=None)[0]

    return h, z, P

def nnls(X, W, tol=None):
    D, N = X.shape
    K = W.shape[1]

    H = np.zeros((K, N))

    for column in range(N):
        x = X[:, column]
        H[:, column] = nnls_vector(x, W, tol)

    return H

# Basically only change is
# the stopping criterion |P| = L

def snnls_vector(x, W, L, tol=None):
    W = np.asarray(W, dtype=float)
    x = np.asarray(x, dtype=float)

    D, K = W.shape

    P = np.zeros(K, dtype=bool)
    Z = ~P
    if tol is None:
        tol = 10 * np.finfo(W.dtype).eps * np.linalg.norm(W, 1) * K

    h = np.zeros(K)

    r = x - W @ h

    a = W.T @ r

    while (Z & (a > tol)).any() and P.sum() < L:
        i_star = np.argmax(np.where(Z, a, -np.inf))
                           
        P[i_star] = True
        Z = ~P

        W_P = W[:, P]
        z = np.zeros(K)
        z[P] = np.linalg.lstsq(W_P, x, rcond=None)[0]

        h, z, P = correct_tentative(x, W, h, z, P, tol)
        Z = ~P

        h = z
        r = x - W @ h
        a = W.T @ r
    return h

# Dimensions:
#   X: D x N
#   W: D x K
#   H: K x N


def snnls(X, W, L, tol=None):
    D, N = X.shape
    K = W.shape[1]

    H = np.zeros((K, N))

    for column in range(N):
        x = X[:, column]
        H[:, column] = snnls_vector(x, W, L, tol)

    return H


def rsnnls_vector(x, W, L=200, tol=None):
    W = np.asarray(W, dtype=float)
    x = np.asarray(x, dtype=float)
    D, K = W.shape

    h = nnls_vector(x, W, tol=tol)

    if tol is None:
        tol = 10 * np.finfo(W.dtype).eps * np.linalg.norm(W, 1) * K
    
    P = h > tol
    Z = ~P

    while P.sum() > L:
        j = np.argmin(np.where(P, h, np.inf))
        h[j] = 0
        P[j] = False
        Z = ~P

        z = np.zeros(K)
        W_P = W[:, P]
        z[P] = np.linalg.lstsq(W_P, x, rcond=None)[0]
        h, z, P = correct_tentative(x, W, h, z, P, tol)
        Z = ~P

        h = z
    return h

def rsnnls(X, W, L=200, tol=None):
    D, N = X.shape
    K = W.shape[1]

    H = np.zeros((K, N))

    for column in range(N):
        x = X[:, column]
        H[:, column] = rsnnls_vector(x, W, L, tol)

    return H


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

# TODO
def multiplicative(X, Y, Z):
    foo()

# TODO
def ANLS(X, Y, Z):
    bar()

SPARSE_CODERS = {
    "snnls": snnls,
    "rsnnls": rsnnls
}

BASIS_UPDATES = {
    "multiplicative" : multiplicative, 
    "ANLS": ANLS
}


# TODO check below if better with switch case because of L in rsnnls

def nmf_l0_h(X, K, L, tol=None, 
             sparse_coder="rsnnls", basis_update="multiplicative", 
             iterations=420, seed=None):
    
    D, N = X.shape
    rng = np.random.default_rng(seed)

    W = rng.random(D, K)

    try:
        coder_fn = SPARSE_CODERS[sparse_coder]
    except KeyError:
        raise ValueError(f"unknown sparse coder: {sparse_coder!r}") from None
    
    try:
        update_fn = BASIS_UPDATES[basis_update]
    except KeyError:
        raise ValueError(f"unknown basis update: {basis_update!r}") from None

    for i in iterations:

        H = coder_fn(X, W, L, tol)
        W = update_fn(X, W, H)

        W /= np.linalg.norm(W, axis=0)
    
    return W, H
