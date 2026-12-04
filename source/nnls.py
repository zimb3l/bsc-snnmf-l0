### Implements Algorithm 1
#   -- not yet currently quasi-parallel (fully sequential)
#      check Kim & Park [30] for more details

import numpy as np
from . import utils_and_dbg as dbg


def default_tolerance(x, W):
    D, K = W.shape

    tol = 10 * np.finfo(float).eps * max(D, K) * np.linalg.norm(W, 1) * np.abs(x).max()

    return tol

def nnls_vector(x, W, tol=None, max_iter=None):
    W = np.asarray(W, dtype=float)
    x = np.asarray(x, dtype=float)

    K = W.shape[1]

    P = np.zeros(K, dtype=bool)
    Z = ~P

    if tol is None:
        tol = default_tolerance(x, W)

    h = np.zeros(K)

    r = x - W @ h

    a = W.T @ r

    if max_iter is None:
        max_iter = 3 * K

    iterations = 0

    excluded = np.zeros(K, dtype=bool)

    while ((Z & ~excluded) & (a > tol)).any():

        iterations += 1

        # @TODO : maybe add warning
        if iterations > max_iter:
            break

        i_star = np.argmax(np.where((Z & ~excluded), a, -np.inf))
                           
        P[i_star] = True

        W_P = W[:, P]
        z = np.zeros(K)
        z[P] = np.linalg.lstsq(W_P, x, rcond=None)[0]

        if z[i_star] <= 0:
            P[i_star] = False
            
            excluded[i_star] = True
            continue

        excluded = np.zeros(K, dtype=bool)

        h, z, P = correct_tentative(x, W, h, z, P)
        Z = ~P

        h = z
        r = x - W @ h
        a = W.T @ r
    return h


def correct_tentative(x, W, h, z, P):

    K = W.shape[1]

    while (z[P] <= 0 ).any():
        neg = np.zeros(K, dtype=bool)
        neg[P] = z[P] <= 0

        ratios = h[neg] / (h[neg] - z [neg])

        alpha = np.min(ratios)
        index_position = np.argmin(ratios)
        limiting_index = np.flatnonzero(neg)[index_position]
    
        h = h + alpha * (z - h)
        h[limiting_index] = 0
    
        P = h > 0
    
        W_P = W[:, P]
        z = np.zeros(K)
        z[P] = np.linalg.lstsq(W_P, x, rcond=None)[0]

    return h, z, P

def nnls(X, W, tol=None):

    W = np.asarray(W, dtype=float)

    if not dbg.is_matrix(X):
        if dbg.is_vector(X):
            return nnls_vector(X, W, tol)
        dbg.error(dbg.Status.DIMENSION_ERROR)

    N = X.shape[1]
    K = W.shape[1]
  
    H = np.zeros((K, N))

    for column in range(N):
        x = X[:, column]
        H[:, column] = nnls_vector(x, W, tol)

    return H
