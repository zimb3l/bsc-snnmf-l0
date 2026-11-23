### Implements Algorithm 1
#   -- not yet currently quasi-parallel (fully sequential)
#      check Kim & Park [30] for more details

import numpy as np
from . import utils_and_dbg as dbg


def nnls_vector(x, W, tol=None):
    W = np.asarray(W, dtype=float)
    x = np.asarray(x, dtype=float)

    K = W.shape[1]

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
