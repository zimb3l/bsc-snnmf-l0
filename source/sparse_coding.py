import numpy as np
from .nnls import nnls, nnls_vector, correct_tentative

# @TODO ADD INPUT CHECKS FOR L, ITERATIONS, NEGATIVE X, NaN in X
#       DO VIA UTILS & DBG

def snnls_vector(x, W, L, tol=None):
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

    # @TODO: ADD excluded SAFEGUARD
    while (Z & (a > tol)).any() and P.sum() < L:
        i_star = np.argmax(np.where(Z, a, -np.inf))
                           
        P[i_star] = True
        Z = ~P

        W_P = W[:, P]
        z = np.zeros(K)
        z[P] = np.linalg.lstsq(W_P, x, rcond=None)[0]

        h, z, P = correct_tentative(x, W, h, z, P)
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
    N = X.shape[1]
    K = W.shape[1]

    H = np.zeros((K, N))

    for column in range(N):
        x = X[:, column]
        H[:, column] = snnls_vector(x, W, L, tol)

    return H


def rsnnls_vector(x, W, L, tol=None):
    W = np.asarray(W, dtype=float)
    x = np.asarray(x, dtype=float)
    K = W.shape[1]

    h = nnls_vector(x, W, tol=tol)

    if tol is None:
        tol = 10 * np.finfo(W.dtype).eps * np.linalg.norm(W, 1) * K

    h[ h <= tol ] = 0
    P = h > 0

    Z = ~P

    while P.sum() > L:
        j = np.argmin(np.where(P, h, np.inf))
        h[j] = 0
        P[j] = False
        Z = ~P

        z = np.zeros(K)
        W_P = W[:, P]
        z[P] = np.linalg.lstsq(W_P, x, rcond=None)[0]
        h, z, P = correct_tentative(x, W, h, z, P)
        Z = ~P

        h = z
    return h

def rsnnls(X, W, L, tol=None):
    N = X.shape[1]
    K = W.shape[1]

    H = np.zeros((K, N))

    for column in range(N):
        x = X[:, column]
        H[:, column] = rsnnls_vector(x, W, L, tol)

    return H
    
SPARSE_CODERS = {
    "snnls": snnls,
    "rsnnls": rsnnls
}