### Implements Algorithm 1
#   -- not yet currently quasi-parallel (fully sequential)
#      check Kim & Park [30] for more details

import numpy as np
from .utils_and_dbg import valid_X_W, valid_tolerance, valid_max_iter, warning, Status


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

    max_iter = valid_max_iter(max_iter)

    if max_iter is None:
        max_iter = 3 * K

    iterations = 0

    excluded = np.zeros(K, dtype=bool)

    while ((Z & ~excluded) & (a > tol)).any():

        iterations += 1

        if iterations > max_iter:
            warning(Status.WARN_MAX_ITER, max_iter)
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

        ratios = h[neg] / (h[neg] - z[neg])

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

def _solve(G, b, P):
    G_PP = G[np.ix_(P, P)]
    try:
        return np.linalg.solve(G_PP, b[P])
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(G_PP, b[P], rcond=None)[0]
    
def nnls_gram_vector(G, b, tol, h0=None, max_iter=None):

    K = G.shape[0]

    if h0 is None:
        h = np.zeros(K)
    else:
        h = h0.copy()
        h[np.diag(G) == 0] = 0

    P = h > 0

    if P.any():
        z = np.zeros(K)
        z[P] = _solve(G, b, P)
        h, z, P = correct_tentative_gram(G, b, h, z, P)
        h = z

    Z = ~P

    a = b - G @ h

    max_iter = valid_max_iter(max_iter)

    if max_iter is None:
        max_iter = 3 * K

    iterations = 0

    excluded = np.zeros(K, dtype=bool)

    while ((Z & ~excluded) & (a > tol)).any():
        iterations += 1

        if iterations > max_iter:
            warning(Status.WARN_MAX_ITER, max_iter)
            break

        i_star = np.argmax(np.where((Z & ~excluded), a, -np.inf))

        P[i_star] = True

        z = np.zeros(K)
        z[P] = _solve(G, b, P)

        if z[i_star] <= 0:
            P[i_star] = False
            excluded[i_star] = True

            continue

        excluded = np.zeros(K, dtype=bool)
        
        h, z, P = correct_tentative_gram(G, b, h, z, P)
        Z = ~P

        h = z
        a = b - G @ h

    return h

def correct_tentative_gram(G, b, h, z, P):
    K = G.shape[0]

    while(z[P] <= 0).any():
        neg = np.zeros(K, dtype=bool)
        neg[P] = z[P] <= 0

        ratios = h[neg] / (h[neg] - z[neg])

        alpha = np.min(ratios)
        index_position = np.argmin(ratios)
        limiting_index = np.flatnonzero(neg)[index_position]

        h = h + alpha * (z - h)
        h[limiting_index] = 0

        P = h > 0

        z = np.zeros(K)
        z[P] = _solve(G, b, P)

    return h, z, P

def _nnls_gram(Y, A, tol=None, H0=None):
    G = A.T @ A
    B = A.T @ Y
    H = np.zeros((A.shape[1], Y.shape[1]))

    for n in range(Y.shape[1]):
        if tol is None:
            t = default_tolerance(Y[:, n], A)
        else:
            t = tol
        
        if H0 is None:
            h0 = None
        else:
            h0 = H0[:, n]

        H[:, n] = nnls_gram_vector(G, B[:, n], t, h0)

    return H

def _nnls(X, W, tol=None):

    W = np.asarray(W, dtype=float)

    N = X.shape[1]
    K = W.shape[1]
  
    H = np.zeros((K, N))

    for column in range(N):
        x = X[:, column]
        H[:, column] = nnls_vector(x, W, tol)

    return H

def nnls(X, W, tol=None):
    X_checked, W = valid_X_W(X, W)
    was_vector = np.ndim(X) == 1
    tol = valid_tolerance(tol)

    H = _nnls(X_checked, W, tol)

    if was_vector:
        return H[:, 0]

    return H