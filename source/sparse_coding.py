import numpy as np
from .nnls import nnls_vector, correct_tentative, default_tolerance, nnls_gram_vector, correct_tentative_gram, _solve
from .utils_and_dbg import valid_coder_input, valid_max_iter, warning, Status


def snnls_vector(x, W, L, tol=None, max_iter=None):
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

    while ((Z & ~excluded) & (a > tol)).any() and P.sum() < L:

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

# Dimensions:
#   X: D x N
#   W: D x K
#   H: K x N


def _snnls(X, W, L, tol=None):
    N = X.shape[1]
    K = W.shape[1]

    H = np.zeros((K, N))

    for column in range(N):
        H[:, column] = snnls_vector(X[:, column], W, L, tol)
    return H

def snnls(X, W, L, tol=None):
    X_checked, W, L, tol = valid_coder_input(X, W, L, tol)
    was_vector = np.ndim(X) == 1

    norms = np.linalg.norm(W, axis = 0)
    norms[norms == 0] = 1

    H = _snnls_gram(X_checked, (W / norms), L, tol)
    H = H / norms[:, None]

    if was_vector:
        return H[:, 0]
    return H

def snnls_gram_vector(G, b, L, tol, max_iter=None):

    K = G.shape[0]

    P = np.zeros(K, dtype=bool)
    Z = ~P

    h = np.zeros(K)

    a = b - G @ h

    max_iter = valid_max_iter(max_iter)

    if max_iter is None:
        max_iter = 3 * K

    iterations = 0

    excluded = np.zeros(K, dtype=bool)

    while ((Z & ~excluded) & (a > tol)).any() and P.sum() < L:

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

def _snnls_gram(X, W, L, tol=None):
    G = W.T @ W
    B = W.T @ X
    H = np.zeros((W.shape[1], X.shape[1]))

    for n in range(X.shape[1]):
        if tol is None:
            t = default_tolerance(X[:, n], W)
        else:
            t = tol

        H[:, n] = snnls_gram_vector(G, B[:, n], L, t)

    return H

def rsnnls_vector(x, W, L, tol=None):
    W = np.asarray(W, dtype=float)
    x = np.asarray(x, dtype=float)
    K = W.shape[1]

    h = nnls_vector(x, W, tol=tol)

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

def _rsnnls(X, W, L, tol=None):
    N = X.shape[1]
    K = W.shape[1]

    H = np.zeros((K, N))

    for column in range(N):
        x = X[:, column]
        H[:, column] = rsnnls_vector(x, W, L, tol)

    return H

def rsnnls(X, W, L, tol=None):
    X_checked, W, L, tol = valid_coder_input(X, W, L, tol)
    was_vector = np.ndim(X) == 1

    norms = np.linalg.norm(W, axis = 0)
    norms[norms == 0] = 1

    H = _rsnnls_gram(X_checked, (W / norms), L, tol)
    H = H / norms[:, None]

    if was_vector:
        return H[:, 0]
    
    return H

def rsnnls_gram_vector(G, b, L, tol):

    K = G.shape[0]

    h = nnls_gram_vector(G, b, tol)

    P = h > 0

    while P.sum() > L:
        j = np.argmin(np.where(P, h, np.inf))
        h[j] = 0
        P[j] = False

        z = np.zeros(K)
        z[P] = _solve(G, b, P)
        h, z, P = correct_tentative_gram(G, b, h, z, P)

        h = z
    return h

def _rsnnls_gram(X, W, L, tol=None):
    G = W.T @ W
    B = W.T @ X
    H = np.zeros((W.shape[1], X.shape[1]))

    for n in range(X.shape[1]):
        if tol is None:
            t = default_tolerance(X[:, n], W)
        else:
            t = tol

        H[:, n] = rsnnls_gram_vector(G, B[:, n], L, t)

    return H

SPARSE_CODERS = {
    "snnls": snnls,
    "rsnnls": rsnnls
}