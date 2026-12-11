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

def _nnls_gram_batch(Y, A, tol=None, H0=None):
    G = A.T @ A
    B = A.T @ Y

    if tol is None:
        D, K = A.shape
        tol = 10 * np.finfo(float).eps * max(D, K) * np.linalg.norm(A, 1) * np.abs(Y).max(axis=0)

    h = nnls_gram_batch(G, B, tol, None, H0)
    return h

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

def batch_ls(G, B, P, selected):

    B = B[:, selected]
    P = P[:, selected]
    
    K, n = B.shape
    z = np.zeros((K, n))

    if n == 0:
        return z

    sets, inverse, counts = np.unique(P.T, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inverse.ravel(), kind="stable")

    start = 0

    for s in range(sets.shape[0]):
        members = order[start:start + counts[s]]
        start += counts[s]
        S = sets[s]

        if not S.any():
            continue

        G_SS = G[np.ix_(S, S)]
        rhs = B[np.ix_(S, members)]

        try:
            z[np.ix_(S, members)] = np.linalg.solve(G_SS, rhs)
        except np.linalg.LinAlgError:
            z[np.ix_(S, members)] = np.linalg.lstsq(G_SS, rhs, rcond=None)[0]

    return z


def correct_tentative_gram_batch(G, B, h, z, P, columns):
    h, z, P = h.copy(), z.copy(), P.copy()

    bad = columns[np.any(P[:, columns] & (z[:, columns] <= 0), axis=0)]

    while bad.size > 0:
        h_bad, z_bad = h[:, bad], z[:, bad]
        neg = P[:, bad] & (z_bad <= 0)

        ratios = np.full(h_bad.shape, np.inf)
        ratios[neg] = h_bad[neg] / (h_bad[neg] - z_bad[neg])

        limit = np.argmin(ratios, axis=0)
        alpha = ratios[limit, np.arange(bad.size)]

        h_bad = h_bad + alpha * (z_bad - h_bad)
        h_bad[limit, np.arange(bad.size)] = 0

        h[:, bad] = h_bad
        P[:, bad] = h_bad > 0
        z[:, bad] = batch_ls(G, B, P, bad)

        bad = bad[np.any(P[:, bad] & (z[:, bad] <= 0), axis=0)]

    return h, z, P

def nnls_gram_batch(G, B, tol, mask=None, H0=None, max_iter=None):

    K, N = B.shape

    if mask is None:
        mask = np.ones((K, N), dtype=bool)

    max_iter = valid_max_iter(max_iter)

    if max_iter is None:
        limit = 3 * mask.sum(axis=0)
    else:
        limit = np.full(N, max_iter)

    if H0 is None:
        h = np.zeros((K, N))
    else:
        h = np.where(mask, H0, 0.0)

    h[np.diag(G) == 0, :] = 0

    P = h > 0

    z = np.zeros((K, N))
    
    columns = np.flatnonzero(P.any(axis=0))

    z[:, columns] = batch_ls(G, B, P, columns)

    h, z, P = correct_tentative_gram_batch(G, B, h, z, P, columns)
    Z = ~P

    h[:, columns] = z[:, columns]

    a = B - G @ h

    excluded = np.zeros((K, N), dtype=bool)
    steps = np.zeros(N, dtype=int)
    stopped = np.zeros(N, dtype=bool)

    active = np.flatnonzero((mask & Z & ~excluded & (a > tol)).any(axis=0))

    while(active).size > 0:
        steps[active] += 1

        over = steps[active] > limit[active]

        if over.any():

            stopped[active[over]] = True
            active = active[~over]

            if active.size == 0:
                break

        allowed = mask[:, active] & Z[:, active] & ~excluded[:, active]
        i_star = np.argmax(np.where(allowed, a[:, active], -np.inf), axis=0)

        P[i_star, active] = True
        z[:, active] = batch_ls(G, B, P, active)

        rejected = z[i_star, active] <= 0
        P[i_star[rejected], active[rejected]] = False
        excluded[i_star[rejected], active[rejected]] = True

        accepted = active[~rejected]
        excluded[:, accepted] = False

        h, z, P = correct_tentative_gram_batch(G, B, h, z, P, accepted)
        Z = ~P

        h[:, accepted] = z[:, accepted]
        a[:, accepted] = B[:, accepted] - G @ h[:, accepted]

        active = np.flatnonzero((mask & Z & ~excluded & (a > tol)).any(axis=0) & ~stopped)

    if stopped.any():
        warning(Status.WARN_MAX_ITER, limit[stopped].max())

    return h

