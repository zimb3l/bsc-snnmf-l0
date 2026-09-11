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


def nnls(x, W, tol=None):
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

# Basically only change is
# the stopping criterion |P| = L

def snnls(x, W, L, tol=None):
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

        h = z
        r = x - W @ h
        a = W.T @ r
    return h    

def rsnnls(x, W, L, tol=None):
    W = np.asarray(W, dtype=float)
    x = np.asarray(x, dtype=float)
    D, K = W.shape

    h = nnls(x, W, tol=tol)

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
        h = z
    return h