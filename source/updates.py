from .nnls import nnls
from .utils_and_dbg import foo
import numpy as np

def multiplicative(W, X, H, iterations, tol=None, eps=1e-12):

    # @TODO: SCALE EPS WITH DATA

    for _ in range(iterations):
        H = H * ( (W.T @ X) / (W.T @ W @ H + eps) )
        W = W * ( (X @ H.T) / (W @ H @ H.T + eps) )

    return H, W

def ANLS(W, X, H, iterations, tol=None, eps=None):
    P = H > 0
    N = X.shape[1]

    for _ in range(iterations):
        W = nnls(X.T, H.T, tol).T

        for j in range(N):
            S = P[:, j]
            H[:, j] = 0
            H[S, j] = nnls(X[:, j], W[:, S], tol)
    return H, W

# @TODO
def ANLS_W(W, X, H, iterations=16, tol=None, eps=None):
    D = W.shape[0]

    mask = W > 0

    for k in range(iterations):
        H = nnls(X, W, tol)

        if k < iterations - 1:
            for d in range(D):
                tmp = mask[d, :]

                W[d, :] = 0
                W[d, tmp] = nnls(X[d, :], H[tmp, :].T, tol)

    return H, W


BASIS_UPDATES = {
    "multiplicative" : multiplicative, 
    "ANLS": ANLS,
}

W_UPDATES = {
    "multiplicative": multiplicative, 
    "ANLS": ANLS_W
}