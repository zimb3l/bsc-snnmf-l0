from .nnls import nnls_vector, _nnls_gram
import numpy as np

def multiplicative(W, X, H, iterations, tol=None, eps=1e-12):
        
    tiny = np.finfo(float).tiny

    for _ in range(iterations):

        numerator_H = W.T @ X
        denominator_H = W.T @ W @ H
        H = H * ( numerator_H / (denominator_H + max(eps * numerator_H.max(), tiny)) )

        numerator_W = X @ H.T
        denominator_W = W @ H @ H.T
        W = W * ( numerator_W / (denominator_W + max(eps * numerator_W.max(), tiny)) )

    return H, W

def ANLS(W, X, H, iterations, tol=None, eps=None):
    H = H.copy()
    P = H > 0
    N = X.shape[1]

    for _ in range(iterations):
        W = _nnls_gram(X.T, H.T, tol, H0=W.T).T

        for j in range(N):
            S = P[:, j]
            H[:, j] = 0
            H[S, j] = nnls_vector(X[:, j], W[:, S], tol)
    return H, W

# @TODO
def ANLS_W(W, X, H, iterations=16, tol=None, eps=None):
    W = W.copy()
    D = W.shape[0]

    mask = W > 0

    for k in range(iterations):
        H = _nnls_gram(X, W, tol, H0=H)

        if k < iterations - 1:
            for d in range(D):
                tmp = mask[d, :]

                W[d, :] = 0
                W[d, tmp] = nnls_vector(X[d, :], H[tmp, :].T, tol)

    return H, W


BASIS_UPDATES = {
    "multiplicative" : multiplicative, 
    "ANLS": ANLS,
}

W_UPDATES = {
    "multiplicative": multiplicative, 
    "ANLS": ANLS_W
}