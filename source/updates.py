from .nnls import _nnls_gram, nnls_gram_vector
import numpy as np

def multiplicative(W, X, H, iterations, tol=None, eps=1e-12, warm_start=None):
        
    tiny = np.finfo(float).tiny

    for _ in range(iterations):

        numerator_H = W.T @ X
        denominator_H = W.T @ W @ H
        H = H * ( numerator_H / (denominator_H + max(eps * numerator_H.max(), tiny)) )

        numerator_W = X @ H.T
        denominator_W = W @ H @ H.T
        W = W * ( numerator_W / (denominator_W + max(eps * numerator_W.max(), tiny)) )

    return H, W

def ANLS(W, X, H, iterations, tol=None, eps=None, warm_start=True):
    H = H.copy()
    P = H > 0
    D, N = X.shape

    x_max = np.abs(X).max(axis=0)

    for _ in range(iterations):

        if warm_start:
            H0 = W.T
        else:
            H0 = None

        W = _nnls_gram(X.T, H.T, tol, H0).T

        G = W.T @ W
        B = W.T @ X

        column_sum = np.abs(W).sum(axis=0)

        for j in range(N):
            S = P[:, j]

            if warm_start:
                h0 = H[S, j]
            else:
                h0 = None

            if not S.any():
                continue

            if tol is None:
                t = 10 * np.finfo(float).eps * max(D, S.sum()) * column_sum[S].max() * x_max[j]
            else:
                t = tol
            
            H[:, j] = 0
            H[S, j] = nnls_gram_vector(G[np.ix_(S, S)], B[S, j], t, h0)

    return H, W

# @TODO
def ANLS_W(W, X, H, iterations=16, tol=None, eps=None, warm_start=True):
    W = W.copy()
    D, N = X.shape
    mask = W > 0

    x_max = np.abs(X).max(axis=1)

    for k in range(iterations):

        if warm_start:
            H0 = H
        else:
            H0 = None

        H = _nnls_gram(X, W, tol, H0)

        if k < iterations - 1:

            G = H @ H.T
            B = H @ X.T

            row_sum = np.abs(H).sum(axis=1)

            for d in range(D):
                S = mask[d, :]

                if warm_start:
                    w0 = W[d, S]
                else:
                    w0 = None

                if not S.any():
                    continue

                if tol is None:
                    t = 10 * np.finfo(float).eps * max(N, S.sum()) * row_sum[S].max() * x_max[d]
                else:
                    t = None

                W[d, :] = 0
                W[d, S] = nnls_gram_vector(G[np.ix_(S, S)], B[S, d], t, w0)

    return H, W


BASIS_UPDATES = {
    "multiplicative" : multiplicative, 
    "ANLS": ANLS,
}

W_UPDATES = {
    "multiplicative": multiplicative, 
    "ANLS": ANLS_W
}