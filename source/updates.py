from .nnls import nnls
from .utils_and_dbg import foo

# TODO
def multiplicative(W, X, H, basis_update_iterations, eps=1e-12):

    # eps included to prevent div by 0

    for _ in range(basis_update_iterations):
        H = H * ( (W.T @ X) / (W.T @ W @ H + eps) )
        W = W * ( (X @ H.T) / (W @ H @ H.T + eps) )

    return H, W

def ANLS(W, X, H, basis_update_iterations, tol):
    P = H > 0
    N = X.shape[1]

    for _ in range(basis_update_iterations):
        W = nnls(X.T, H.T, tol).T

        for j in range(N):
            S = P[:, j]
            H[:, j] = 0
            H[S, j] = nnls(X[:, j], W[:, S], tol)
    return H, W

# @TODO
def ANLS_W(W, X, H, iterations=16, tol=None):
    foo()

    D, N = X.shape

    mask = W > 0

    for k in range(iterations):
        H = nnls(X, W, tol)
        if k < iterations - 1:
            for d in range(D):
                foo()


BASIS_UPDATES = {
    "multiplicative" : multiplicative, 
    "ANLS": ANLS,
}

CODING_UDATES = {
    "multiplicative": multiplicative, 
    "ANLS": ANLS_W
}