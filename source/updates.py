from .nnls import nnls

# TODO
def multiplicative(W, X, H, iterations=7, eps=1e-12):

    # eps included to prevent div by 0

    for _ in range(iterations):
        H = H * ( (W.T @ X) / (W.T @ W @ H + eps) )
        W = W * ( (X @ H.T) / (W @ H @ H.T + eps) )

    return H, W

# TODO
def ANLS(W, X, H, iterations=10 ,tol=None):
    P = H > 0
    N = X.shape[1]

    for _ in range(iterations):
        W = nnls(X.T, H.T, tol).T

        for j in range(N):
            S = P[:, j]
            H[:, j] = 0
            H[S, j] = nnls(X[:, j], W[:, S], tol)
    return H, W

    

BASIS_UPDATES = {
    "multiplicative" : multiplicative, 
    "ANLS": ANLS
}