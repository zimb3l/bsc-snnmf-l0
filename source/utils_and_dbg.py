from enum import IntEnum
from numbers import Integral, Real
import math
import numpy as np

class Status(IntEnum):
    OK = 0
    INVALID_L = 3
    INVALID_ITERATIONS = 4
    INVALID_UPDATE_ITERATIONS = 5
    INVALID_MAX_ITER = 6
    INVALID_K = 7
    INVALID_TOLERANCE = 8
    INVALID_EPSILON = 9
    INVALID_X_NUMERIC = 10
    INVALID_X_EMPTY = 11
    INVALID_X_FINITE = 12
    INVALID_X_NEGATIVE = 13
    INVALID_X_ZERO = 14
    INVALID_X_DIMENSION = 67

def foo():
    print("foo!\n")

def bar():
    print("bar!\n")

def is_matrix(M):
    dim = M.ndim
    return dim == 2

def is_vector(M):
    dim = M.ndim
    return dim == 1

def error(status_code: int = 0, value = None):
    match status_code:
        case Status.OK:
            print(f"Exited with status code {status_code}")
        case Status.INVALID_L:
            raise ValueError(f"Exited with status code {status_code}: L must be an integer >= 1, got {value!r}")
        case Status.INVALID_ITERATIONS:
            raise ValueError(f"Exited with status code {status_code}: Iteration count must be an integer >= 1, got {value!r}")
        case Status.INVALID_UPDATE_ITERATIONS:
            raise ValueError(f"Exited with status code {status_code}: Update iteration count must be an integer >= 1, got {value!r}")
        case Status.INVALID_MAX_ITER:
            raise ValueError(f"Exited with status code {status_code}: Maximum iteration count must be None or an integer >= 1, got {value!r}")
        case Status.INVALID_K:
            raise ValueError(f"Exited with status code {status_code}: K must be an integer >= 1, got {value!r}")
        case Status.INVALID_TOLERANCE:
            raise ValueError(f"Exited with status code {status_code}: Tolerance must be None or finite real number >= 0, got {value!r}")
        case Status.INVALID_EPSILON:
            raise ValueError(f"Exited with status code {status_code}: Epsilon must be finite number and >0, got {value!r}")

        case Status.INVALID_X_NUMERIC:
            raise ValueError(f"Exited with status code {status_code}: X must be numeric")
        case Status.INVALID_X_DIMENSION:
            raise ValueError(f"Exited with status code {status_code}: X must be a vector or D x N matrix, got array of shape {value}")
        case Status.INVALID_X_EMPTY:
            raise ValueError(f"Exited with status code {status_code}: X must have D, N > 0, got D = {value[0]}, N = {value[1]}")
        case Status.INVALID_X_FINITE:
            raise ValueError(f"Exited with status code {status_code}: X must contain only finite values, got {value} wrong entries")
        case Status.INVALID_X_NEGATIVE:
            raise ValueError(f"Exited with status code {status_code}: X must not contain negative values, got {value} negative values")
        case Status.INVALID_X_ZERO:
            raise ValueError(f"Exited with status code {status_code}: X must contain entries other than 0")

        case _:
            raise ValueError(f"Unknown status code {status_code}")
        

def check_coder(sparse_coder):
    from .sparse_coding import SPARSE_CODERS
    try:
        coder_fn = SPARSE_CODERS[sparse_coder]
    except KeyError:
        raise ValueError(f"unknown sparse coder: {sparse_coder!r}") from None
    return coder_fn
    
def check_basis(basis_update):    
    from .updates import BASIS_UPDATES
    try:
        update_fn = BASIS_UPDATES[basis_update]
    except KeyError:
        raise ValueError(f"unknown basis update: {basis_update!r}") from None
    return update_fn

def check_W_updates(W_update):
    from .updates import W_UPDATES
    try:
        update_fn = W_UPDATES[W_update]
    except KeyError:
        raise ValueError(f"unknown coding update: {W_update!r}") from None
    return update_fn

def _is_positive_int(x):
    return not isinstance(x, bool) and isinstance(x, Integral) and x >= 1

def valid_L(L):
    if not _is_positive_int(L):
        error(Status.INVALID_L, L)
    return L

def valid_iterations(iterations):
    if not _is_positive_int(iterations):
        error(Status.INVALID_ITERATIONS, iterations)
    return iterations

def valid_update_iterations(iterations):
    if not _is_positive_int(iterations):
        error(Status.INVALID_UPDATE_ITERATIONS, iterations)
    return iterations

def valid_K(K):
    if not _is_positive_int(K):
        error(Status.INVALID_K, K)
    return K

def valid_max_iter(max_iter):
    if max_iter is None:
        return max_iter
    if not _is_positive_int(max_iter):
        error(Status.INVALID_MAX_ITER, max_iter)
    return max_iter

def valid_tolerance(tol):
    if tol is None:
        return tol
    if isinstance(tol, bool) or not isinstance(tol, Real) or not math.isfinite(tol) or tol < 0:
        error(Status.INVALID_TOLERANCE, tol)
    return tol

def valid_epsilon(eps):
    if isinstance(eps, bool) or not isinstance(eps, Real) or not math.isfinite(eps) or eps <= 0:
        error(Status.INVALID_EPSILON, eps)
    return eps

def valid_X(X):

    try:
        if np.iscomplexobj(X):
            raise TypeError
        
        X = np.asarray(X, dtype=float)

    except (TypeError, ValueError):
        error(Status.INVALID_X_NUMERIC)

    if is_vector(X):
        X = X.reshape(-1, 1)
    elif not is_matrix(X):
        error(Status.INVALID_X_DIMENSION, X.shape)

    if X.size == 0:
        error(Status.INVALID_X_EMPTY, X.shape)

    if not np.isfinite(X).all():
        error(Status.INVALID_X_FINITE, int((~np.isfinite(X)).sum()))

    return X

def valid_nmf_X(X):
    X = valid_X(X)

    if (X < 0).any():
        error(Status.INVALID_X_NEGATIVE, int((X < 0).sum()))

    if not X.any():
        error(Status.INVALID_X_ZERO)

    return X