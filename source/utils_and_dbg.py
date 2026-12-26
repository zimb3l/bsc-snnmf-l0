from enum import IntEnum
from numbers import Integral, Real
import math
import numpy as np
import warnings

class Status(IntEnum):
    ### OK
    OK = 0

    ### ERRORS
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
    INVALID_X_DIMENSION = 15
    INVALID_W_NUMERIC = 16
    INVALID_W_DIMENSION = 17
    INVALID_W_EMPTY = 18
    INVALID_W_FINITE = 19
    INVALID_XW_ROWS = 20
    INVALID_WARM_START = 21
    INVALID_INIT = 22
    INVALID_SPARSE_CODER = 23
    INVALID_BASIS_UPDATE = 24
    INVALID_CODING_UPDATE = 25

    ### WARNINGS
    WARN_TRIVIAL_SOLUTION = 67
    WARN_MAX_ITER = 68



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

        case Status.INVALID_W_NUMERIC:
            raise ValueError(f"Exited with status code {status_code}: W must be numeric")
        case Status.INVALID_W_DIMENSION:
            raise ValueError(f"Exited with status code {status_code}: W must be a vector or D x K matrix, got array of shape {value}")
        case Status.INVALID_W_EMPTY:
            raise ValueError(f"Exited with status code {status_code}: W must have D, K > 0, got D = {value[0]}, K = {value[1]}")
        case Status.INVALID_W_FINITE:
            raise ValueError(f"Exited with status code {status_code}: W must contain only finite values, got {value} wrong entries")

        case Status.INVALID_XW_ROWS:
            raise ValueError(f"Exited with status code {status_code}: W must have as many rows as X, got D(W): {value[0]}, D(X): {value[1]}")

        case Status.INVALID_WARM_START:
            raise ValueError(f"Exited with status code {status_code}: warm_start must be True or False, got {value!r}")

        case Status.INVALID_INIT:
            raise ValueError(f"Exited with status code {status_code}: Expected one of {INITS}, got {value!r}")

        case Status.INVALID_SPARSE_CODER:
            raise ValueError(f"Exited with status code {status_code}: unknown sparse coder: {value!r}")
        case Status.INVALID_BASIS_UPDATE:
            raise ValueError(f"Exited with status code {status_code}: unknown basis update: {value!r}")
        case Status.INVALID_CODING_UPDATE:
            raise ValueError(f"Exited with status code {status_code}: unknown coding update: {value!r}")
        
        case _:
            raise ValueError(f"Unknown status code {status_code}")


def warning(status_code: int, value=None):
    match status_code:
        case Status.WARN_TRIVIAL_SOLUTION:
            warnings.warn(f"Warning status code {status_code}: K = {value[0]} >= N = {value[1]}, "
                          f"returning the trivial exact solution (each sample is its own atom)", stacklevel=3)
        case Status.WARN_MAX_ITER:
            warnings.warn(f"Warning status code {status_code}: iteration limit max_iter = {value} reached, "
                          f"result may not be optimal", stacklevel=3)
        case _:
            raise ValueError(f"Unknown status code {status_code}")


def check_coder(sparse_coder):
    from .sparse_coding import SPARSE_CODERS
    if not isinstance(sparse_coder, str) or sparse_coder not in SPARSE_CODERS:
        error(Status.INVALID_SPARSE_CODER, sparse_coder)
    return SPARSE_CODERS[sparse_coder]

INITS = ("random", "data")

def check_init(init):
    if not isinstance(init, str) or init not in INITS:
        error(Status.INVALID_INIT, init)
    return init
    
def check_basis(basis_update):    
    from .updates import BASIS_UPDATES
    if not isinstance(basis_update, str) or basis_update not in BASIS_UPDATES:
        error(Status.INVALID_BASIS_UPDATE, basis_update)
    return BASIS_UPDATES[basis_update]

def check_W_updates(W_update):
    from .updates import W_UPDATES
    if not isinstance(W_update, str) or W_update not in W_UPDATES:
        error(Status.INVALID_CODING_UPDATE, W_update)
    return W_UPDATES[W_update]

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

def valid_W(W):
    try:
        if np.iscomplexobj(W):
            raise TypeError
        
        W = np.asarray(W, dtype=float)

    except (TypeError, ValueError):
        error(Status.INVALID_W_NUMERIC)

    if is_vector(W):
        W = W.reshape(-1, 1)
    elif not is_matrix(W):
        error(Status.INVALID_W_DIMENSION, W.shape)

    if W.size == 0:
        error(Status.INVALID_W_EMPTY, W.shape)

    if not np.isfinite(W).all():
        error(Status.INVALID_W_FINITE, int((~np.isfinite(W)).sum()))

    return W

def valid_X_W(X, W):
    X = valid_X(X)
    W = valid_W(W)

    if W.shape[0] != X.shape[0]:
        error(Status.INVALID_XW_ROWS, (W.shape[0], X.shape[0]))

    return X, W

def valid_nmf_l0_w_input(X, K, L, tolerance, iterations, update_iterations, epsilon):
    X = valid_nmf_X(X)
    L = valid_L(L)
    K = valid_K(K)
    tolerance = valid_tolerance(tolerance)
    iterations = valid_iterations(iterations)
    update_iterations = valid_update_iterations(update_iterations)
    epsilon = valid_epsilon(epsilon)

    return X, K, L, tolerance, iterations, update_iterations, epsilon

def valid_nmf_l0_h_input(X, K, L, tolerance, iterations, basis_update_iterations):
    X = valid_nmf_X(X)
    K = valid_K(K)
    L = valid_L(L)
    tolerance = valid_tolerance(tolerance)
    iterations = valid_iterations(iterations)
    basis_update_iterations = valid_update_iterations(basis_update_iterations)

    return X, K, L, tolerance, iterations, basis_update_iterations

def valid_coder_input(X, W, L, tolerance):
    X, W = valid_X_W(X, W)
    L = valid_L(L)
    tolerance = valid_tolerance(tolerance)

    return X, W, L, tolerance

def valid_warm_start(warm_start):
    if not isinstance(warm_start, (bool, np.bool_)):
        error(Status.INVALID_WARM_START, warm_start)
    return bool(warm_start)