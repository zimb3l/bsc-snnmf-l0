from enum import IntEnum

class Status(IntEnum):
    OK = 0
    DIMENSION_ERROR = 67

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

def error(status_code: int = 0):
    match status_code:
        case Status.OK:
            print(f"Exited with status code {status_code}")
        case Status.DIMENSION_ERROR:
            raise ValueError(f"Exited with status code {status_code}: Input is not a Vector or Matrix")
        case _:
            raise ValueError(f"Unknown status code")
        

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