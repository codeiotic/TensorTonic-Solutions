import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    _i = len(A)
    _j = max(len(col) for col in A)

    B = np.zeros([_j, _i])

    for i in range(_i):
        for j in range(_j):
            B[j][i] = A[i][j]

    return np.asarray(B)
