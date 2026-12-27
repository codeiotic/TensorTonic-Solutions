import numpy as np

def matrix_trace(A: list) -> float:
    """
    Returns the trace as a float.
    """
    # numpy way -> np.trace(A)
    
    ans = 0.0

    for i in range(len(A)):
        ans += A[i][i]

    return ans
    