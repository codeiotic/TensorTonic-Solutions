import numpy as np

def matrix_inverse(A: list) -> np.ndarray | None:
    """
    Returns the inverse as a NumPy array, or None.
    """

    A = np.asarray(A, dtype=float)
    n, m = A.shape

    AI = np.hstack([A.copy(), np.eye(n, dtype=float)])

    for i in range(n):
        r = i + np.argmax(np.abs(AI[i:, i]))

        if abs(AI[r, i]) < 1e-12:
            return None

        if r != i:
            AI[[i, r]] = AI[[r, i]]

        AI[i] /= AI[i, i]

        fact = AI[:, i:i + 1].copy()
        fact[i] = 0.0
        AI -= fact * AI[i]

    return AI[:, n:]