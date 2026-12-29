import numpy as np

def percentiles(x: list, q: list) -> np.ndarray:
    """
    Returns a NumPy array of percentiles.
    """

    x = np.sort(np.asarray(x))
    q = np.asarray(q)

    n = x.shape[0]

    r = 0.01 * q * (n - 1)

    l = np.floor(r).astype(int)
    u = np.ceil(r).astype(int)
    w = r - l

    P = ((1 - w) * (x[l])) + (w * x[u]) # fancy indexing ts

    return P
    