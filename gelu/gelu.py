import math
import numpy as np

def gelu(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """

    erf = np.vectorize(math.erf)
    x = np.asarray(x)

    val = (x / 2) * (1 + erf(x / np.sqrt(2)))

    return val