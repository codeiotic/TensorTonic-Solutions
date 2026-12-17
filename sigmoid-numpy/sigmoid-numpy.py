import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    inp = np.asarray(x, dtype=float)
    ans = 1.0 / (1.0 + np.exp(-inp))

    return ans
        