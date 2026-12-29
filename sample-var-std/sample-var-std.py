import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """

    x = np.asarray(x)
    _x = np.mean(x)
    n = x.shape[0]

    s2 = np.sum((x - _x) ** 2) / (n - 1)
    s = np.sqrt(s2)

    return {
        "variance": s2,
        "standard_deviation": s,
    }