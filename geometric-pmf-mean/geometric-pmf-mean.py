import numpy as np

def geometric_pmf_mean(k: list, p: float) -> dict:
    """
    Returns a dictionary with pmf and mean.
    """
    k = np.asarray(k)
    
    p_x_at_k = ((1 - p) ** (k - 1)) * p
    e_x = 1.0 / p
    
    return {
        "pmf": p_x_at_k,
        "mean": e_x,
    }