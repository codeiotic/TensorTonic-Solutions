import numpy as np

def covariance_matrix(X: list) -> np.ndarray:
    """
    Returns the covariance matrix as a NumPy array.
    """
    X = np.asarray(X)
    n, m = X.shape
    
    Xc = X - np.mean(X, axis=0)

    Sigma = (Xc.T @ Xc) / (n - 1)

    return Sigma