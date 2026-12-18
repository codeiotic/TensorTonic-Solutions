import numpy as np

def ridge_regression(X: list, y: list, lam: float) -> list:
    """
    Returns the ridge-regression weight vector.
    """
    # Write code here
    X = np.asarray(X)
    n, d = X.shape
    XTX = X.T @ X
    XTXLI = XTX + (lam * np.identity(d))
    inv = np.linalg.inv(XTXLI)
    w = (inv @ X.T) @ y

    return w