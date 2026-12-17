import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    z = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, d = X.shape

    w = np.zeros(d, dtype=float)
    b = 0.0
    X_T = X.T
    scale = lr / n

    for _ in range(steps):
        z = X @ w + b
        p = _sigmoid(z)
        err = p - y
        
        # _loss = -1.0 * (y * np.log(p)) + ((1 - y) * np.log(1 - p))
    
        # n = _loss.shape[0]
        # loss = np.sum(_loss) / n

        # loss_der_w = (X.T @ err) / n
        # loss_der_b = np.mean(err)
    
        w -= scale * (X_T @ err)
        b -= scale * err.sum()

        # print(f"Step: {step}, Loss: {loss} \n")

    return w, b