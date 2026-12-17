import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here
    w = np.zeros(X.shape[1], dtype=float)
    b = 0.0

    for step in range(steps):
        z = X @ w + b
        p = _sigmoid(z)
        err = p - y
        
        # _loss = -1.0 * (y * np.log(p)) + ((1 - y) * np.log(1 - p))
    
        # n = _loss.shape[0]
        # loss = np.sum(_loss) / n

        n = y.shape[0]
        loss_der_w = (X.T @ err) / n
    
        loss_der_b = np.mean(err)
    
        w = w - (lr * loss_der_w)
        b = b - (lr * loss_der_b)

        # print(f"Step: {step}, Loss: {loss} \n")

    return w, b