import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    
    x = np.asarray(x)
    
    if rng is None:
        rng = np.random

    randoms = rng.random(x.shape)
    keep = randoms >= p

    drop = keep / (1.0 - p)
    out = x * drop

    return (out, drop)
    