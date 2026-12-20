import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def conv2d(x: list, W: list, b: list) -> np.ndarray:
    """
    Returns the convolved batch as a floating-point NumPy array.
    """
    # Write code here
    x = np.asarray(x, dtype=float)
    W = np.asarray(W, dtype=float)
    b = np.asarray(b, dtype=float)

    _, _, k_h, k_w = W.shape

    windows = sliding_window_view(x, (k_h, k_w), axis=(2, 3))
    out = np.einsum('nchwuv,ocuv->nohw', windows, W)

    return out + b[None, :, None, None]