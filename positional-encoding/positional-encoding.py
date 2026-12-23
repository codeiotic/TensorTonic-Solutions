import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here
    arr = np.zeros((seq_len, d_model))
    positions = np.arange(seq_len)[:, None]

    even_idx = np.arange(0, d_model, 2)
    inv_freq = np.exp(even_idx * (-np.log(base) / d_model))

    angles = positions * inv_freq

    arr[:, 0::2] = np.sin(angles)
    arr[:, 1::2] = np.cos(angles[:, :d_model // 2])

    return arr