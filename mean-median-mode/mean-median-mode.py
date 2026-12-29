from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """

    x = np.asarray(x)

    mean = np.mean(x)
    median = np.median(x)

    v, c = np.unique(x, return_counts=True)
    mode = v[np.argmax(c)]

    return {
        "mean": mean,
        "median": median,
        "mode": mode,
    }