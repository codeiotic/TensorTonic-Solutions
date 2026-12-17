from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    x = np.asarray(x)
    freq = Counter(x)
    return {
        "mean": x.mean(),
        "median": np.median(x),
        "mode": freq.most_common(1)[0][0],
    }