import numpy as np

def manhattan_distance(x: list, y: list) -> float:
    """
    Returns the Manhattan distance as a Python float.
    """
    # numpy way -> np.sum(np.abs(x - y))

    ans = 0.0

    for i in range(len(x)):
        ans += abs(x[i] - y[i])

    return ans