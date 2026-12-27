import numpy as np

def euclidean_distance(x: list, y: list) -> float:
    """
    Returns the Euclidean distance as a Python float.
    """
    # numpy way -> np.linalg.norm(x, y)

    ans = 0.0
    
    for i in range(len(x)):
       ans += (x[i] - y[i]) ** 2

    return ans ** 0.5