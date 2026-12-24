import numpy as np
from collections import Counter

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    
    entropy = 0.0
    count = Counter(y)

    for label, c in count.items():
        prob = c / len(y)
        entropy -= (prob * np.log2(prob))

    return entropy