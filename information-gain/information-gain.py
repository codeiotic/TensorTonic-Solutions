import numpy as np
from collections import Counter

def information_gain(y: list, split_mask: list) -> float:
    """
    Returns the information gain as a float.
    """
    y = np.asarray(y)
    split_mask = np.asarray(split_mask)

    true_y = y[split_mask]
    false_y = y[~split_mask]

    N = len(y)
    N_L = len(true_y)
    N_R = len(false_y)
    
    total_counter = Counter(y)
    true_counter = Counter(true_y)
    false_counter = Counter(false_y)
    H = 0.0
    H_L = 0.0
    H_R = 0.0

    for item, ct in total_counter.items():
        prob = 1.0
        if N != 0: 
            prob = ct / N
        H -= prob * np.log2(prob)

    for item, ct in true_counter.items():
        prob = 1.0
        if N_L != 0: 
            prob = ct / N_L
        H_L -= prob * np.log2(prob)

    for item, ct in false_counter.items():
        prob = 1.0
        if N_R != 0: 
            prob = ct / N_R
        H_R -= prob * np.log2(prob)

    if N_L != 0 and N_R != 0:
        IG = H - (N_L * H_L / N) - (N_R * H_R / N)
    else:
        IG = 0

    return IG