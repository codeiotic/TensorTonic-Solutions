import numpy as np

def gini_impurity(y_left: list, y_right: list) -> float:
    """
    Returns the impurity as a float.
    """
    N_l = len(y_left)
    N_r = len(y_right)
    N = N_l + N_r
    
    _, counts_left = np.unique(y_left, return_counts=True)
    _, counts_right = np.unique(y_right, return_counts=True)

    prob_left = 0
    prob_right = 0

    if N_l != 0:
        prob_left = counts_left / N_l

    if N_r != 0:
        prob_right = counts_right / N_r

    G_left = 1.0 - np.sum(prob_left ** 2)
    G_right = 1.0 - np.sum(prob_right ** 2)

    G_split = (N_l * G_left) + (N_r * G_right)

    if N != 0:
        return float(G_split / N)
    else:
        return float(0.0)