import numpy as np

def kfold_split(N: int, k: int, shuffle: bool = True, seed: int = 0) -> list:
    """
    Returns a list of dictionaries with train_idx and val_idx.
    """

    if shuffle:
        indices = np.random.default_rng(seed).permutation(N)
    else:
        indices = np.arange(N)

    folds = np.array_split(indices, k)

    splits = []

    for i in range(k):
        val_idx = folds[i]
        train_idx = np.concatenate(folds[:i] + folds[i + 1:])

        splits.append({
            "train_idx": train_idx,
            "val_idx": val_idx,
        })

    return splits