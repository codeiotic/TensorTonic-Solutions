import numpy as np

def decision_tree_split(X: list, y: list) -> list:
    """
    Returns the best feature index and threshold.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    n_samples, n_features = X.shape

    _, y_inv = np.unique(y, return_inverse=True)
    n_classes = y_inv.max() + 1
    
    total_counts = np.bincount(y_inv, minlength=n_classes)

    best_score = -1.0
    best_feat = 0
    best_thresh = 0.0

    row_idx = np.arange(n_samples)
    n_left_all = np.arange(1, n_samples, dtype=np.float64)
    n_right_all = n_samples - n_left_all

    for feat in range(n_features):
        order = np.argsort(X[:, feat])
        x_sorted = X[order, feat]
        y_sorted = y_inv[order]

        valid = x_sorted[:-1] != x_sorted[1:]
        if not np.any(valid):
            continue

        one_hot = np.zeros((n_samples, n_classes), dtype=np.float64)
        one_hot[row_idx, y_sorted] = 1.0
        left_counts = np.cumsum(one_hot, axis=0)[:-1][valid]
        right_counts = total_counts - left_counts

        n_left = n_left_all[valid]
        n_right = n_right_all[valid]

        scores = (
            np.sum(left_counts ** 2, axis=1) / n_left
            + np.sum(right_counts ** 2, axis=1) / n_right
        )

        idx = int(np.argmax(scores))
        if scores[idx] > best_score + 1e-12:
            best_score = scores[idx]
            best_feat = feat
            valid_indices = np.flatnonzero(valid)
            split_pos = valid_indices[idx]
            best_thresh = float(0.5 * (x_sorted[split_pos] + x_sorted[split_pos + 1]))

    return [int(best_feat), best_thresh]