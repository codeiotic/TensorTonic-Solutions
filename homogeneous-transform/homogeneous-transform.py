import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """

    T = np.asarray(T)
    points = np.asarray(points)

    single = points.ndim == 1

    if single:
        points = points[None, :]

    ones = np.ones((points.shape[0], 1))
    points_h = np.hstack((points, ones))

    ans = (points_h @ T.T)[:, :3]

    return ans[0] if single else ans