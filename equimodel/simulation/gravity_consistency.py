import numpy as np
from scipy.spatial.transform import Rotation


def identify(scan):
    from .load_registered_surface import skew, static_presentation

    original = static_presentation(scan)
    axis = np.vstack([f for f, _ in original])
    masses = np.linalg.norm(axis, axis=1)
    weight = np.median(masses)
    if weight <= 0.0:
        return None
    A = np.vstack([-skew(f) for f in axis])
    _, _, rank, singular = np.linalg.lstsq(
        A, np.concatenate([m for _, m in original]), rcond=1.0e-6
    )
    if rank == 3 and max(abs(masses - weight)) < 0.04 * weight:
        return None
    x = scan["air_history"]
    vectors = []
    moments = []
    errors = []
    for i in range(0, len(x) - 9, 10):
        block = x[i : i + 10]
        rot = Rotation.from_quat(block[:, [5, 6, 7, 4]]).mean().as_matrix()
        f = block[:, -6:-3]
        m = block[:, -3:]
        error = float(np.mean(np.linalg.norm(f - [0.0, 0.0, weight], axis=1)) / weight)
        errors.append(error)
        vectors.append(rot.T @ np.array([0.0, 0.0, weight]))
        moments.append(rot.T @ m.mean(0))
    good = np.flatnonzero(np.array(errors) < 0.02)
    if len(good) < 3:
        return None
    forces = np.asarray(vectors)[good]
    torque = np.asarray(moments)[good]
    design = np.array([-skew(f) for f in forces])
    weights = np.ones(len(good))
    for _ in range(5):
        multiplier = np.sqrt(weights)
        center, _, rank, sing = np.linalg.lstsq(
            (design * multiplier[:, None, None]).reshape(-1, 3),
            (torque * multiplier[:, None]).ravel(),
            rcond=1.0e-3,
        )
        if rank != 3 or sing[-1] / sing[0] < 0.015:
            return None
        res = np.linalg.norm(design @ center - torque, axis=1)
        scale = max(float(np.median(res)), weight * float(scan["depth_unit"]))
        weights = np.minimum(1.0, scale / np.maximum(res, 1.0e-15))
    return center
