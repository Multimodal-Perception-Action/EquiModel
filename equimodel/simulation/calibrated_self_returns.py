import mujoco as mj
import numpy as np
from scipy.ndimage import label


def remove_arm_islands(mask, depth, K, origin, rotation, unit, joints, voxel):
    from .equipment import bare_robot

    components, count = label(mask == 1, structure=np.ones((3, 3)))
    if count < 2:
        return mask
    largest = 1 + np.bincount(components.ravel())[1:].argmax()
    y, x = np.nonzero((components > 0) & (components != largest))
    model = bare_robot()
    data = mj.MjData(model)
    data.qpos[:9] = joints
    mj.mj_forward(model, data)
    rays = (
        np.column_stack(((x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones(len(y))))
        @ rotation.T
    )
    norms = np.linalg.norm(rays, axis=1)
    geom = np.empty(len(y), dtype=np.int32)
    distance = np.empty(len(y))
    mj.mj_multiRay(
        model,
        data,
        origin,
        np.ascontiguousarray(rays / norms[:, None]).ravel(),
        None,
        True,
        -1,
        geom,
        distance,
        None,
        len(y),
        float(depth.max()) * unit * norms.max() + voxel,
    )
    arm = [model.body("link" + str(i)).id for i in range(8)]
    on_link = (geom >= 0) & np.isin(model.geom_bodyid[geom.clip(min=0)], arm)
    matched = on_link & (np.abs(distance / norms - depth[y, x] * unit) <= voxel)
    # Keep an entire island if any part of it is distinguishable from the arm.
    ambiguous = np.unique(components[y[~matched], x[~matched]])
    discard = matched & ~np.isin(components[y, x], ambiguous)
    if discard.any():
        mask = mask.copy()
        mask[y[discard], x[discard]] = 3
    return mask
