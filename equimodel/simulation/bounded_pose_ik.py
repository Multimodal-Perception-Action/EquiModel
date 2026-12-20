import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def retry(device, xyz, target, ramp, command, error):
    if not str(error).startswith("Continuous target IK failed:"):
        raise error
    guide = device.guide
    pos, ang = (0.0006, 0.01) if guide is not None else (0.0001, 0.001)
    old = device.goal_q.copy()
    lower = np.maximum(device.model.jnt_range[:7, 0], old - 0.085)
    upper = np.minimum(device.model.jnt_range[:7, 1], old + 0.085)

    def residual(q):
        device.data.qpos[:7] = q
        mj.mj_forward(device.model, device.data)
        r = device.data.site_xmat[device.tcp].reshape(3, 3)
        return np.r_[
            (xyz - device.data.site_xpos[device.tcp]) / pos,
            Rotation.from_matrix(target @ r.T).as_rotvec() / ang,
        ]

    seed = np.clip(device.data.qpos[:7], lower, upper)
    out = least_squares(residual, seed, bounds=(lower, upper), max_nfev=48)
    e = residual(out.x)
    if max(np.linalg.norm(e[:3]), np.linalg.norm(e[3:])) >= 1.0:
        raise error
    try:
        if guide is None:
            device.goal_q = out.x.copy()
        else:
            device.guide = dict(guide, phase=np.array([0.0, 2.0]), q=np.array([out.x, out.x]))
        return command(xyz, target, ramp)
    except Exception:
        device.goal_q = old
        raise
    finally:
        device.guide = guide
