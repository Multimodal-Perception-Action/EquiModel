import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


def arm_can_reach(model, q, start, hand, stages):
    d = mj.MjData(model)
    d.qpos[:9] = q
    tcp = model.site("tcp").id
    table = model.geom("worktable").id
    held = model.geom("held_optical_shell").id
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for xyz, orient, _ in stages:
        delta = Rotation.from_matrix(orient @ hand.T).as_rotvec()
        for a in np.linspace(0.0, 1.0, 9)[1:]:
            goal = start + a * (xyz - start)
            R = Rotation.from_rotvec(a * delta).as_matrix() @ hand
            for _ in range(55):
                mj.mj_forward(model, d)
                diff = goal - d.site_xpos[tcp]
                err = Rotation.from_matrix(R @ d.site_xmat[tcp].reshape(3, 3).T).as_rotvec()
                if np.linalg.norm(diff) < 0.0006 and np.linalg.norm(err) < 0.01:
                    break
                mj.mj_jacSite(model, d, jp, jr, tcp)
                J = np.vstack([jp[:, :7], jr[:, :7]])
                dq = J.T @ np.linalg.solve(J @ J.T + 0.0001 * np.eye(6), np.r_[diff, err])
                d.qpos[:7] = np.clip(
                    d.qpos[:7] + np.clip(dq, -0.085, 0.085), *model.jnt_range[:7].T
                )
            else:
                return False
            for collision in d.contact:
                pair = {collision.geom1, collision.geom2}
                if pair == {table, held}:
                    if collision.dist < -0.0007:
                        return False
                elif collision.dist <= 0.0:
                    return False
        start, hand = xyz, orient
    return True
