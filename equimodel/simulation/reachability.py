import numpy as np
from scipy.spatial.transform import Rotation

from .signals import smooth
from .support_face_placement import PROTOCOL, wrist_pose_for_face


def action_for_pose(normal, hand, vertices, plane, xy, yaw):
    if np.linalg.norm(hand @ normal - [0.0, 0.0, 1.0]) > 1e-12:
        base = wrist_pose_for_face(normal, hand, vertices, plane, xy)
        if yaw == 0.0:
            return base
        target = np.asarray(base["R_world_tcp"])
    else:
        target = Rotation.from_rotvec([np.pi, 0.0, 0.0]).as_matrix() @ hand
    target = Rotation.from_rotvec([0.0, 0.0, np.deg2rad(yaw)]).as_matrix() @ target
    np.testing.assert_allclose(target @ normal, [0.0, 0.0, -1.0], atol=1e-9)
    return dict(
        spin_world_rad=Rotation.from_matrix(target @ hand.T).as_rotvec().tolist(),
        R_world_tcp=target.tolist(),
        nominal_touch_tcp_m=np.r_[xy, plane + (vertices @ normal).max()].tolist(),
        protocol=PROTOCOL,
    )


def approach_stages(hand, start, reference, target, points, action, plane, gap):
    # These are samples of the unmodified common controller's airborne Cartesian trajectory.
    # Its later force-controlled descent has a vertical path down to the selected CAD plane.
    spin = np.asarray(action["spin_world_rad"])
    actual_turn = Rotation.from_matrix(target @ reference.T).as_rotvec()
    final = np.asarray(action["nominal_touch_tcp_m"])
    stages = []
    intervals = max(8, int(np.ceil(1.5 * np.linalg.norm(actual_turn) / np.deg2rad(8.0))))
    for i in range(1, intervals + 1):
        fraction = i / intervals
        elapsed = round(1200 * fraction)
        alpha = smooth(elapsed / 1200)
        expected = Rotation.from_rotvec(alpha * spin).as_matrix() @ hand
        actual = Rotation.from_rotvec(alpha * actual_turn).as_matrix() @ reference
        height = -(points @ expected[2]).min()
        pose = np.r_[final[:2], plane + height + gap[elapsed]]
        stages.append((pose, actual, 1.2 / intervals))
    stages.append((final, target, 1.0))
    return stages
