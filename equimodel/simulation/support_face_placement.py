import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from .load_registered_surface import observe, static_presentation

PROTOCOL = "fixed_in_hand_horizontal_face_wrist_unload_v1"


def observe_held_workpiece(scan, *, center_from_wrist=True):
    """Identify the held surface, mass and fixed COM without constructing a forecast world."""
    points, center, plane = observe(scan, fixed_grasp=True, estimate_center=center_from_wrist)
    vertices = points[ConvexHull(points).vertices]
    if not center_from_wrist:
        raise ValueError("Wrist-based COM estimation is required")
    kin = scan["air_history"]
    stamp = float(scan["frame_t"][-1])
    if kin[-1, 0] > stamp or np.any(np.diff(kin[:, 0]) <= 0):
        raise ValueError("Airborne history must end at or before the final exposure")
    W = float(np.median([np.linalg.norm(f) for f, _ in static_presentation(scan)]))
    hand = scan["frame_R"][-1]
    tcp = scan["frame_tcp"][-1]
    return dict(
        points=points,
        vertices=vertices,
        center=center,
        plane=plane,
        W=W,
        width=float(scan["cloud_voxel_m"]),
        hand=hand,
        tcp=tcp,
        jaw=kin[-1, 15:17],
    )


def wrist_pose_for_face(normal, hand, vertices, plane, xy):
    """Material coordinates are registered to the returned TCP. Preserve the nearest yaw."""
    # Give the driver a canonical command for normals indistinguishable at floating-point precision.
    spin = np.round(spin_from_normal(normal, hand), decimals=12)
    rot = Rotation.from_rotvec(spin).as_matrix() @ hand
    offset = float(np.max(vertices @ normal))
    position = np.r_[xy, plane + offset]
    if not np.allclose(rot @ normal, [0.0, 0.0, -1.0], atol=1.0e-9):
        raise ValueError("Support normal was not brought to the table")
    if abs(np.min(vertices @ rot[2]) + position[2] - plane) > 1.0e-9:
        raise ValueError("Inverted pose does not seat the observed support plane")
    return dict(
        spin_world_rad=spin.tolist(),
        R_world_tcp=rot.tolist(),
        nominal_touch_tcp_m=position.tolist(),
        protocol=PROTOCOL,
    )


def support_margin(witnesses, center, normal):
    """Radius of projected load-line displacement that the measured support polygon tolerates."""
    tangent = (witnesses - center) @ tangent_frame(normal).T
    boundary = ConvexHull(tangent).equations
    return float(-np.max(boundary[:, 2]))


def spin_from_normal(n, hand):
    down = np.array([0.0, 0.0, -1.0])
    axis = np.cross(hand @ n, down)
    s = np.linalg.norm(axis)
    return axis * (np.arctan2(s, (hand @ n) @ down) / max(s, 1.0e-15))


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    size = np.linalg.norm(vector)
    if size < 1.0e-14:
        raise ValueError("A direction must be nonzero")
    return vector / size


def tangent_frame(n):
    x = unit(np.cross(n, np.eye(3)[np.argmin(abs(n))]))
    return np.vstack((x, np.cross(n, x)))


def margin(points, center, normal):
    if len(points) < 3:
        return 0.0
    try:
        return support_margin(points, center, normal)
    except QhullError:
        return 0.0  # A point or a line has no interior support area.


TOLERANCE_DEG = 0.05
