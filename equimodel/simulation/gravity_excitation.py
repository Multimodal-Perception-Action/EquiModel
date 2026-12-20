import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def target(scan):
    from .coverage_probe import views
    from .equipment import collision_robot, observed_table
    from .kinematics import arm_can_reach
    from .load_registered_surface import skew, static_presentation

    W = static_presentation(scan)
    axis = np.array([f / np.linalg.norm(f) for f, _ in W])
    design = np.vstack([-skew(f) for f in axis])
    singular = np.linalg.svd(design, compute_uv=False)
    if singular[-1] > 0.015 * singular[0]:
        return None
    points = np.vstack(views(scan)[0])
    if len(points) < 4:
        raise ValueError("Insufficient visible surface for gravity excitation")
    desk = observed_table(scan)
    vertices = points[ConvexHull(points).vertices]
    robot = collision_robot(vertices, desk)
    k = scan["air_history"][-1]
    p = k[26:29]
    R = Rotation.from_quat(k[[30, 31, 32, 29]]).as_matrix()
    for angle in (12.0, 6.0, 3.0):
        for theta in np.arange(8) * np.pi / 4.0:
            lateral = np.array([np.cos(theta), np.sin(theta), 0.0])
            S = Rotation.from_rotvec(np.deg2rad(angle) * lateral).as_matrix() @ R
            if arm_can_reach(
                robot, k[8:17], k[1:4], scan["frame_R"][-1], [(p, S, 1.0), (p, R, 1.0)]
            ):
                return p, R, S
    return None


def collect(st, origin, trace, mode):
    from .acquisition import _collect
    from .support_presentation import capture_roundtrip

    result = _collect(st, origin, trace, mode)
    _, scan, air, diag, settings = result
    if diag["sensor_failure"] or mode != "multi":
        return result
    move = target(scan)
    if move is None:
        return result
    packet, air, valid = capture_roundtrip(st, scan, trace, move)
    failure = None if valid else ("refused", "Gravity presentation did not remain suspended")
    return (
        st,
        packet,
        air,
        dict(
            diag,
            acquisition_s=float(st.d.time - trace.t0),
            acquisition_rows=trace.rows(),
            sensor_failure=failure,
        ),
        settings,
    )
