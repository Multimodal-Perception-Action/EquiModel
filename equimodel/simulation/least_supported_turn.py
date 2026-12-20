import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def search(scan, settings, prior):
    from .coverage_probe import views
    from .descent import gap_schedule
    from .equipment import bare_hand, collision_robot, observed_table
    from .joint_path import guarded_arm_path
    from .reachability import action_for_pose, approach_stages
    from .support_face_placement import margin, observe_held_workpiece

    obs = observe_held_workpiece(scan)
    raw = np.vstack(views(scan)[0])
    hull = ConvexHull(raw)
    points = raw[hull.vertices]
    center = obs["center"]
    unit, pitch = float(scan["depth_unit"]), float(scan["cloud_voxel_m"])
    pads = bare_hand()
    envelope = np.vstack(
        [
            pads.parts[0],
            *[
                part + opening * pads.axes[i]
                for i, part in enumerate(pads.parts[1:], 1)
                for opening in (obs["jaw"][i - 1], 0.036)
            ],
        ]
    )

    def describe(n):
        heights = points @ n
        top = heights.max()
        height = top - center @ n
        clearance = top - (envelope @ n).max()
        if height <= 0.0 or clearance <= unit:
            return None
        footprint = points[top - heights <= unit]
        radius = margin(footprint, center, n)
        if radius <= 0.0:
            return None
        barrier = radius * radius / (np.hypot(height, radius) + height)
        return float(height), float(barrier), float(clearance), float(radius)

    hand = obs["hand"]
    down = -hand[2]

    def excursion(n):
        axis = np.cross(n, down)
        sn = np.linalg.norm(axis)
        if sn < 1.0e-10:
            return 0.0 if n @ down > 0.0 else 2.0 * np.max(np.linalg.norm(points - center, axis=1))
        angle = np.arctan2(sn, np.dot(n, down))
        lever = np.max(np.linalg.norm(np.cross(points - center, axis / sn), axis=1))
        return float(2.0 * np.sin(angle / 2.0) * lever)

    prior_normal = -np.asarray(prior["action"]["R_world_tcp"])[2] if prior.get("action") else None
    old = describe(prior_normal) if prior_normal is not None else None
    old_travel = excursion(prior_normal) if old and old[1] >= unit else np.inf
    candidates = []
    for n in np.unique(hull.equations[:, :3].round(10), axis=0):
        n = n / np.linalg.norm(n)
        prop = describe(n)
        if prop is None:
            continue
        height, barrier, clearance, radius = prop
        travel = excursion(n)
        if barrier < unit or travel + pitch >= old_travel:
            continue
        candidates.append((int(travel / pitch), -barrier, travel, height, n, clearance, radius))
    candidates.sort(key=lambda x: x[:4])
    if not candidates:
        return prior
    hand, kin = obs["hand"], scan["air_history"][-1]
    xy = kin[26:28]
    desk = observed_table(scan)
    edges = np.asarray(desk["halfspaces"])
    robot = collision_robot(points, desk)
    startgap = obs["tcp"][2] - obs["plane"] + (obs["vertices"] @ hand[2]).min()
    schedule = gap_schedule(float(startgap), settings[2], settings[1])
    reference = Rotation.from_quat(kin[[30, 31, 32, 29]]).as_matrix()
    angle_step = pitch / max(np.linalg.norm(points - center, axis=1).max(), pitch)
    visited = []
    for _, neg_barrier, travel, height, n, clearance, radius in candidates:
        barrier = -neg_barrier
        if any(np.linalg.norm(n - v) < angle_step for v in visited):
            continue
        visited.append(n)
        if len(visited) > 12:
            break
        support = points[(points @ n).max() - points @ n <= unit]
        for yaw in [0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180]:
            act = action_for_pose(n, hand, points, obs["plane"], xy, yaw)
            R = np.asarray(act["R_world_tcp"])
            on = np.all((support @ R[:2].T + xy) @ edges[:, :2].T + edges[:, 2] <= 1.0e-10, axis=1)
            actual = margin(support[on], center, n)
            if actual <= 0.0 or actual**2 / (np.hypot(height, actual) + height) < unit:
                continue
            stages = approach_stages(
                hand, obs["tcp"], reference, R, obs["vertices"], act, desk["height_m"], schedule
            )
            if guarded_arm_path(robot, kin[8:17], obs["tcp"], hand, stages, margin=pitch):
                return dict(
                    status="ready",
                    action=act,
                    policy_branch="least_supported_turn",
                    swept_shell_mm=1000 * travel,
                    normal_tcp=n.tolist(),
                    yaw_deg=yaw,
                    support_height_mm=height * 1000,
                    visible_contact_margin_mm=actual * 1000,
                    support_margin_mm=actual * 1000,
                    commanded_finger_clearance_mm=clearance * 1000,
                    barrier_mm=barrier * 1000,
                )
    return prior
