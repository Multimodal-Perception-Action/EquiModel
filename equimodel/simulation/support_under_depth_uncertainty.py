import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def solve(scan, settings, old):
    from .coverage_probe import views
    from .descent import gap_schedule
    from .equipment import collision_robot, observed_table
    from .joint_path import guarded_arm_path
    from .loaded_boundary import hand_cloud
    from .reachability import action_for_pose, approach_stages
    from .resolved_support_travel import barrier
    from .support_face_placement import margin, observe_held_workpiece

    action = old.get("action")
    if not action or action.get("measure_clearance_boundary") or "support_barriers_m" in old:
        return old
    obs = observe_held_workpiece(scan)
    center = obs["center"]
    pitch, unit = float(scan["cloud_voxel_m"]), float(scan["depth_unit"])
    cloud = np.vstack(views(scan)[0])
    n0 = -np.asarray(action["R_world_tcp"])[2]
    if barrier(cloud - center, n0, unit) >= unit or barrier(cloud - center, n0, pitch) >= pitch:
        return old
    hull = ConvexHull(cloud)
    vertices = cloud[hull.vertices]
    shell = vertices - center
    pads = hand_cloud(obs)
    down = -obs["hand"][2]
    candidates = []
    for n in np.unique(hull.equations[:, :3].round(9), axis=0):
        n = n / np.linalg.norm(n)
        projected = vertices @ n
        if projected.max() - (pads @ n).max() <= pitch:
            continue
        normal_height = projected.max() - center @ n
        if normal_height <= 0.0:
            continue
        support = vertices[projected.max() - projected <= pitch]
        r = margin(support, center, n)
        if r <= 0.0:
            continue
        reserve = r * r / (np.hypot(r, normal_height) + normal_height)
        if reserve < pitch:
            continue
        distance = np.linalg.norm(n - down)
        axis = np.cross(n, down)
        sweep = distance * (
            np.linalg.norm(np.cross(shell, axis / np.linalg.norm(axis)), axis=1).max()
            if np.linalg.norm(axis) > 1.0e-10
            else np.linalg.norm(shell, axis=1).max()
        )
        candidates.append((sweep, -reserve, n, support))
    if not candidates:
        return old
    desk = observed_table(scan)
    bounds = np.asarray(desk["halfspaces"])
    kin = scan["air_history"][-1]
    robot = collision_robot(vertices, desk)
    ref = Rotation.from_quat(kin[[30, 31, 32, 29]]).as_matrix()
    gap = obs["tcp"][2] - obs["plane"] + (obs["vertices"] @ obs["hand"][2]).min()
    schedule = gap_schedule(gap, settings[2], settings[1])
    seen = []
    reach = max(np.linalg.norm(shell, axis=1))
    for _, neg, n, support in sorted(candidates, key=lambda v: v[:2]):
        if any(np.linalg.norm(n - m) * reach <= pitch for m in seen):
            continue
        seen.append(n)
        for yaw in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):
            a = action_for_pose(n, obs["hand"], vertices, obs["plane"], kin[26:28], yaw)
            rot = np.asarray(a["R_world_tcp"])
            on_table = np.all(
                (support @ rot[:2].T + kin[26:28]) @ bounds[:, :2].T + bounds[:, 2] <= 0.0, axis=1
            )
            if margin(support[on_table], center, n) <= 0.0:
                continue
            path = approach_stages(
                obs["hand"], obs["tcp"], ref, rot, obs["vertices"], a, desk["height_m"], schedule
            )
            if guarded_arm_path(robot, kin[8:17], obs["tcp"], obs["hand"], path, margin=pitch):
                return dict(
                    action=a, status="ready", policy_branch="voxel_supported_face", barrier_m=-neg
                )
    return old
