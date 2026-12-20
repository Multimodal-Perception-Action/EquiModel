import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def hand_cloud(obs):
    from .equipment import bare_hand

    hand = bare_hand()
    return np.vstack(
        [
            hand.parts[0],
            *[
                v + gap * hand.axes[i]
                for i, v in enumerate(hand.parts[1:], 1)
                for gap in (obs["jaw"][i - 1], 0.036)
            ],
        ]
    )


def explore(scan, settings, prior):
    from .coverage_probe import views
    from .descent import gap_schedule
    from .equipment import collision_robot, observed_table
    from .joint_path import guarded_arm_path
    from .reachability import action_for_pose, approach_stages
    from .support_face_placement import margin, observe_held_workpiece

    obs = observe_held_workpiece(scan)
    raw = np.vstack(views(scan)[0])
    hull = ConvexHull(raw)
    pts = raw[hull.vertices]
    hand = hand_cloud(obs)
    unit, pitch = float(scan["depth_unit"]), float(scan["cloud_voxel_m"])
    candidates = []
    for n in np.unique(hull.equations[:, :3].round(10), axis=0):
        n = n / np.linalg.norm(n)
        z = pts @ n
        gap = z.max() - (hand @ n).max()
        if not -pitch <= gap <= unit:
            continue
        top = pts[z.max() - z <= unit]
        radius = margin(top, obs["center"], n)
        if radius <= 0:
            continue
        height = z.max() - obs["center"] @ n
        if height > 0:
            candidates.append((radius**2 / (np.hypot(radius, height) + height), gap, n))
    if not candidates:
        return prior
    desk = observed_table(scan)
    kin = scan["air_history"][-1]
    robot = collision_robot(pts, desk)
    ref = Rotation.from_quat(kin[[30, 31, 32, 29]]).as_matrix()
    schedule = gap_schedule(
        float(obs["tcp"][2] - obs["plane"] + (obs["vertices"] @ obs["hand"][2]).min()),
        settings[2],
        settings[1],
    )
    tried = []
    for barrier, gap, n in sorted(candidates, key=lambda v: (-v[0], -v[1])):
        if any(
            np.linalg.norm(old - n) * np.linalg.norm(pts - obs["center"], axis=1).max() <= unit
            for old in tried
        ):
            continue
        tried.append(n)
        for yaw in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):
            action = action_for_pose(n, obs["hand"], pts, obs["plane"], kin[26:28], yaw)
            R = np.asarray(action["R_world_tcp"])
            actual = -R[2]
            heights = pts @ actual
            supports = pts[heights.max() - heights <= unit]
            bounds = np.array(desk["halfspaces"])
            inside = np.all(
                (supports @ R[:2].T + kin[26:28]) @ bounds[:, :2].T + bounds[:, 2] <= 0.0, axis=1
            )
            radius = margin(supports[inside], obs["center"], actual)
            if radius <= 0:
                continue
            floor = desk["height_m"] - (hand @ R[2]).min() + unit
            action["nominal_touch_tcp_m"][2] = max(floor, action["nominal_touch_tcp_m"][2])
            stages = approach_stages(
                obs["hand"], obs["tcp"], ref, R, obs["vertices"], action, desk["height_m"], schedule
            )
            if guarded_arm_path(robot, kin[8:17], obs["tcp"], obs["hand"], stages, margin=pitch):
                action["measure_clearance_boundary"] = True
                return dict(
                    action=action,
                    status="ready",
                    policy_branch="measured_clearance_boundary",
                    visible_contact_margin_mm=1000 * radius,
                    normal_tcp=actual.tolist(),
                    yaw_deg=yaw,
                    support_height_mm=1000 * (heights.max() - obs["center"] @ actual),
                )
    return prior


def transfer(io, k, air, settings, geometry, action, rec, position, tick):
    from .release import release

    if not action.get("measure_clearance_boundary"):
        return release(io, k, air, settings, geometry, action, rec, position, tick)
    obs = geometry["loaded_observation"]
    pads = hand_cloud(obs)
    depth = geometry["depth_step"]
    last = [None, None]

    def position_limited(xyz, R, ramp):
        xyz = np.array(xyz, copy=True)
        xyz[2] = max(xyz[2], obs["plane"] - (pads @ R[2]).min() + depth)
        last[:] = [xyz.copy(), R.copy()]
        return position(xyz, R, ramp)

    opening = False

    def load_confirmed(jaw):
        nonlocal opening
        if jaw > 0.0 and not opening:
            # Use the same target load as the main handover controller.
            pose, R = last
            goal = pose.copy()
            for i in range(1500):
                residual = (air[2] - io.filtered_wrench[2]) - obs["W"]
                if residual >= -0.09 * obs["W"]:
                    break
                goal[2] += np.clip(0.007 * residual, -0.008, 0.012) * 0.001
                if i % 5 == 0:
                    position_limited(goal, R, False)
                raw = tick(0.0)
                rec(2, raw, io.filtered_wrench, last[0][2])
            else:
                raise ValueError("No measured stable face before the gripper clearance boundary")
            opening = True
        return tick(jaw)

    return release(io, k, air, settings, geometry, action, rec, position_limited, load_confirmed)
