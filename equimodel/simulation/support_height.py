import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .equipment import bare_hand, collision_robot, observed_table
from .load_registered_surface import archived_material_coordinates
from .reachability import action_for_pose, approach_stages
from .support_face_placement import margin, observe_held_workpiece


def supports(scan, settings, prior):
    from .descent import gap_schedule
    from .joint_path import guarded_arm_path

    obs = observe_held_workpiece(scan)
    xyz = np.vstack(archived_material_coordinates(scan)[0])
    hull = ConvexHull(xyz)
    vertices = xyz[hull.vertices]
    center, hand = obs["center"], obs["hand"]
    unit, pitch = float(scan["depth_unit"]), float(scan["cloud_voxel_m"])
    kin = scan["air_history"][-1]
    table = observed_table(scan)
    bounds = np.asarray(table["halfspaces"])
    hardware = bare_hand()
    fingers = [
        part + aperture * hardware.axes[i]
        for i, part in enumerate(hardware.parts[1:], 1)
        for aperture in (obs["jaw"][i - 1], 0.036)
    ]
    envelope = np.vstack([hardware.parts[0], *fingers])
    down0 = -np.asarray(prior["action"]["R_world_tcp"])[2]
    h0 = float(((vertices - center) @ down0).max())
    r0 = float(prior["visible_contact_margin_mm"]) / 1000.0
    barrier0 = r0 * r0 / (np.hypot(h0, r0) + h0)
    # If the energy rise to tip already exceeds vertical surface uncertainty,
    # the selected support is resolved by the measurement.
    if barrier0 > pitch:
        return prior
    directions = {}
    for i, n in enumerate(hull.equations[:, :3]):
        directions.setdefault(tuple(np.round(n, 10)), i)
    candidates = []
    for i in directions.values():
        n = hull.equations[i, :3]
        z = vertices @ n
        top = float(z.max())
        h = float(top - center @ n)
        clearance = float(top - (envelope @ n).max())
        if h <= 0.0 or clearance <= unit:
            continue
        close = vertices[top - z <= pitch]
        r = margin(close, center, n)
        if r <= 0.0:
            continue
        turn = float(np.arccos(np.clip(-hand[2] @ n, -1.0, 1.0)))
        # The measured hull can overestimate the width of a support when the
        # points lie at distinct heights. Only the final, actual action counts.
        candidates.append((h, -r / h, turn, i, n))
    candidates.sort(key=lambda row: row[:4])
    if not candidates or candidates[0][0] >= h0 - pitch:
        return prior
    low = candidates[0][0]
    robust_order = []
    for h, _, turn, i, n in candidates:
        if h >= h0 - pitch:
            continue
        gap_to_face = float((vertices @ n).max()) - xyz @ n
        scores = []
        for band in (unit, pitch):
            radius = margin(xyz[gap_to_face <= band], center, n)
            if radius > 0.0:
                barrier = radius * radius / (np.hypot(h, radius) + h)
                scores.append(barrier - band)
        if scores:
            # Differences below one reconstruction voxel cannot resolve which
            # of two surface normals gives a lower COM. In that interval use
            # the measured height increase needed to tip over an edge.
            bucket = int(np.floor((h - low) / pitch))
            robust_order.append((bucket, -max(scores), turn, h, i, n))
    robust_order.sort(key=lambda v: v[:5])
    gap0 = obs["tcp"][2] - obs["plane"] + (obs["vertices"] @ hand[2]).min()
    schedule = gap_schedule(float(gap0), settings[2], settings[1])
    robot = collision_robot(vertices, table)
    reference = Rotation.from_quat(kin[[30, 31, 32, 29]]).as_matrix()
    xy = kin[26:28]
    # Distinct heads about vertical do not change support height or load-line.
    # Search within feasible lower-energy sides and retain the original yaw as
    # a useful seed for an already-reachable arm.
    yaws = list(
        dict.fromkeys(
            [0, int(prior.get("yaw_deg", 0)), *range(15, 180, 15), *range(-15, -180, -15), 180]
        )
    )
    tried = 0
    for _, _, _, h, i, n in robust_order:
        act = action_for_pose(n, hand, vertices, obs["plane"], xy, 0)
        cmd = -np.asarray(act["R_world_tcp"])[2]
        top = float((vertices @ cmd).max())
        # Work at the depth quantisation level first, then admit physically
        # indistinguishable height differences up to one spatial voxel.
        dist = top - xyz @ cmd
        clearance = float(top - (envelope @ cmd).max())
        if clearance <= unit:
            continue
        for band in (unit, pitch):
            contact = xyz[dist <= band]
            if len(contact) < 3:
                continue
            radius = margin(contact, center, cmd)
            if radius <= 0.0:
                continue
            # Require the lower pose to support the observed COM at least as
            # robustly in angle as the current accepted pose.
            if radius / h < r0 / h0:
                continue
            for yaw in yaws:
                action = (
                    act if not yaw else action_for_pose(n, hand, vertices, obs["plane"], xy, yaw)
                )
                R = np.asarray(action["R_world_tcp"])
                on_table = np.all(
                    (contact @ R[:2].T + xy) @ bounds[:, :2].T + bounds[:, 2] <= 1.0e-10, axis=1
                )
                r = margin(contact[on_table], center, cmd)
                if r <= 0.0 or r / h < r0 / h0:
                    continue
                stages = approach_stages(
                    hand,
                    obs["tcp"],
                    reference,
                    R,
                    obs["vertices"],
                    action,
                    table["height_m"],
                    schedule,
                )
                tried += 1
                if guarded_arm_path(robot, kin[8:17], obs["tcp"], hand, stages, margin=pitch):
                    return dict(
                        action=action,
                        status="ready",
                        policy_branch="lower_support_height",
                        face_index=i,
                        yaw_deg=yaw,
                        normal_tcp=n.tolist(),
                        prior_height_mm=h0 * 1000,
                        support_height_mm=h * 1000,
                        visible_contact_margin_mm=r * 1000,
                        prior_margin_mm=r0 * 1000,
                        commanded_finger_clearance_mm=clearance * 1000,
                        support_band_mm=band * 1000,
                        raw_near_count=len(contact),
                        raw_near_inside=int(on_table.sum()),
                        reach_checks=tried,
                    )
                if tried >= 120:
                    return prior
    return prior
