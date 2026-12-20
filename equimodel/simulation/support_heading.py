import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .descent import gap_schedule
from .equipment import bare_hand, collision_robot, observed_table
from .load_registered_surface import archived_material_coordinates
from .reachability import action_for_pose, approach_stages
from .support_face_placement import (
    TOLERANCE_DEG,
    margin,
    observe_held_workpiece,
    tangent_frame,
)
from .support_subset_yaw_policy import closest_headings, material_faces


def support_directions(faces, depth_step):
    # Try the same measured faces in priority order. Only a face with a
    # distinct tilt needs a second attempt at its measured normal.
    unadjusted = []
    for rank, face in enumerate(faces, 1):
        radius, height = face[-2:]
        rise = radius**2 / (np.hypot(radius, height) + height)
        correction = -TOLERANCE_DEG if rise < depth_step else 0.0
        yield rank, face, correction, False
        if correction:
            unadjusted.append((rank, face, 0.0, True))
    yield from unadjusted


def solve_placement(scan, settings):
    from functools import partial

    from .joint_path import guarded_arm_path

    arm_can_reach = partial(guarded_arm_path, margin=float(scan["cloud_voxel_m"]))
    obs = observe_held_workpiece(scan)
    cloud = np.vstack(archived_material_coordinates(scan)[0])
    hull = ConvexHull(cloud)
    vertices = cloud[hull.vertices]
    step = float(scan["depth_unit"])
    center, hand = obs["center"], obs["hand"]
    gripper = bare_hand()
    fingers = [
        part + w * gripper.axes[i]
        for i, part in enumerate(gripper.parts[1:], 1)
        for w in (obs["jaw"][i - 1], 0.036)
    ]
    envelope = np.vstack([gripper.parts[0], *fingers])
    faces = material_faces(hull, vertices, center, hand, envelope, step)
    table = observed_table(scan)
    edges = np.asarray(table["halfspaces"])
    robot = collision_robot(vertices, table)
    kin = scan["air_history"][-1]
    xy = kin[26:28]
    reference = Rotation.from_quat(kin[[30, 31, 32, 29]]).as_matrix()
    initial_gap = obs["tcp"][2] - obs["plane"] + (obs["vertices"] @ hand[2]).min()
    schedule = gap_schedule(float(initial_gap), settings[2], settings[1])
    rejected_command_support = rejected_visible_support = rejected_reach = headings = 0
    for rank, face, correction, nominal in support_directions(faces, step):
        (exact, ratio, minus_turn), index, normal, radius, height = face
        down = (
            Rotation.from_rotvec(np.deg2rad(correction) * tangent_frame(normal)[0]).apply(normal)
            if correction
            else normal
        )
        nearest = action_for_pose(down, hand, vertices, obs["plane"], xy, 0.0)
        commanded = -np.asarray(nearest["R_world_tcp"])[2]
        top = (vertices @ commanded).max()
        clearance = top - (envelope @ commanded).max()
        if clearance <= step:
            continue
        # The final command is rounded by the public wrist driver. Recompute both
        # witnesses and the load-line margin at this actual orientation.
        contact = cloud[top - cloud @ commanded <= step]
        corrected_margin = margin(contact, center, commanded)
        if corrected_margin <= 0.0:
            rejected_command_support += 1
            continue
        for yaw in closest_headings():
            headings += 1
            action = (
                nearest
                if yaw == 0
                else action_for_pose(down, hand, vertices, obs["plane"], xy, yaw)
            )
            rotation = np.asarray(action["R_world_tcp"])
            # Global vertical yaw preserves the contact heights and body-frame normal.
            contact_xy = contact @ rotation[:2].T + xy
            visible = np.all(contact_xy @ edges[:, :2].T + edges[:, 2] <= 1.0e-10, axis=1)
            held_margin = margin(contact[visible], center, commanded)
            if held_margin <= 0.0:
                rejected_visible_support += 1
                continue
            stages = approach_stages(
                hand,
                obs["tcp"],
                reference,
                rotation,
                obs["vertices"],
                action,
                table["height_m"],
                schedule,
            )
            if not arm_can_reach(robot, kin[8:17], obs["tcp"], hand, stages):
                rejected_reach += 1
                continue
            result = dict(
                action=action,
                status="ready",
                face_rank=rank,
                face_index=index,
                observed_candidate_count=len(faces),
                normal_tcp=normal.tolist(),
                commanded_normal_tcp=commanded.tolist(),
                exact_support=bool(exact),
                support_margin_mm=1000 * float(radius),
                support_height_mm=1000 * float(height),
                tipping_angle_deg=float(np.rad2deg(np.arctan(ratio))),
                support_normal_tilt_deg=float(np.rad2deg(-minus_turn)),
                corrected_contact_margin_mm=1000 * float(corrected_margin),
                visible_contact_margin_mm=1000 * float(held_margin),
                commanded_finger_clearance_mm=1000 * float(clearance),
                tilt_correction_deg=correction,
                yaw_deg=yaw,
                xy_shift_m=[0.0, 0.0],
                raw_near_count=len(contact),
                raw_near_inside=int(visible.sum()),
                headings_tested=headings,
                rejected_corrected_support=rejected_command_support,
                rejected_visible_support=rejected_visible_support,
                rejected_reach=rejected_reach,
            )
            if nominal:
                result["calibration_policy"] = "retain_feasible_nominal_support"
            return result
    return dict(
        action=None,
        status="no_reachable_corrected_visible_support",
        observed_candidate_count=len(faces),
        headings_tested=headings,
        rejected_corrected_support=rejected_command_support,
        rejected_visible_support=rejected_visible_support,
        rejected_reach=rejected_reach,
    )
