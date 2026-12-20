import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from . import support_heading
from .descent import gap_schedule
from .equipment import bare_hand, collision_robot, observed_table
from .load_registered_surface import archived_material_coordinates
from .reachability import action_for_pose, approach_stages
from .support_face_placement import margin, observe_held_workpiece, tangent_frame
from .support_subset_yaw_policy import closest_headings

MAX_SEED_FACES = 3
ANGLE_DEGREES = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
AZIMUTH_COUNT = 16


def search_specification():
    return dict(
        max_seed_faces=MAX_SEED_FACES,
        angle_degrees=list(ANGLE_DEGREES),
        azimuth_count=AZIMUTH_COUNT,
        yaw_degrees="0,+1,-1,...,+179,-179,180",
        seed_order="clearance deficit, descending tipping ratio, minimum turn, face index",
    )


def solve_placement(scan, settings):
    prior = support_heading.solve_placement(scan, settings)
    if prior["action"] is not None:
        return prior

    from functools import partial

    from .joint_path import guarded_arm_path

    arm_can_reach = partial(guarded_arm_path, margin=float(scan["cloud_voxel_m"]))
    obs = observe_held_workpiece(scan)
    cloud = np.vstack(archived_material_coordinates(scan)[0])
    hull = ConvexHull(cloud)
    vertices = cloud[hull.vertices]
    center, hand = obs["center"], obs["hand"]
    step = float(scan["depth_unit"])
    gripper = bare_hand()
    fingers = [
        part + opening * gripper.axes[i]
        for i, part in enumerate(gripper.parts[1:], 1)
        for opening in (obs["jaw"][i - 1], 0.036)
    ]
    envelope = np.vstack([gripper.parts[0], *fingers])

    seeds, unique = [], set()
    for index, normal in enumerate(hull.equations[:, :3]):
        signature = tuple(np.round(normal, 12))
        if signature in unique:
            continue
        unique.add(signature)
        top = float((vertices @ normal).max())
        height = float(top - center @ normal)
        if height <= 0.0:
            continue
        gaps = top - vertices @ normal
        exact = margin(vertices[gaps <= 1.0e-10], center, normal)
        radius = exact if exact > 0.0 else margin(vertices[gaps <= step], center, normal)
        if radius <= 0.0:
            continue
        clearance = float(top - (envelope @ normal).max())
        turn = float(np.arccos(np.clip(-hand[2] @ normal, -1.0, 1.0)))
        order = (max(0.0, step - clearance), -radius / height, turn, index)
        seeds.append((order, index, normal, float(radius), height, clearance))
    seeds.sort(key=lambda entry: entry[0])
    selected = seeds[:MAX_SEED_FACES]
    audit = dict(
        specification=search_specification(),
        positive_support_seed_count=len(seeds),
        searched_seed_count=len(selected),
        normals_tested=0,
        headings_tested=0,
        rejected_clearance=0,
        rejected_support=0,
        rejected_visible_support=0,
        rejected_reach=0,
        seeds=[
            dict(
                face_index=s[1],
                normal_tcp=s[2].tolist(),
                margin_mm=1000 * s[3],
                height_mm=1000 * s[4],
                clearance_mm=1000 * s[5],
            )
            for s in selected
        ],
    )
    if not selected:
        return dict(prior, continuous_support_search=audit)

    table = observed_table(scan)
    edges = np.asarray(table["halfspaces"])
    robot = collision_robot(vertices, table)
    kin = scan["air_history"][-1]
    xy = kin[26:28]
    reference = Rotation.from_quat(kin[[30, 31, 32, 29]]).as_matrix()
    gap = obs["tcp"][2] - obs["plane"] + (obs["vertices"] @ hand[2]).min()
    schedule = gap_schedule(float(gap), settings[2], settings[1])

    for seed_rank, (_, index, normal, radius, height, _) in enumerate(selected, 1):
        tangent = tangent_frame(normal)
        for angle in ANGLE_DEGREES:
            for azimuth_index in range(AZIMUTH_COUNT):
                azimuth = 2.0 * np.pi * azimuth_index / AZIMUTH_COUNT
                axis = np.cos(azimuth) * tangent[0] + np.sin(azimuth) * tangent[1]
                down = Rotation.from_rotvec(np.deg2rad(angle) * axis).apply(normal)
                audit["normals_tested"] += 1
                if (vertices @ down).max() - (envelope @ down).max() <= step:
                    audit["rejected_clearance"] += 1
                    continue
                nearest = action_for_pose(down, hand, vertices, obs["plane"], xy, 0.0)
                commanded = -np.asarray(nearest["R_world_tcp"])[2]
                top = float((vertices @ commanded).max())
                clearance = float(top - (envelope @ commanded).max())
                if clearance <= step:
                    audit["rejected_clearance"] += 1
                    continue
                contact = cloud[top - cloud @ commanded <= step]
                support = margin(contact, center, commanded)
                if support <= 0.0 or top - center @ commanded <= 0.0:
                    audit["rejected_support"] += 1
                    continue
                for yaw in closest_headings():
                    audit["headings_tested"] += 1
                    action = (
                        nearest
                        if yaw == 0
                        else action_for_pose(down, hand, vertices, obs["plane"], xy, yaw)
                    )
                    rotation = np.asarray(action["R_world_tcp"])
                    if not np.allclose(-rotation[2], commanded, atol=1.0e-12, rtol=0.0):
                        raise ValueError("Vertical yaw changed the checked support normal")
                    contact_xy = contact @ rotation[:2].T + xy
                    visible = np.all(contact_xy @ edges[:, :2].T + edges[:, 2] <= 1.0e-10, axis=1)
                    held_margin = margin(contact[visible], center, commanded)
                    if held_margin <= 0.0:
                        audit["rejected_visible_support"] += 1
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
                        audit["rejected_reach"] += 1
                        continue
                    return dict(
                        action=action,
                        status="ready",
                        policy_branch="continuous_support_candidate",
                        previous_search=prior,
                        seed_rank=seed_rank,
                        seed_face_index=index,
                        seed_normal_tcp=normal.tolist(),
                        seed_support_margin_mm=1000 * radius,
                        seed_support_height_mm=1000 * height,
                        normal_tcp=down.tolist(),
                        commanded_normal_tcp=commanded.tolist(),
                        normal_offset_deg=angle,
                        normal_offset_azimuth_deg=360.0 * azimuth_index / AZIMUTH_COUNT,
                        corrected_contact_margin_mm=1000 * float(support),
                        visible_contact_margin_mm=1000 * float(held_margin),
                        commanded_finger_clearance_mm=1000 * clearance,
                        yaw_deg=yaw,
                        xy_shift_m=[0.0, 0.0],
                        raw_near_count=len(contact),
                        raw_near_inside=int(visible.sum()),
                        continuous_support_search=audit,
                    )
    return dict(prior, continuous_support_search=audit)
