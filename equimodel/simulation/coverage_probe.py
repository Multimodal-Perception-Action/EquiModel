import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

BACKOFF_M = 0.08
DEPTH_MARGIN_M = 0.02
BORDER_PIXELS = 20
TRANSLATION_CAP_M = 0.16
TRANSLATION_SCALES = (1.0, 0.75, 0.5, 0.25)


def views(scan):
    """Existing calibrated depth conversion, allowing extra causal exposures."""
    K = scan["K"]
    clouds, eyes = [], []
    for i, (rotation, tcp) in enumerate(zip(scan["frame_R"], scan["frame_tcp"], strict=True)):
        camera = int(scan["frame_camera"][i])
        fixed, eye = scan["camera_rotations"][camera], scan["camera_origins"][camera]
        y, x = np.nonzero((scan["frame_mask"][i] == 1) & (scan["frame_depth"][i] > 0))
        rays = np.c_[(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones(len(x))]
        world = (
            rays * (scan["frame_depth"][i, y, x] * float(scan["depth_unit"]))[:, None]
        ) @ fixed.T + eye
        clouds.append((world - tcp) @ rotation)
        eyes.append((eye - tcp) @ rotation)
    return clouds, eyes


def boundary_evidence(scan):
    from .stereo_depth import PROJECT_RANGE

    evidence = []
    for i, mask in enumerate(scan["frame_mask"]):
        y, x = np.nonzero(mask == 1)
        if not len(x):
            continue
        height, width = mask.shape
        depth = scan["frame_depth"][i, y, x] * float(scan["depth_unit"])
        sides = [
            name
            for name, present in (
                ("left", x.min() < BORDER_PIXELS),
                ("right", x.max() >= width - BORDER_PIXELS),
                ("top", y.min() < BORDER_PIXELS),
                ("bottom", y.max() >= height - BORDER_PIXELS),
            )
            if present
        ]
        limits = [
            name
            for name, present in (
                ("near", depth.min() <= PROJECT_RANGE[0] + 0.005),
                ("far", depth.max() >= PROJECT_RANGE[1] - 0.005),
            )
            if present
        ]
        evidence.append(
            dict(
                frame=i,
                border_sides=sides,
                depth_limits=limits,
                bbox_xyxy=[int(x.min()), int(y.min()), int(x.max()), int(y.max())],
                axial_range_m=[float(depth.min()), float(depth.max())],
            )
        )
    return evidence


def view_proposal(scan):
    """Public geometry only: horizontal centering and bounded optical-axis retreat."""
    from .equipment import bare_hand, collision_robot, observed_table
    from .kinematics import arm_can_reach
    from .load_registered_surface import archived_material_coordinates
    from .stereo_depth import PROJECT_RANGE
    from .support_face_placement import observe_held_workpiece

    evidence = boundary_evidence(scan)
    if not any(item["border_sides"] or item["depth_limits"] for item in evidence):
        return dict(action=None, reason="no_public_boundary_evidence", evidence=evidence)
    obs = observe_held_workpiece(scan)
    points = np.vstack(archived_material_coordinates(scan)[0])
    vertices = points[ConvexHull(points).vertices]
    camera = scan["camera_rotations"][0]
    origin = scan["camera_origins"][0]
    eye = (vertices @ obs["hand"].T + obs["tcp"] - origin) @ camera
    backoff = min(BACKOFF_M, PROJECT_RANGE[1] - DEPTH_MARGIN_M - float(eye[:, 2].max()))
    if backoff <= 0.0:
        return dict(action=None, reason="no_axial_range_for_retreat", evidence=evidence)
    dx = -0.5 * float(eye[:, 0].min() + eye[:, 0].max())
    translation = camera @ np.array([dx, 0.0, backoff])
    if translation[2] < -1.0e-10:
        return dict(action=None, reason="proposal_would_lower_held_object", evidence=evidence)
    norm = np.linalg.norm(translation)
    if norm > TRANSLATION_CAP_M:
        translation *= TRANSLATION_CAP_M / norm
    table = observed_table(scan)
    robot = collision_robot(vertices, table)
    kin = scan["air_history"][-1]
    reference = Rotation.from_quat(kin[[30, 31, 32, 29]]).as_matrix()
    gripper = bare_hand()
    envelope = np.vstack(
        [
            gripper.parts[0],
            *[
                part + obs["jaw"][i - 1] * gripper.axes[i]
                for i, part in enumerate(gripper.parts[1:], 1)
            ],
        ]
    )
    hardware = np.vstack((vertices, envelope))
    for scale in TRANSLATION_SCALES:
        target = kin[26:29] + scale * translation
        visible_clearance = target[2] + float((hardware @ reference[2]).min()) - table["height_m"]
        if visible_clearance <= 0.012:
            continue
        if arm_can_reach(robot, kin[8:17], obs["tcp"], obs["hand"], [(target, reference, 1.35)]):
            return dict(
                action=dict(tcp_xyz=target.tolist(), R_world_tcp=reference.tolist()),
                reason="public_boundary_center_and_retreat",
                evidence=evidence,
                world_translation_m=(target - kin[26:29]).tolist(),
                scale=scale,
                observed_hardware_clearance_m=visible_clearance,
                source_extent_camera_m=[eye.min(axis=0).tolist(), eye.max(axis=0).tolist()],
            )
    return dict(action=None, reason="no_reachable_clear_supplemental_view", evidence=evidence)
