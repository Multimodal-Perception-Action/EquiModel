import numpy as np
from scipy.spatial.transform import Rotation


def skew(x):
    a, b, c = x
    return np.array([[0.0, -c, b], [c, 0.0, -a], [-b, a, 0.0]])


def first_voxels(points, pitch):
    cell = np.rint(points / pitch).astype("int32")
    return np.unique(cell, axis=0, return_index=True)[1]


def depth_views(scan):
    K = scan["K"]
    fixed, eye = scan["camera_rotations"][0], scan["camera_origins"][0]
    clouds, eyes = [], []
    depths, masks = scan["frame_depth"], scan["frame_mask"]
    for i, (R, tcp) in enumerate(zip(scan["frame_R"], scan["frame_tcp"], strict=True)):
        y, x = np.nonzero((masks[i] == 1) & (depths[i] > 0))
        ray = np.c_[(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones(len(x))]
        world = (ray * (depths[i, y, x] * float(scan["depth_unit"]))[:, None]) @ fixed.T + eye
        clouds.append((world - tcp) @ R)
        eyes.append((eye - tcp) @ R)
    if not np.array_equal(scan["frame_tag"], ["air", "rolled", "presented", "returned"]):
        raise ValueError("Unexpected acquisition history")
    return clouds, eyes


def static_presentation(scan):
    rows = scan["air_history"]
    observations = []
    for stamp in scan["frame_t"]:
        selected = rows[(rows[:, 0] > stamp - 0.25) & (rows[:, 0] <= stamp + 1.0e-8)]
        if len(selected) < 45:
            raise ValueError("Missing static suspended measurement")
        R = Rotation.from_quat(selected[:, [5, 6, 7, 4]]).mean().as_matrix()
        wrench = selected[:, -6:].mean(0)
        observations.append((R.T @ np.r_[0.0, 0.0, wrench[2]], R.T @ wrench[3:]))
    return observations


def corrected_center(static, poses):
    design, moments = [], []
    for (f, m), (R, t) in zip(static, poses[:4], strict=True):
        design.append(-skew(f) @ R)
        moments.append(m - np.cross(t, f))
    A = np.vstack(design)
    center, _, rank, _ = np.linalg.lstsq(A, np.concatenate(moments), rcond=1.0e-6)
    if rank < 3:
        raise ValueError("Suspension does not identify a fixed center")
    return center


def fused(clouds, poses, pitch):
    local = np.concatenate([(p - t) @ R for p, (R, t) in zip(clouds, poses[:4], strict=True)])
    return local[first_voxels(local, pitch)].astype("f4").astype(float)


def _four_view_observation(scan, *, fixed_grasp=False, estimate_center=True):
    clouds, eyes = depth_views(scan)
    if not fixed_grasp:
        raise ValueError("The placement controller requires a fixed grasp")
    poses = [(np.eye(3), np.zeros(3)) for _ in clouds]
    shell = fused(clouds, poses, float(scan["cloud_voxel_m"]))
    center = corrected_center(static_presentation(scan), poses) if estimate_center else None
    # Same fixed-table estimator as the camera driver, using only the first airborne frame.
    depth = scan["frame_depth"][0]
    y, x = np.nonzero((scan["frame_mask"][0] == 2) & (depth > 0))
    K = scan["K"]
    rays = np.c_[(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones(len(x))]
    depth_z = (rays @ scan["camera_rotations"][0, 2]) * depth[y, x] * float(
        scan["depth_unit"]
    ) + scan["camera_origins"][0, 2]
    band = np.abs(depth_z - np.percentile(depth_z, 82)) < 0.001
    return shell, center, float(np.median(depth_z[band]))


def observe(scan, *, fixed_grasp, estimate_center=True):
    from .coverage_probe import views
    from .gravity_consistency import identify

    if not fixed_grasp:
        raise ValueError("A fixed grasp is required")
    center = identify(scan) if estimate_center else None
    needs_fit = estimate_center and center is None
    if len(scan["frame_t"]) <= 4:
        shell, estimate, plane = _four_view_observation(
            scan, fixed_grasp=True, estimate_center=needs_fit
        )
        return shell, estimate if needs_fit else center, plane
    if np.any(np.diff(scan["frame_t"]) <= 0):
        raise ValueError("Noncausal supplemental exposures")
    base = {key: value[:4] if key.startswith("frame_") else value for key, value in scan.items()}
    _, _, plane = _four_view_observation(base, fixed_grasp=True, estimate_center=False)
    points = np.concatenate(views(scan)[0])
    shell = points[first_voxels(points, float(scan["cloud_voxel_m"]))].astype("f4").astype(float)
    if needs_fit:
        static = static_presentation(scan)
        design = np.vstack([-skew(force) for force, _ in static])
        moments = np.concatenate([moment for _, moment in static])
        center, _, rank, _ = np.linalg.lstsq(design, moments, rcond=1e-6)
        if rank < 3:
            raise ValueError("Suspension does not identify a fixed center")
    return shell, center, plane


def archived_material_coordinates(scan):
    from .coverage_probe import views

    clouds, eyes = views(scan) if len(scan["frame_t"]) > 4 else depth_views(scan)
    return [points.astype(np.float32).astype(float) for points in clouds], eyes
