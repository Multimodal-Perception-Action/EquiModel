import numpy as np

from .coverage_probe import BORDER_PIXELS, views
from .stereo_depth import PROJECT_RANGE


def boundary_pixels(x, y, shape):
    height, width = shape
    b = BORDER_PIXELS
    return (x < b) | (x >= width - b) | (y < b) | (y >= height - b)


def extends_outside_views(scan, clouds, eyes, direction):
    pitch = float(scan["cloud_voxel_m"])
    independent, seeds = [], []
    for i, eye in enumerate(eyes):
        if any(np.linalg.norm(eye - eyes[j]) <= 2 * pitch for j in independent):
            continue
        independent.append(i)
        depth = scan["frame_depth"][i]
        y, x = np.nonzero((scan["frame_mask"][i] == 1) & (depth > 0))
        edge = clouds[i][boundary_pixels(x, y, depth.shape)]
        if len(edge):
            seeds.append(edge[np.linspace(0, len(edge) - 1, min(64, len(edge))).astype(int)])
    if len(independent) < 2 or not seeds:
        return False
    seeds = np.vstack(seeds)
    top = max(float((cloud @ direction).max()) for cloud in clouds if len(cloud))
    probes = seeds + (top + pitch - seeds @ direction)[:, None] * direction
    K = scan["K"]
    # A hypothetical extension survives only outside every measured frustum.
    # Pixels and free-space tests inside a frustum cannot alter this condition.
    for i in independent:
        camera = int(scan["frame_camera"][i])
        world = probes @ scan["frame_R"][i].T + scan["frame_tcp"][i]
        pc = (world - scan["camera_origins"][camera]) @ scan["camera_rotations"][camera]
        uv = pc[:, :2] / pc[:, 2, None] * np.diag(K)[:2] + K[:2, 2]
        h, w = scan["frame_depth"][i].shape
        inside = (
            (pc[:, 2] >= PROJECT_RANGE[0])
            & (pc[:, 2] <= PROJECT_RANGE[1])
            & (uv[:, 0] >= 0)
            & (uv[:, 0] <= w - 1)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] <= h - 1)
        )
        probes = probes[~inside]
        if not len(probes):
            return False
    return True


def need_view(scan, plan):
    if plan.get("action") is None:
        return dict(request=False, reason="no_selected_support")
    mask = scan["frame_mask"]
    b = BORDER_PIXELS
    borders = (mask[:, :b, :], mask[:, -b:, :], mask[:, :, :b], mask[:, :, -b:])
    if not any(np.any(edge == 1) for edge in borders):
        return dict(request=False, reason="within_measured_views")
    clouds, eyes = views(scan)
    direction = -np.asarray(plan["action"]["R_world_tcp"])[2]
    missing = extends_outside_views(scan, clouds, eyes, direction)
    return dict(
        request=missing, reason="unobserved_support_extension" if missing else "support_covered"
    )
