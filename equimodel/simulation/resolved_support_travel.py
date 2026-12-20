import numpy as np
from scipy.spatial import cKDTree

from . import least_supported_turn
from .coverage_probe import views
from .support_face_placement import observe_held_workpiece


def barrier(points, n, thickness):
    from .support_face_placement import margin

    h = points @ n
    top = h.max()
    if top <= 0:
        return 0.0
    radius = max(0.0, margin(points[top - h <= thickness], np.zeros(3), n))
    return radius * radius / (np.hypot(radius, top) + top)


def compare_barriers(scan, settings, old):
    action = old.get("action")
    if not action or action.get("measure_clearance_boundary"):
        return old
    obs = observe_held_workpiece(scan)
    points = np.vstack(views(scan)[0]) - obs["center"]
    n = -np.asarray(action["R_world_tcp"])[2]
    pitch, unit = float(scan["cloud_voxel_m"]), float(scan["depth_unit"])
    nominal = barrier(points, n, unit)
    expanded = barrier(points, n, pitch)
    if nominal >= unit or expanded >= pitch:
        return old
    other = least_supported_turn.search(scan, settings, old)
    if other is old:
        return old
    alternate = barrier(points, -np.asarray(other["action"]["R_world_tcp"])[2], unit)
    if alternate <= nominal + unit:
        return old
    return dict(other, support_barriers_m=[nominal, expanded, alternate])


def compare_center(scan, settings, old):
    action = old.get("action")
    if (
        not action
        or action.get("measure_clearance_boundary")
        or old.get("policy_branch") in ("least_supported_turn", "voxel_supported_face")
    ):
        return old
    center = observe_held_workpiece(scan)["center"]
    points = np.vstack(views(scan)[0]) - center
    pitch = float(scan["cloud_voxel_m"])
    n = -np.asarray(action["R_world_tcp"])[2]
    tree = cKDTree(points)

    def witness(v):
        return tree.query((points @ v).max() * v)[0]

    if witness(n) <= pitch:
        return old
    alternative = least_supported_turn.search(scan, settings, old)
    if alternative is old:
        return old
    m = -np.asarray(alternative["action"]["R_world_tcp"])[2]
    if witness(m) > pitch or barrier(points, n, pitch) - barrier(points, m, pitch) > 2.0 * pitch:
        return old
    return dict(alternative, centered_optical_support=True)
