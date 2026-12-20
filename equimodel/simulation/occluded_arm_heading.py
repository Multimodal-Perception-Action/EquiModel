import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def uncertain_arm(scan, model, q, center, radius):
    data = mj.MjData(model)
    data.qpos[:7] = q
    mj.mj_forward(model, data)
    tcp = model.site("tcp").id
    R = data.site_xmat[tcp].reshape(3, 3)
    origin = data.site_xpos[tcp]
    points = []
    for gid in range(model.ngeom):
        if model.body(model.geom_bodyid[gid]).name not in ["link4", "link5"]:
            continue
        if not model.geom_contype[gid]:
            continue
        mesh = model.geom_dataid[gid]
        if mesh < 0:
            continue
        v = model.mesh_vert[
            model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]
        ]
        faces = model.mesh_face[
            model.mesh_faceadr[mesh] : model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]
        ]
        v = np.vstack([v, v[faces].mean(1)])
        points.append((v @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid] - origin) @ R)
    pts = np.vstack(points)
    pts = pts
    if not len(pts):
        return 0
    empty = np.zeros(len(pts), bool)
    hidden = np.ones(len(pts), bool)
    unit = float(scan["cloud_voxel_m"])
    for i, c in enumerate(scan["frame_camera"]):
        world = pts @ scan["frame_R"][i].T + scan["frame_tcp"][i]
        p = (world - scan["camera_origins"][c]) @ scan["camera_rotations"][c]
        K = scan["K"]
        uv = np.rint(p[:, :2] / p[:, 2, None] * np.diag(K)[:2] + K[:2, 2]).astype(int)
        dep = scan["frame_depth"][i]
        valid = (
            (uv[:, 0] >= 0)
            & (uv[:, 0] < dep.shape[1])
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < dep.shape[0])
        )
        x = uv[:, 0].clip(0, dep.shape[1] - 1)
        y = uv[:, 1].clip(0, dep.shape[0] - 1)
        depth = dep[y, x] * scan["depth_unit"]
        mask = scan["frame_mask"][i, y, x]
        empty |= valid & (depth > p[:, 2] + unit)
        hidden &= valid & (mask == 1) & (depth < p[:, 2] - unit)
    return int(np.sum(hidden & ~empty))


def select(scan, settings, prior):
    from .coverage_probe import views
    from .descent import gap_schedule
    from .equipment import collision_robot, observed_table
    from .joint_path import checked_joint_guide, guarded_arm_path
    from .reachability import action_for_pose, approach_stages
    from .support_face_placement import margin, observe_held_workpiece

    action = prior.get("action")
    if not action or action.get("measure_clearance_boundary"):
        return prior
    obs = observe_held_workpiece(scan)
    cloud = np.vstack(views(scan)[0])
    pts = cloud[ConvexHull(cloud).vertices]
    table = observed_table(scan)
    model = collision_robot(pts, table)
    data = mj.MjData(model)
    held = model.geom("held_optical_shell").id
    bodies = {model.body("link" + str(i)).id for i in range(1, 6)}
    geoms = [
        i for i in range(model.ngeom) if model.geom_bodyid[i] in bodies and model.geom_contype[i]
    ]
    k = scan["air_history"][-1]
    data.qpos[:9] = k[8:17]

    def clearance(guide):
        data.qpos[:7] = guide["q"][-1]
        mj.mj_forward(model, data)
        return min(mj.mj_geomDistance(model, data, held, g, 1.0, None) for g in geoms)

    try:
        original = checked_joint_guide(scan, action, settings)
    except ValueError:
        return prior
    best = clearance(original)
    risk = uncertain_arm(scan, model, original["q"][-1], obs["center"], 0.0)
    if risk == 0:
        return prior
    radius = np.linalg.norm(pts - obs["center"], axis=1).max()
    if best >= radius:
        return prior
    normal = -np.asarray(action["R_world_tcp"])[2]
    ref = Rotation.from_quat(k[[30, 31, 32, 29]]).as_matrix()
    pitch = float(scan["cloud_voxel_m"])
    gap = obs["tcp"][2] - obs["plane"] + (obs["vertices"] @ obs["hand"][2]).min()
    schedule = gap_schedule(gap, settings[2], settings[1])
    bounds = np.asarray(table["halfspaces"])
    support = pts[(pts @ normal).max() - pts @ normal <= pitch]
    answer = prior
    for yaw in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):
        a = action_for_pose(normal, obs["hand"], pts, obs["plane"], k[26:28], yaw)
        R = np.asarray(a["R_world_tcp"])
        inside = np.all(
            (support @ R[:2].T + k[26:28]) @ bounds[:, :2].T + bounds[:, 2] <= 0.0, axis=1
        )
        if margin(support[inside], obs["center"], normal) <= 0.0:
            continue
        path = approach_stages(
            obs["hand"], obs["tcp"], ref, R, obs["vertices"], a, table["height_m"], schedule
        )
        if not guarded_arm_path(model, k[8:17], obs["tcp"], obs["hand"], path, margin=pitch):
            continue
        guide = checked_joint_guide(scan, a, settings)
        distance = clearance(guide)
        next_risk = uncertain_arm(scan, model, guide["q"][-1], obs["center"], radius)
        if next_risk < risk or (next_risk == risk and distance > best + pitch):
            best = distance
            risk = next_risk
            answer = dict(prior, action=a, yaw_deg=yaw, observed_arm_clearance_m=distance)
    return answer
