import hashlib
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .collect import DT, Instrumented, quat
from .signals import STATE
from .wrist import hardware_wrench


def save(path, values):
    temp = path.with_suffix(".writing")
    with temp.open("wb") as f:
        np.savez_compressed(f, **values)
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_of(plant):
    state = np.empty(mj.mj_stateSize(plant.m, STATE))
    mj.mj_getState(plant.m, plant.d, state, STATE)
    return state


SEED = 20261129
REFERENCE_LIFT_M = 0.100
MAX_LINEAR_SPEED_M_S = 0.001
MAX_ANGULAR_SPEED_RAD_S = np.deg2rad(0.5)
MAX_FINGER_OVERLAP_M = 0.001


def pose_angles(row):
    k = int(row.get("pose_seed_index", row["pose_index"]))
    i, g = int(row["object_index"]), int(row["grasp_index"])
    if min(i, g, k) < 0 or k >= 30:
        raise ValueError("Invalid object, grasp or pose sequence index")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, i, g, k])))
    angles = (
        (0.0, 0.0)
        if k == 0
        else (rng.uniform(0.0, 2.0 * np.pi), np.arccos(rng.uniform(np.cos(np.deg2rad(15.0)), 1.0)))
    )
    if "azimuth_rad" in row or "tilt_rad" in row:
        supplied = np.array([row["azimuth_rad"], row["tilt_rad"]], float)
        if not np.allclose(supplied, angles, atol=2.0e-14, rtol=0.0):
            raise ValueError("Manifest wrist angles differ from the registered PCG64 stream")
    return tuple(map(float, angles))


def _transform(R, p):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = R, p
    return t


def _pose(st, body):
    return _transform(st.d.xmat[body].reshape(3, 3), st.d.xpos[body])


def _tcp(st):
    return _transform(st.d.site_xmat[st.tcp].reshape(3, 3), st.d.site_xpos[st.tcp])


def _relative(st):
    return np.linalg.solve(_tcp(st), _pose(st, st.body))


def _grasp(row):
    return {**row, **row.get("grasp", {})}


def station(row):
    g = _grasp(row)
    s = Instrumented(
        row.get("asset_key", row["shape"]),
        "model",
        0.0,
        DT,
        bench_profile="wide",
        calibrated_wrist=True,
        fixed_grasp=True,
        table_profile=int(row.get("table", 0)),
        grasp_region=int(g.get("grip", 0)),
        grasp_anchor=g.get("grasp_anchor"),
        grasp_roll_deg=g.get("grasp_roll_deg"),
    )
    s.wrench = lambda: hardware_wrench(s)
    return s


def _setup_grasp(st, row):
    g = _grasp(row)
    if "T_tcp_object" in g:
        rel = np.asarray(g["T_tcp_object"], float)
    elif "body_from_tcp_R" in g:
        rel = np.linalg.inv(_transform(g["body_from_tcp_R"], g["body_from_tcp_t"]))
    elif "T_hand_object" in g:
        hand_to_tcp = np.linalg.solve(_pose(st, st.hand), _tcp(st))
        rel = np.linalg.solve(hand_to_tcp, np.asarray(g["T_hand_object"], float))
    else:
        raise ValueError("A new asset requires the measured lifted hand-to-object transform")
    if (
        rel.shape != (4, 4)
        or not np.all(np.isfinite(rel))
        or not np.allclose(rel[3], [0, 0, 0, 1], atol=1.0e-9, rtol=0.0)
        or not np.allclose(rel[:3, :3].T @ rel[:3, :3], np.eye(3), atol=1.0e-7, rtol=0.0)
        or not np.isclose(np.linalg.det(rel[:3, :3]), 1.0, atol=1.0e-7, rtol=0.0)
    ):
        raise ValueError("Invalid measured rigid transform")
    jaw = g.get("jaw_qpos_m", g.get("jaw_m"))
    if jaw is None:
        raise ValueError("Expected both measured finger positions")
    jaw = np.asarray(jaw, float)
    if (
        jaw.shape != (2,)
        or not np.all(np.isfinite(jaw))
        or np.any(jaw < st.m.jnt_range[7:9, 0] - 0.0005)
        or np.any(jaw > st.m.jnt_range[7:9, 1] + 0.0005)
    ):
        raise ValueError("Invalid measured finger encoders")
    return rel, jaw


def _ik(st, p, R):
    for _ in range(100):
        mj.mj_forward(st.m, st.d)
        actual = _tcp(st)
        error = np.r_[p - actual[:3, 3], Rotation.from_matrix(R @ actual[:3, :3].T).as_rotvec()]
        if np.linalg.norm(error) < 1.0e-8:
            return True
        mj.mj_jacSite(st.m, st.d, st.jacp, st.jacr, st.tcp)
        J = np.vstack((st.jacp[:, :7], st.jacr[:, :7]))
        update = J.T @ np.linalg.solve(J @ J.T + 0.0001 * np.eye(6), error)
        st.d.qpos[:7] = np.clip(
            st.d.qpos[:7] + np.clip(update, -0.075, 0.075), *st.m.jnt_range[:7].T
        )
    return False


def _target(st, p, R):
    st.start = p.copy()
    st.armR = R.copy()
    st.ref = np.r_[p, quat(R)]
    st.v = R[:, 1].copy()
    st.v[2] = 0.0
    st.v /= np.linalg.norm(st.v)
    st.u = np.cross(st.v, [0.0, 0.0, 1.0])
    st.extra_free_travel_m = REFERENCE_LIFT_M
    st.sign = 1.0


def start_fingerprint(st):
    state = state_of(st)
    h = sha256(state.tobytes())
    h.update(st.d.eq_active.tobytes())
    h.update(st.m.eq_data[st.grasp_equality].tobytes())
    return h.hexdigest()


def _penetration(st):
    a, b = st.d.contact.geom1, st.d.contact.geom2
    mask = (st.isobj[a] & st.gripper[b]) | (st.isobj[b] & st.gripper[a])
    return float(max(0.0, -np.min(st.d.contact.dist[mask], initial=0.0)))


def prepare_start(row, snapshot_path):
    """Construct a numerical held reset from private admission data, without requesting a policy."""
    path = Path(snapshot_path)
    st = station(row)
    rel, jaw = _setup_grasp(st, row)
    azimuth, tilt = pose_angles(row)
    base = dict(
        case_id=row["case_id"],
        asset_key=row.get("asset_key", row["shape"]),
        azimuth_rad=azimuth,
        tilt_rad=tilt,
        pose_index=int(row["pose_index"]),
        pose_seed_index=int(row.get("pose_seed_index", row["pose_index"])),
    )
    ref_tcp = _tcp(st)
    hand_from_tcp = np.linalg.solve(_pose(st, st.hand), ref_tcp)
    ref_wrist = st.d.site_xpos[st.wrist].copy() + [0.0, 0.0, REFERENCE_LIFT_M]
    axis = [np.cos(azimuth), np.sin(azimuth), 0.0]
    R = Rotation.from_rotvec(tilt * np.asarray(axis)).as_matrix() @ ref_tcp[:3, :3]
    p = ref_wrist + R @ (ref_tcp[:3, :3].T @ (ref_tcp[:3, 3] - st.d.site_xpos[st.wrist]))
    if not _ik(st, p, R):
        return dict(base, status="rejected", reason="unreachable_reference_wrist")
    _target(st, p, R)
    obj = _tcp(st) @ rel
    st.d.qpos[st.jpos : st.jpos + 7] = np.r_[obj[:3, 3], quat(obj[:3, :3])]
    st.d.qpos[7:9] = jaw
    st.d.qvel[:] = 0.0
    st.d.ctrl[:7] = st.d.qpos[:7]
    # The same measured transform sets the weld for every orientation of this grasp.
    hand_from_obj = hand_from_tcp @ rel
    eq = st.m.eq_data[st.grasp_equality]
    eq[3:6], eq[6:10] = hand_from_obj[:3, 3], quat(hand_from_obj[:3, :3])
    st.d.eq_active[st.grasp_equality] = 1
    mj.mj_forward(st.m, st.d)
    speeds = []
    for i in range(2010):
        if i % 5 == 0:
            st.servo(p, R)
        st.step(0.0)
        if i >= 910:
            v = st.d.qvel[st.jdof : st.jdof + 6]
            speeds.append([np.linalg.norm(v[:3]), np.linalg.norm(v[3:])])
        if i >= 1009 and (i - 1009) % 100 == 0:
            vmax = np.max(speeds[-100:], axis=0)
            if vmax[0] <= MAX_LINEAR_SPEED_M_S and vmax[1] <= MAX_ANGULAR_SPEED_RAD_S:
                break
    mj.mj_forward(st.m, st.d)
    support, _, bits, robot_table = st.truth()
    actual = _relative(st)
    gap = float(
        np.min(st.hull @ st.d.xmat[st.body].reshape(3, 3)[2] + st.d.xpos[st.body, 2]) - st.tabletop
    )
    penetration = _penetration(st)
    rot_error = Rotation.from_matrix(actual[:3, :3] @ rel[:3, :3].T).magnitude()
    wrist_error = Rotation.from_matrix(_tcp(st)[:3, :3] @ R.T).magnitude()
    drift = float(np.linalg.norm(actual[:3, 3] - rel[:3, 3]))
    checks = dict(
        reachable=bool(
            wrist_error < np.deg2rad(0.25)
            and np.linalg.norm(st.d.site_xpos[st.wrist] - ref_wrist) < 0.001
        ),
        stationary=bool(vmax[0] <= MAX_LINEAR_SPEED_M_S and vmax[1] <= MAX_ANGULAR_SPEED_RAD_S),
        suspended=bool(gap > 0.0 and support <= 1.0e-7 and not robot_table),
        held=bool((bits & 3) == 3 and st.d.eq_active[st.grasp_equality]),
        rigid_grasp=bool(drift < 0.0005 and rot_error < np.deg2rad(0.1)),
        no_abnormal_overlap=penetration <= MAX_FINGER_OVERLAP_M,
        normal_integrator=not any(w.number for w in st.d.warning),
    )
    result = dict(
        base,
        checks=checks,
        preparation_s=float(st.d.time),
        max_object_speed_m_s=float(vmax[0]),
        max_object_angular_speed_rad_s=float(vmax[1]),
        gap_m=gap,
        finger_overlap_m=penetration,
        measured_jaw_m=st.d.qpos[7:9].tolist(),
        target_T_tcp_object=rel.tolist(),
        actual_T_tcp_object=actual.tolist(),
        hand_object_translation_error_m=drift,
        hand_object_rotation_error_deg=float(np.rad2deg(rot_error)),
        target_R_world_tcp=R.tolist(),
        actual_T_world_tcp=_tcp(st).tolist(),
        actual_wrist_xyz_m=st.d.site_xpos[st.wrist].tolist(),
        actual_arm_q=st.d.qpos[:7].tolist(),
    )
    if not all(checks.values()):
        return dict(
            result, status="rejected", reason=",".join(k for k, ok in checks.items() if not ok)
        )
    # The complete integrator state, including the solver warm-start, is the shared initial condition.
    path.parent.mkdir(parents=True, exist_ok=True)
    source = start_fingerprint(st)
    if path.exists():
        with np.load(path, allow_pickle=False) as previous:
            if (
                str(previous["case_id"]) != row["case_id"]
                or str(previous["asset_key"]) != base["asset_key"]
                or str(previous["start_sha256"]) != source
                or not np.array_equal(previous["state"], state_of(st))
            ):
                raise ValueError("A different or damaged snapshot already occupies this path")
    else:
        save(
            path,
            dict(
                state=state_of(st),
                equality=eq.copy(),
                start=p,
                rotation=R,
                ref=st.ref,
                target_T_tcp_object=rel,
                asset_key=base["asset_key"],
                case_id=row["case_id"],
                initial_wrench=st.wrench(),
                start_sha256=source,
                dt=DT,
                mujoco_version=mj.__version__,
            ),
        )
    return dict(
        result,
        status="admitted",
        start_sha256=source,
        snapshot_path=str(path.resolve()),
        snapshot_sha256=digest(path),
    )


def restore_start(row, snapshot_path):
    path = Path(snapshot_path)
    expected = row.get("snapshot_sha256")
    if expected and digest(path) != expected:
        raise ValueError("Frozen snapshot file hash mismatch")
    st = station(row)
    with np.load(path, allow_pickle=False) as pack:
        if (
            str(pack["asset_key"]) != row.get("asset_key", row["shape"])
            or str(pack["case_id"]) != row["case_id"]
        ):
            raise ValueError("Unexpected asset or case in the private state snapshot")
        if str(pack["mujoco_version"]) != mj.__version__ or float(pack["dt"]) != DT:
            raise ValueError("Different simulator or integration step")
        _target(st, pack["start"], pack["rotation"])
        st.ref = pack["ref"].copy()
        st.m.eq_data[st.grasp_equality] = pack["equality"]
        state = pack["state"]
        mj.mj_setState(st.m, st.d, state, STATE)
        mj.mj_forward(st.m, st.d)
        mj.mj_setState(st.m, st.d, state, STATE)
        origin = start_fingerprint(st)
        if str(pack["start_sha256"]) != origin or (
            row.get("start_sha256") and row["start_sha256"] != origin
        ):
            raise ValueError("Changed numerical start after snapshot restoration")
        at_rest = pack["initial_wrench"].copy()
    st.setup = lambda: (at_rest.copy(), {})
    return st, origin
