from hashlib import sha256

import mujoco as mj
import numpy as np

FIELDS = [
    "t",
    "stage",
    "support_z",
    "hand_z",
    "contact_bits",
    "robot_table",
    "obj_x",
    "obj_y",
    "obj_z",
    "obj_qw",
    "obj_qx",
    "obj_qy",
    "obj_qz",
    "linear_speed",
    "angular_speed",
    "tcp_z",
    "jaw_width",
    "wrist_fx",
    "wrist_fy",
    "wrist_fz",
    "wrist_mx",
    "wrist_my",
    "wrist_mz",
    "filtered_wrist_z",
    "z_target",
    "pitch_cmd_deg",
]
STATE = mj.mjtState.mjSTATE_INTEGRATION


def smooth(t):
    x = min(1.0, max(0.0, t))
    return x * x * (3 - 2 * x)


def note_row(st, stage, sensed, filtered, z, pitch):
    a, b, c, bench = st.truth()
    d = st.d
    vel = d.qvel[st.jdof : st.jdof + 6]
    row = [
        d.time - st.dt,
        stage,
        a,
        b,
        c,
        int(bench),
        *d.xpos[st.body],
        *d.xquat[st.body],
        np.linalg.norm(vel[:3]),
        np.linalg.norm(vel[3:]),
        d.site_xpos[st.tcp, 2],
        sum(d.qpos[7:9]),
        *sensed,
        filtered[2],
        z,
        pitch,
    ]
    observer = getattr(st, "trajectory_observer", None)
    if observer is not None:
        observer(row)
    return row


KEYS = (
    "K",
    "camera_origins",
    "camera_rotations",
    "depth_unit",
    "cloud_voxel_m",
    "frame_tag",
    "frame_camera",
    "frame_t",
    "frame_tcp",
    "frame_R",
    "frame_depth",
    "frame_mask",
    "air_history",
)


CLOCK = (0.28, 0.12, 1.0)
SENSOR_KEYS = (*KEYS, "frame_q")


def scan_fingerprint(scan):
    h = sha256()
    for key in SENSOR_KEYS:
        if key in scan:
            a = np.asarray(scan[key])
            h.update(repr((key, a.shape, a.dtype.str)).encode())
            h.update(a.tobytes())
    return h.hexdigest()
