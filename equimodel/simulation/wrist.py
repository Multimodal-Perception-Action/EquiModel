import json
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CALIBRATION = HERE / "assets/wrist.json"


@lru_cache(maxsize=1)
def _calibration():
    with CALIBRATION.open(encoding="utf8") as stream:
        c = json.load(stream)["fit"]
    return (
        float(c["sensor_polarity"]),
        float(c["raw_signed_empty_weight_N"]),
        np.asarray(c["raw_force_bias_N"]),
        np.asarray(c["raw_torque_bias_Nm"]),
        np.asarray(c["raw_first_moment_at_zero_Nm"]),
        float(c["raw_opening_sum_slope_N"]),
        float(c["raw_opening_difference_slope_N"]),
        np.asarray(c["jaw_axis_in_sensor"]),
        np.asarray(c["sensor_to_tcp_m"]),
    )


def wrench_from_ports(raw_sensor, world_R_sensor, jaw_left_m, jaw_right_m):
    """Convert a physical 6D readout, measured wrist attitude and two jaw encoders to world/TCP."""
    sign, weight, fb, tb, p, ks, kd, axis, tcp = _calibration()
    R = world_R_sensor
    ux, uy, uz = R[2, 0], R[2, 1], R[2, 2]
    shift = ks * (jaw_left_m + jaw_right_m) + kd * (jaw_left_m - jaw_right_m)
    px = p[0] + shift * axis[0]
    py = p[1] + shift * axis[1]
    pz = p[2] + shift * axis[2]
    fx = raw_sensor[0] - fb[0] - weight * ux
    fy = raw_sensor[1] - fb[1] - weight * uy
    fz = raw_sensor[2] - fb[2] - weight * uz
    mx = raw_sensor[3] - tb[0] - (py * uz - pz * uy) - (tcp[1] * fz - tcp[2] * fy)
    my = raw_sensor[4] - tb[1] - (pz * ux - px * uz) - (tcp[2] * fx - tcp[0] * fz)
    mz = raw_sensor[5] - tb[2] - (px * uy - py * ux) - (tcp[0] * fy - tcp[1] * fx)
    pair = np.array(((fx, mx), (fy, my), (fz, mz)))
    return (sign * (R @ pair)).T.reshape(6)


def hardware_wrench(st):
    """Native device adapter. Only raw transducer channels, robot wrist attitude and jaw encoders."""
    d = st.d
    return wrench_from_ports(
        d.sensordata[:6], d.site_xmat[st.wrist].reshape(3, 3), d.qpos[7], d.qpos[8]
    )
