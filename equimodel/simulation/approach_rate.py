import numpy as np
from scipy.spatial.transform import Rotation


def place(io, kin, air, settings, geometry, action, record):
    from .clear_gripper_exit import handover

    observed = geometry["loaded_observation"]
    shell = observed["vertices"]
    plane = observed["plane"]
    previous = kin[26:29].copy()
    rotation = Rotation.from_quat(kin[[30, 31, 32, 29]]).as_matrix()
    cartesian = io.cartesian
    tick = io.tick
    active = True
    current_stage = 0
    added = 0

    def commanded(xyz, R, ramp):
        nonlocal previous, rotation, added
        if active:
            turn = Rotation.from_matrix(R @ rotation.T).as_rotvec()
            start = shell @ rotation[2] + previous[2] - plane
            end = shell @ R[2] + xyz[2] - plane
            # Include measured Cartesian tracking lag in the same
            # material-point coordinate used to schedule contact.
            k = io.station.kin()
            measured = Rotation.from_quat(k[[5, 6, 7, 4]]).as_matrix()
            lag = np.max(np.abs(shell @ (rotation[2] - measured[2]) + previous[2] - k[3]))
            close = (
                np.ones(len(start), dtype=bool)
                if current_stage == 1 or "observed_arm_clearance_m" in action
                else np.minimum(start, end) <= 0.007 + lag
            )
            if close.any():
                distance = max(0.0, float((start - end)[close].max()))
                count = max(
                    1,
                    int(
                        np.ceil(
                            distance
                            / (
                                0.005
                                * (
                                    0.0015 * settings[2]
                                    if np.linalg.norm(turn) > 1.0e-6
                                    else 0.0025
                                )
                            )
                        )
                    ),
                )
                for j in range(1, count):
                    frac = j / count
                    pos = previous + frac * (xyz - previous)
                    rot = Rotation.from_rotvec(frac * turn).as_matrix() @ rotation
                    cartesian(pos, rot, ramp)
                    for _ in range(5):
                        wrench = tick(0.0)
                        record(current_stage, wrench, io.filtered_wrench, pos[2])
                    added += 5
        previous, rotation = np.asarray(xyz).copy(), np.asarray(R).copy()
        return cartesian(xyz, R, ramp)

    def capture(stage, raw, filtered, z):
        nonlocal active, current_stage
        current_stage = stage
        if stage >= 2:
            active = False
        record(stage, raw, filtered, z)

    handover(io, kin, air, settings, geometry, action, capture, commanded)
    geometry["coupled_audit"]["approach_extra_ticks"] = added
