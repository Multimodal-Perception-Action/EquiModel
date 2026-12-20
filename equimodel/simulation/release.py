import numpy as np
from scipy.spatial.transform import Rotation

from .descent import gap_schedule, near_schedule
from .signals import smooth
from .stereo_depth import PROJECT_RANGE

DT = 0.001


def release(sensor, kin, air, settings, geometry, action, recorder, cartesian, tick):
    probe, dwell, speed = settings
    f = np.asarray(air).copy()
    sensor.filtered_wrench = f.copy()
    filtered = sensor.filtered_wrench.copy()
    vertices = geometry["observed"]
    plane = geometry["plane"]
    hand = geometry["hand"]
    tcp = geometry["start"]
    target = np.asarray(action["R_world_tcp"])
    spin = np.asarray(action["spin_world_rad"])
    xy = kin[26:28]
    ref = Rotation.from_quat(kin[[30, 31, 32, 29]]).as_matrix()
    turn = Rotation.from_matrix(target @ ref.T).as_rotvec()
    scan = geometry["minimal_scan"]
    unit = float(scan["depth_unit"])
    clipped = all(
        np.any((mask == 1) & (depth * unit <= PROJECT_RANGE[0] + unit))
        for depth, mask in zip(scan["frame_depth"], scan["frame_mask"])
    )
    schedule_fn = near_schedule if clipped else gap_schedule
    schedule = schedule_fn(float(tcp[2] - plane + (vertices @ hand[2]).min()), speed, dwell)
    z = float(tcp[2])
    detected = False
    transfer_dwell = 0.0
    last_R = ref.copy()
    for i, gap in enumerate(schedule):
        t = i * DT
        filtered = sensor.filtered_wrench.copy()
        load = f[2] - filtered[2]
        if not detected:
            transfer_dwell = (
                transfer_dwell + DT if gap < 0.006 and load > max(0.055, 0.17 * f[2]) else 0.0
            )
            detected = transfer_dwell >= 0.012
        if detected:
            z -= DT * np.clip(0.007 * (probe * f[2] - load), -0.012, 0.007)
        if i % 5 == 0:
            blend = smooth(t / 1.20)
            last_R = Rotation.from_rotvec(blend * turn).as_matrix() @ ref
            if not detected:
                H = Rotation.from_rotvec(blend * spin).as_matrix() @ hand
                z = plane - (vertices @ H[2]).min() + gap
            cartesian(np.r_[xy, z], last_R, False)
        w = tick(0.0)
        filtered = sensor.filtered_wrench.copy()
        recorder(int(detected), w, filtered, z)
    # The two durations and release command are fixed firmware settings, shared across tools and mass layouts.
    for segment, duration, opening, horizon, initial in (
        (0, 0.36, 0.16, 0.20, probe),
        (1, 0.195, 0.315, 1.15, None),
    ):
        if initial is None:
            initial = float(np.clip((f[2] - filtered[2]) / max(0.15, f[2]), 0.0, 1.0))
        retreat = None
        for i in range(round(horizon / DT)):
            t = i * DT
            stage = 2 if t < duration else 3 if t < duration + opening else 4
            if segment == 1 and i == round(duration / DT):
                from .matched_load import correct_pose

                xy, z, last_R, w, _ = correct_pose(
                    sensor, kin, air, geometry, last_R, xy, z, filtered, recorder
                )
            if stage < 4:
                transfer = (f[2] - filtered[2]) / max(f[2], 0.15)
                desired = initial + (0.91 - initial) * smooth(t / duration) if stage == 2 else 0.94
                z -= np.clip(0.0007 * f[2] * (desired - transfer), -0.012, 0.008) * DT
                jaw = 0.0 if stage == 2 else 0.036 * smooth((t - duration) / opening)
            else:
                if retreat is None:
                    retreat = z
                z = retreat + 0.045 * smooth((t - duration - opening) / 0.34)
                jaw = 0.036
            if i % 5 == 0:
                cartesian(np.r_[xy, z], last_R, segment == 0 or 0.20 + t < 0.5 - 1e-7)
            w = tick(jaw)
            filtered = sensor.filtered_wrench.copy()
            recorder(stage, w, filtered, z)
    if clipped:
        geometry["coupled_audit"]["near_range_guard"] = True
