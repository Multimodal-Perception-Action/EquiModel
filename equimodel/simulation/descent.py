import numpy as np

from .signals import smooth

DT = 0.001


def gap_schedule(initial, speed, dwell):
    if not np.isfinite(initial) or initial <= 0.0:
        raise ValueError("Airborne scheduling outside a positive measured gap")
    gap = initial
    seq = []
    while gap > 0.0 and len(seq) < 20000:
        v = speed * (0.0015 + 0.0195 * smooth((gap - 0.0010) / 0.007))
        gap -= DT * v * smooth(len(seq) * DT / 0.18)
        seq.append(gap)
    if len(seq) >= 20000 or len(seq) <= 1200 or seq[1200] <= 0.0:
        raise ValueError("Airborne scheduling outside the supported wrist-turn interval")
    for _ in range(round((0.60 + dwell) / DT)):
        gap -= DT * 0.0025 * speed
        seq.append(gap)
    return np.asarray(seq)


def near_schedule(initial, speed, dwell):
    if not np.isfinite(initial) or initial <= 0:
        raise ValueError("No positive observed gap")
    gap = initial
    seq = []
    while gap > 0 and len(seq) < 200000:
        v = min(0.005, speed * (0.0015 + 0.0195 * smooth((gap - 0.0010) / 0.007)))
        gap -= 0.001 * v * smooth(len(seq) * 0.001 / 0.18)
        seq.append(gap)
    if len(seq) >= 200000:
        raise ValueError("Approach timeout")
    for _ in range(round((0.60 + dwell) / 0.001)):
        gap -= 0.001 * 0.0025 * speed
        seq.append(gap)
    return np.asarray(seq)
