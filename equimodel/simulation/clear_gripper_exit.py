import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def _clear_exit(material, rotation, jaw, pitch):
    from .equipment import bare_hand

    hand = bare_hand()
    stroke = 0.045
    up = rotation[2].copy()
    pieces = []
    for i, part in enumerate(hand.parts):
        v = part if i == 0 else part + hand.axes[i] * jaw[i - 1]
        nearby = material[
            np.all(
                (material >= v.min(0) - stroke - pitch) & (material <= v.max(0) + stroke + pitch),
                axis=1,
            )
        ]
        if not len(nearby):
            continue
        planes = np.unique(ConvexHull(v).equations.round(10), axis=0)
        signed = nearby @ planes[:, :3].T + planes[:, 3]
        pieces.append((signed, planes[:, :3]))

    def overlaps(direction):
        total = 0.0
        for signed, normals in pieces:
            # Interval along the continuous withdrawal segment during which
            # each material point intersects the expanded gripper polytope.
            speed = normals @ direction
            parallel = np.abs(speed) < 1.0e-9
            lo = np.zeros(len(signed))
            hi = np.full(len(signed), stroke)
            if parallel.any():
                hi[np.any(signed[:, parallel] > pitch, axis=1)] = -1.0
            for choose_lower in (True, False):
                use = speed > 1.0e-9 if choose_lower else speed < -1.0e-9
                if use.any():
                    t = (signed[:, use] - pitch) / speed[use]
                    if choose_lower:
                        lo = np.maximum(lo, t.max(axis=1))
                    else:
                        hi = np.minimum(hi, t.min(axis=1))
            total += np.maximum(0.0, hi - lo).sum()
        return float(total)

    score = overlaps(up)
    if score == 0.0:
        return np.array([0.0, 0.0, 1.0]), [0.0, 0.0]
    best, cost = up, score
    backwards = np.array([0.0, 0.0, -1.0])
    for raw in (
        backwards,
        backwards - up * (backwards @ up),
        backwards + up,
        np.cross([0.0, 1.0, 0.0], up),
        np.cross(up, [0.0, 1.0, 0.0]),
    ):
        if np.linalg.norm(raw) < 1.0e-8:
            continue
        d = raw / np.linalg.norm(raw)
        if d @ up < -1.0e-9:
            continue
        v = overlaps(d)
        if v < cost:
            best, cost = d, v
        if cost == 0.0:
            break
    return rotation @ best, [score, cost]


def choose_exit(material, rotation, jaw, pitch):
    direction, costs = _clear_exit(material, rotation, jaw, pitch)
    backward = -rotation[:, 2]
    if backward[2] > 0.0 or (costs[1] > 0.0 and backward[2] >= 0.0 and backward @ direction < 0.0):
        return backward, costs
    return direction, costs


def handover(io, kin, air, settings, geometry, action, recorder, cartesian):
    from .loaded_boundary import transfer

    tick = io.tick
    world = direction = anchor = None
    last = None

    def sense(jaw):
        nonlocal world
        if jaw > 0.0 and world is None:
            k = io.station.kin()
            r = Rotation.from_quat(k[[5, 6, 7, 4]]).as_matrix()
            world = geometry["loaded_observation"]["points"] @ r.T + k[1:4]
        return tick(jaw)

    def command(xyz, r, ramp):
        nonlocal last
        last = np.array(xyz, copy=True)
        if direction is not None:
            xyz = anchor + (xyz[2] - anchor[2]) * direction
        return cartesian(xyz, r, ramp)

    def record(stage, raw, filtered, z):
        nonlocal direction, anchor
        if stage == 4 and direction is None and world is not None:
            k = io.station.kin()
            r = Rotation.from_quat(k[[5, 6, 7, 4]]).as_matrix()
            material = (world - k[1:4]) @ r
            direction, costs = choose_exit(material, r, k[15:17], geometry["voxel"])
            anchor = last.copy()
            geometry["coupled_audit"]["withdrawal"] = dict(
                direction=direction.tolist(), overlap=costs
            )
        recorder(stage, raw, filtered, z)

    return transfer(io, kin, air, settings, geometry, action, record, command, sense)
