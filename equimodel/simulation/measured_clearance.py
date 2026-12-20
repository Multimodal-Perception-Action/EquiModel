import numpy as np
from scipy.spatial.transform import Rotation


def clear_route(normals, surface, hand, center, pitch, unit):
    """Certify the minimum gap along every measured move, including its diagonal swing."""
    material = surface - center
    fingers = hand - center
    lipschitz = np.linalg.norm(material, axis=1).max() + np.linalg.norm(fingers, axis=1).max()

    def gap(R):
        return float(np.min(fingers @ R[2]) - np.min(material @ R[2]))

    gaps = [gap(R) for R in normals]
    if min(gaps) <= pitch:
        return False, min(gaps)

    def edge(A, B):
        w = Rotation.from_matrix(B @ A.T).as_rotvec()
        length = float(np.linalg.norm(w))
        count = max(1, int(np.ceil(length * lipschitz / unit)))
        intervals = [((k + 0.5) / count, 0.5 / count) for k in range(count)]
        while intervals:
            t, radius = intervals.pop()
            mid = Rotation.from_rotvec(t * w).as_matrix() @ A
            clearance = gap(mid)
            if clearance <= pitch:
                return False
            if clearance - radius * length * lipschitz <= pitch:
                radius *= 0.5
                if t - radius == t or t + radius == t:
                    return False
                intervals.extend(((t - radius, radius), (t + radius, radius)))
        return True

    # At the end of acquisition the neutral pose may go back to any measured pose.
    pairs = [(a, b) for a, b in zip(normals, normals[1:])]
    pairs.extend((normals[0], n) for n in normals[1:-1])
    return all(edge(a, b) for a, b in pairs), min(gaps)
