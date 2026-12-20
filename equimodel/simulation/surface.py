import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def ray_intervals(scan):
    """Return both endpoints of every measured axial-depth rounding interval."""
    intr = scan["K"]
    unit = float(scan["depth_unit"])
    lows, highs = [], []
    for depth, mask, frame, tcp, camera in zip(
        scan["frame_depth"],
        scan["frame_mask"],
        scan["frame_R"],
        scan["frame_tcp"],
        scan["frame_camera"],
        strict=True,
    ):
        row, col = np.nonzero((mask == 1) & (depth > 0))
        encoded = depth[row, col].astype(float)
        image_rays = np.column_stack(
            (
                (col - intr[0, 2]) / intr[0, 0],
                (row - intr[1, 2]) / intr[1, 1],
                np.ones(len(encoded)),
            )
        )
        rays = image_rays @ scan["camera_rotations"][int(camera)].T @ frame
        eye = (scan["camera_origins"][int(camera)] - tcp) @ frame
        lows.append(eye + rays * ((encoded - 0.5) * unit)[:, None])
        highs.append(eye + rays * ((encoded + 0.5) * unit)[:, None])
    low, high = np.vstack(lows), np.vstack(highs)
    return low, high, dict(pixels=len(low), narrowed=0)


def basis(normal):
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    first = np.cross(normal, axis)
    first /= np.linalg.norm(first)
    return np.stack((first, np.cross(normal, first)))


def surface_query(low, high, center):
    # The full endpoint hull gives the upper bound. A subset of measured rays
    # can safely lower-bound the support. Include all midpoint/endpoint vertices.
    low, high = low - center, high - center
    mid = 0.5 * (low + high)
    faces = ConvexHull(mid)
    endpoints = np.vstack((low, high))
    outer = ConvexHull(endpoints).vertices
    ids = np.union1d(faces.vertices, outer % len(mid))
    witness, half = mid[ids], 0.5 * (high[ids] - low[ids])
    radius = float(np.linalg.norm(endpoints[outer], axis=1).max())
    endpoint = endpoints[outer]

    def heights(directions):
        a = witness @ directions.T
        err = np.abs(half @ directions.T)
        return (a - err).max(axis=0), (endpoint @ directions.T).max(axis=0)

    return mid, faces, radius, heights


def barrier(normal, beta, radius, heights):
    # Any azimuth lies at chord distance at most this value from the sample ring.
    count = 360
    angles = 2 * np.pi * np.arange(count) / count
    tangents = np.stack((np.cos(angles), np.sin(angles)), axis=1) @ basis(normal)
    ring = np.cos(beta) * normal + np.sin(beta) * tangents
    lower, upper = heights(np.vstack((normal, ring)))
    angular_error = radius * 2.0 * np.sin(beta) * np.sin(np.pi / (2 * count))
    return float(lower[1:].min() - upper[0] - angular_error), float(upper[1:].min() - lower[0])


def propose(scan, prior, center):
    normal = -np.array(prior["action"]["R_world_tcp"])[2]
    low, high, audit = ray_intervals(scan)
    mid, faces, radius, heights = surface_query(low, high, center)
    unit, pitch = float(scan["depth_unit"]), float(scan["cloud_voxel_m"])
    height = float((mid @ normal).max())
    if height <= pitch:
        return [], dict(audit, reason="height_below_reconstruction_scale")
    beta = np.arccos(1.0 - unit / height)
    cap = np.arccos(1.0 - pitch / height)
    original = barrier(normal, beta, radius, heights)
    confidence = single_return_support(low, high, center, normal)
    audit["support_confidence"] = confidence
    audit.update(
        prior_barrier_mm=(1000 * np.asarray(original)).tolist(),
        ring_deg=float(np.rad2deg(beta)),
        search_deg=float(np.rad2deg(cap)),
    )
    if original[0] > 0:
        return [], dict(audit, reason="prior_has_positive_observed_ring")
    possible, seen = [], set()
    for n, offset in zip(faces.equations[:, :3], faces.equations[:, 3], strict=True):
        key = tuple(n.round(10))
        if n @ normal < np.cos(cap) or key in seen:
            continue
        seen.add(key)
        # A midpoint facet is a search seed. A positive ring is tested against
        # ray intervals next; the final action must pass the original robot checks.
        crossing = -offset * n
        if (faces.equations[:, :3] @ crossing + faces.equations[:, 3]).max() > 1.0e-10:
            continue
        lo, hi = barrier(n, beta, radius, heights)
        if lo > 0:
            # Assess the barrier within the neighbourhood of the original orientation.
            shift = np.arccos(np.clip(normal @ n, -1.0, 1.0))
            inner = beta - shift
            if inner <= 0.0:
                continue
            shared_lower, _ = barrier(n, inner, radius, heights)
            # Keep a reorientation only when its observed support can lose at
            # most one raw depth increment on this inner ring.
            if shared_lower >= -unit:
                possible.append((lo, hi, n, shared_lower))
    possible.sort(key=lambda row: -row[0])
    audit.update(positive_candidates=len(possible), reason="searched_local_facets")
    return possible, audit


def refine(scan, settings, prior):
    from .descent import gap_schedule
    from .equipment import bare_hand, collision_robot, observed_table
    from .joint_path import guarded_arm_path
    from .load_registered_surface import archived_material_coordinates
    from .reachability import action_for_pose, approach_stages
    from .support_face_placement import margin, observe_held_workpiece

    obs = observe_held_workpiece(scan)
    options, audit = propose(scan, prior, obs["center"])
    baseline = dict(prior, surface_observation=audit)
    if not options:
        return baseline
    raw = np.vstack(archived_material_coordinates(scan)[0])
    vertices = raw[ConvexHull(raw).vertices]
    hardware = bare_hand()
    envelope = np.vstack(
        [
            hardware.parts[0],
            *[
                part + opening * hardware.axes[i]
                for i, part in enumerate(hardware.parts[1:], 1)
                for opening in (obs["jaw"][i - 1], 0.036)
            ],
        ]
    )
    kin = scan["air_history"][-1]
    table = observed_table(scan)
    edges = np.asarray(table["halfspaces"])
    hand, xy = obs["hand"], kin[26:28]
    reference = Rotation.from_quat(kin[[30, 31, 32, 29]]).as_matrix()
    start = obs["tcp"][2] - obs["plane"] + (obs["vertices"] @ hand[2]).min()
    schedule = gap_schedule(float(start), settings[2], settings[1])
    robot = collision_robot(vertices, table)
    # Keep the prior in-plane heading and all original clearance/path predicates.
    yaw = int(prior.get("yaw_deg", 0))
    unit, pitch = float(scan["depth_unit"]), float(scan["cloud_voxel_m"])
    for lower, upper, n, shared_lower in options:
        top = float((vertices @ n).max())
        clearance = top - float((envelope @ n).max())
        if clearance <= unit:
            continue
        action = action_for_pose(n, hand, vertices, obs["plane"], xy, yaw)
        rotation = np.asarray(action["R_world_tcp"])
        for band in (unit, pitch):
            points = raw[top - raw @ n <= band]
            visible = np.all(
                (points @ rotation[:2].T + xy) @ edges[:, :2].T + edges[:, 2] <= 1.0e-10, axis=1
            )
            distance = margin(points[visible], obs["center"], n)
            if distance <= 0:
                continue
            stages = approach_stages(
                hand,
                obs["tcp"],
                reference,
                rotation,
                obs["vertices"],
                action,
                table["height_m"],
                schedule,
            )
            if not guarded_arm_path(robot, kin[8:17], obs["tcp"], hand, stages, margin=pitch):
                break
            angle = float(
                np.rad2deg(
                    np.arccos(np.clip(-np.array(prior["action"]["R_world_tcp"])[2] @ n, -1, 1))
                )
            )
            return dict(
                prior,
                action=action,
                policy_branch="measured_local_depth_surface",
                normal_tcp=n.tolist(),
                visible_contact_margin_mm=1000 * distance,
                support_height_mm=1000 * (top - obs["center"] @ n),
                commanded_finger_clearance_mm=1000 * clearance,
                support_band_mm=1000 * band,
                raw_near_count=len(points),
                raw_near_inside=int(visible.sum()),
                surface_observation=dict(
                    audit,
                    selected_barrier_mm=[1000 * lower, 1000 * upper],
                    adjustment_deg=angle,
                    shared_lower_mm=1000 * shared_lower,
                ),
            )
    return dict(
        baseline, surface_observation=dict(audit, reason="no_eligible_executable_candidate")
    )


def signed_margin(points):
    """Distance to the supporting polygon boundary; negative outside."""
    points = np.unique(np.round(points, 12), axis=0)
    if len(points) == 1:
        return -float(np.linalg.norm(points[0]))
    if len(points) == 2 or np.linalg.matrix_rank(points - points.mean(0), tol=1e-11) == 1:
        _, _, vt = np.linalg.svd(points - points.mean(0), full_matrices=False)
        axis = points @ vt[0]
        poly = points[[axis.argmin(), axis.argmax()]]
        inside = False
    else:
        boundary = ConvexHull(points)
        poly = points[boundary.vertices]
        inside = max(boundary.equations[:, 2]) <= 0.0
    edge = np.roll(poly, -1, axis=0) - poly
    along = np.clip(-(edge * poly).sum(1) / np.maximum((edge**2).sum(1), 1e-24), 0.0, 1.0)
    distance = np.linalg.norm(poly + along[:, None] * edge, axis=1).min()
    return float(distance if inside else -distance)


def single_return_support(low, high, center, normal):
    """Return signed metric margins for the strongest possible supporting-hull test.

    low, high: paired measured XYZ endpoints in the tool frame, in metres.
    center: wrist-estimated COM in the same frame. normal: toward-table unit vector.
    Positive margin means the outer set of eligible contacts could contain the COM.
    Fields with _mm suffix are in millimetres. The boolean uses only a change of sign.
    """
    if len(low) < 2:
        return dict(
            possible_returns=len(low),
            geometric_boundary_returns=len(low),
            outer_margin_mm=None,
            worst_deletion_margin_mm=None,
            limiting_ray=None,
            single_return_critical=False,
            initially_outside=None,
            insufficient_observations=True,
        )
    first_axis = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
    first_axis /= np.linalg.norm(first_axis)
    tangent = np.stack((first_axis, np.cross(normal, first_axis)))
    low, high = low - center, high - center
    a, b = low @ normal, high @ normal
    lower = np.minimum(a, b)
    upper = np.maximum(a, b)
    first = int(np.argmax(lower))
    greatest = lower[first]
    second = np.partition(lower, -2)[-2]
    source = np.flatnonzero(upper >= greatest - 1e-15)
    expanded = np.flatnonzero((upper >= second - 1e-15) & (np.arange(len(lower)) != first))

    def margins(ids):
        if not len(ids):
            return -np.inf
        return 1000 * signed_margin(np.vstack((low[ids] @ tangent.T, high[ids] @ tangent.T)))

    cloud = np.vstack((low[source] @ tangent.T, high[source] @ tangent.T))
    if len(cloud) > 2 and np.linalg.matrix_rank(cloud - cloud.mean(0), tol=1e-11) == 2:
        candidates = source[np.unique(ConvexHull(cloud).vertices % len(source))]
    else:
        candidates = source
    candidates = np.union1d(candidates, [first])
    original = margins(source)
    smallest = original
    worst = None
    for i in candidates:
        retain = expanded if i == first else source[source != i]
        m = margins(retain)
        if m < smallest:
            smallest = m
            worst = int(i)
    return dict(
        possible_returns=len(source),
        geometric_boundary_returns=len(candidates),
        outer_margin_mm=float(original),
        worst_deletion_margin_mm=float(smallest),
        limiting_ray=worst,
        single_return_critical=bool(original >= 0.0 and smallest < 0.0),
        initially_outside=bool(original < 0.0),
    )
