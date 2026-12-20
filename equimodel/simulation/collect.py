import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation, Slerp

from .scene import GRASP_PATH_BIT, Station
from .signals import smooth

DT = 0.001
INPLACE_PROFILES = {
    "gemini305_inplace_up8": (8.0, 0.0),
    "gemini305_inplace_level": (0.0, 45.0),
    "gemini305_up8_inplace_scan": (8.0, 0.0),
    "gemini305_level_inplace_scan": (0.0, 45.0),
    "gemini305_oblique8_inplace_scan": (8.0, 45.0),
    "gemini305_oblique8_inplace": (8.0, 45.0),
    "gemini305_oblique8_clearance": (8.0, 45.0),
}
DEFAULT_GEOMETRY = "gemini305_oblique8_clearance"
STANDARD_SCAN = ((0.0, 0.0, "air"), (0.018, 32.0, "rolled"), (0.0, 0.0, "returned"))


def quat(R):
    return Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]


class Instrumented(Station):
    def servo(self, pos, rotation):
        self.ref = np.r_[pos, quat(rotation)]
        super().servo(pos, rotation)

    def kin(self):
        s, d = self, self.d
        return np.r_[
            d.time - self.dt,
            d.site_xpos[s.tcp],
            quat(d.site_xmat[s.tcp].reshape(3, 3)),
            d.qpos[:9],
            d.qvel[:9],
            s.ref,
            d.ctrl[:7],
        ]


def inplace_route(s, camera, stages, twist_deg=0.0):
    """Turn about one fixed TCP. Only the camera orientation specifies the target."""
    start_axis = s.armR[:, 2]
    face = -camera.rot[0, :, 2]
    cross = np.cross(start_axis, face)
    sine = np.linalg.norm(cross)
    face_angle = np.degrees(np.arctan2(sine, start_axis @ face))
    axis = cross / sine if sine > 1.0e-8 else s.armR[:, 0]
    path = [(0.0, 0.0, "air")]
    poses = {}
    for tag, angle in stages:
        turn = face_angle if angle is None else angle
        rot = Rotation.from_rotvec(np.deg2rad(turn) * axis)
        if twist_deg and face_angle > 1.0e-6:
            approach = rot.apply(start_axis)
            rot = Rotation.from_rotvec(np.deg2rad(twist_deg * turn / face_angle) * approach) * rot
        rv = rot.as_rotvec()
        norm = np.linalg.norm(rv)
        poses[tag] = (s.start.copy(), float(np.rad2deg(norm)), rv / norm if norm > 1.0e-8 else axis)
        path.append((0.0, float(np.rad2deg(norm)), tag))
    path.append((0.0, 0.0, "returned"))
    return path, poses


def clearance_display(s, camera, stages, poses, audit):
    """Choose the wrist twist from the first observed depth image, before leaving the held pose."""
    yield (0.0, 0.0, "air")
    frame = camera.frames[-1]
    points = camera.points(frame, 1) - frame["tcp"]
    if len(points) >= 4:
        try:
            points = points[ConvexHull(points).vertices]
        except QhullError:
            pass
    z = frame["tcp"][2] - camera.table_z()
    audit["predicted_visible_clearance_mm"] = {}
    for twist in (0.0, -30.0, 30.0, -60.0, 60.0, -90.0, 90.0):
        if not len(points):
            break
        route, targets = inplace_route(s, camera, stages, twist)
        rotations = [Rotation.identity()]
        for tag, _ in stages:
            _, angle, axis = targets[tag]
            rotations.append(Rotation.from_rotvec(np.deg2rad(angle) * axis))
        rotations.append(Rotation.identity())
        poses_at_stops = Rotation.concatenate(rotations)
        # The servo follows the shortest rotation between these same orientations.
        # Bound unsampled vertical motion by radius times half the angular sample interval.
        arc = (poses_at_stops[1:] * poses_at_stops[:-1].inv()).magnitude()
        subdivisions = max(1, int(np.ceil(arc.max() / np.deg2rad(2.0))))
        t = np.linspace(0.0, len(arc), len(arc) * subdivisions + 1)
        R = Slerp(np.arange(len(rotations)), poses_at_stops)(t).as_matrix()
        clearance = (
            z
            + (points @ R[:, 2, :].T).min()
            - np.linalg.norm(points, axis=1).max() * arc.max() / (2.0 * subdivisions)
        )
        audit["predicted_visible_clearance_mm"][str(twist)] = float(1000.0 * clearance)
        if clearance >= 0.012:
            audit["display_twist_deg"] = twist
            poses.update(targets)
            yield from route[1:]
            return
    # Preserve a record of the stationary, unqualified setup when the first view
    # cannot establish a clear sweep. The angular check excludes it from model data.
    audit["display_twist_deg"] = None
    yield (0.0, 0.0, "rolled")
    yield (0.0, 0.0, "presented")
    yield (0.0, 0.0, "returned")


def scan(s, camera, *, path=STANDARD_SCAN, pose_overrides=None):
    initial_static, diag = s.setup()
    rows = []
    worst_support = 0.0
    fingers_ok = True
    # The fixed camera sees the tool physically rotate in the two fingers.
    # Only measured end-effector motion is used to register the depth images.
    z0, roll0 = 0.0, 0.0
    axis0 = s.u
    pos0 = s.start.copy()
    previous_custom = False
    robot_touched_table = False
    scan_observer = getattr(s, "scan_observer", None)
    continuous_grasp_check = s.calibrated_wrist or scan_observer is not None
    for dz, roll, tag in path:
        custom = bool(pose_overrides and tag in pose_overrides)
        pos, roll, axis = (
            pose_overrides[tag] if custom else (s.start + np.array([0.0, 0.0, dz]), roll, s.u)
        )
        same_axis = np.array_equal(axis0, axis)
        distance = abs(roll - roll0)
        if not same_axis:
            first = Rotation.from_rotvec(np.deg2rad(roll0) * axis0)
            last = Rotation.from_rotvec(np.deg2rad(roll) * axis)
            turn = (last * first.inv()).as_rotvec()
            distance = np.rad2deg(np.linalg.norm(turn))
            first_arm = first.as_matrix() @ s.armR
        n = 100 if tag == "air" else max(1350, round(1350 * distance / 32.0))
        for i in range(n + (150 if tag.startswith("_") else 650)):
            if i % 5 == 0:
                v = smooth(i / n)
                target = (
                    pos0 + (pos - pos0) * v
                    if custom or previous_custom
                    else s.start + np.array([0.0, 0.0, z0 + (dz - z0) * v])
                )
                if same_axis:
                    rot = (
                        Rotation.from_rotvec(
                            np.deg2rad(roll0 + (roll - roll0) * v) * axis
                        ).as_matrix()
                        @ s.armR
                    )
                else:
                    rot = Rotation.from_rotvec(turn * v).as_matrix() @ first_arm
                s.servo(target, rot)
            s.step(0.0)
            native = getattr(s, "air_wrench_trace", None)
            if native is not None:
                wrist = s.wrench()
                native.append(np.r_[s.d.time - s.dt, wrist])
            if i % 5 == 0:
                rows.append(np.r_[s.kin(), wrist if native is not None else s.wrench()])
            if continuous_grasp_check or i % 5 == 0:
                contact = s.truth()
                table, _, bits, robot_table = contact
                worst_support = max(worst_support, table)
                fingers_ok &= (bits & 3) == 3 or bool(bits & GRASP_PATH_BIT)
                robot_touched_table |= robot_table
                if scan_observer is not None:
                    scan_observer(s, contact)
        if not tag.startswith("_"):
            camera.capture(s, tag)
        z0, roll0, axis0, pos0, previous_custom = dz, roll, axis, pos, custom
    history = np.asarray(rows)
    air = np.mean(history[-20:, -6:], axis=0)
    diag.update(
        scan_max_table_N=worst_support,
        scan_held=bool(fingers_ok),
        scan_robot_table=bool(robot_touched_table),
        scan_grasp_check_interval_ms=s.dt * 1000 * (1 if continuous_grasp_check else 5),
        scan_command_excursion_mm=float(
            1000 * np.max(np.linalg.norm(history[:, 26:29] - s.start, axis=1))
        ),
        scan_tcp_excursion_mm=float(
            1000 * np.max(np.linalg.norm(history[:, 1:4] - s.start, axis=1))
        ),
        returned_weight_N=float(air[2]),
        returned_weight_sd_N=float(np.std(np.asarray(rows)[-20:, -4])),
        returned_weight_error_N=float(abs(air[2] - initial_static[2])),
    )
    return air, diag, np.array(rows)
