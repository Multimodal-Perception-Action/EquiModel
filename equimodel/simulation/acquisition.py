import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .collect import DT, clearance_display
from .collect import scan as scan_motion
from .depth_sensor import ObservedStereo
from .signals import CLOCK, FIELDS, SENSOR_KEYS, note_row

COMMAND_FIELDS = (
    "tcp_x",
    "tcp_y",
    "tcp_z",
    "tcp_qw",
    "tcp_qx",
    "tcp_qy",
    "tcp_qz",
    *("motor_q" + str(i) for i in range(7)),
    "jaw_target_m",
)
EXPECTED_SENSOR_FAILURES = (
    "insufficient free work surface",
    "suspension does not identify",
    "airborne scheduling outside",
    "insufficient observed",
    "insufficient visible",
    "not enough points",
    "no measured stable face",
    "positive vertical load",
    "no usable object or table",
    "no observed",
    "empty observed",
    "missing static suspended measurement",
    "no visible",
    "unresolved observed",
    "not enough visible",
    "empty visible",
    "insufficient measured",
    "table boundary",
    "failed to resolve a planar work surface",
)


class SimulationTimeout(Exception):
    """The enrolled simulated-time budget elapsed before physical separation."""


def _valid_sensor_failure(exc):
    return isinstance(exc, QhullError) or any(
        t in str(exc).lower() for t in EXPECTED_SENSOR_FAILURES
    )


class AttemptTrace:
    """One offline observer for all controllers. No evaluator channel enters the policy."""

    def __init__(self, st, timeout_s):
        if not np.isfinite(timeout_s) or timeout_s < DT or timeout_s > 300.0:
            raise ValueError("The simulated-time limit must be between one tick and 300 s")
        self.st = st
        self.t0 = float(st.d.time)
        self.limit = float(timeout_s)
        self.limit_ticks = int(np.ceil(timeout_s / DT - 1.0e-8))
        self.count = 0
        self.opening = None
        self.release = None
        self.free_samples = 0
        self.blocks = []
        self.cmd_blocks = []
        self.last_jaw = 0.0
        step = st.step

        def tick(jaw, **kwargs):
            self.last_jaw = float(jaw)
            step(jaw, **kwargs)

        st.step = tick
        st.trajectory_observer = self.add

    def add(self, row):
        if self.count % 8192 == 0:
            self.blocks.append(np.empty((8192, len(FIELDS)), dtype=np.float32))
            self.cmd_blocks.append(np.empty((8192, len(COMMAND_FIELDS)), dtype=np.float32))
        offset = self.count % 8192
        self.blocks[-1][offset] = row
        cmd = self.cmd_blocks[-1][offset]
        cmd[:7], cmd[7:14], cmd[14] = self.st.ref, self.st.d.ctrl[:7], self.last_jaw
        if self.opening is None and row[1] == 3:
            self.opening = self.count
        if self.opening is not None and self.release is None:
            self.free_samples = self.free_samples + 1 if row[4] == 0 else 0
            if self.free_samples == 30:
                self.release = self.count - 29
        self.count += 1
        # Separation is dated at the first free sample, so a candidate starting on
        # the last eligible tick gets its remaining 29 samples of verification.
        pending = self.free_samples > 0 and self.count - self.free_samples < self.limit_ticks
        if self.count >= self.limit_ticks and self.release is None and not pending:
            raise SimulationTimeout(
                f"no confirmed physical separation by {self.limit:g} simulated seconds"
            )

    def _stack(self, blocks, width):
        if not blocks:
            return np.empty((0, width), dtype=np.float32)
        used = (self.count - 1) % 8192 + 1
        return np.concatenate([*blocks[:-1], blocks[-1][:used]])

    def rows(self):
        return self._stack(self.blocks, len(FIELDS))

    def commands(self):
        return self._stack(self.cmd_blocks, len(COMMAND_FIELDS))


def _collect(st, origin, trace, mode):
    if mode not in ("multi", "single", "static"):
        raise ValueError("Unknown sensor program " + mode)
    camera = None if mode == "static" else ObservedStereo(st)
    if camera is not None:
        camera.archive_unresolved_exposures = True
    observations = []
    failure = None
    diag = {}
    start = trace.count
    if start:
        raise ValueError("The sensing action must start at the enrolled t0")

    def record(s, _contacts=None):
        w = s.wrench()
        if trace.count % 5 == 0:
            observations.append(np.r_[s.kin(), w])
        note_row(s, -1, w, w, s.ref[2], 0.0)

    st.scan_observer = record
    try:
        if mode == "multi":
            poses, clearance = {}, {}
            stages = [("rolled", 32.0), ("presented", None)]
            path = clearance_display(st, camera, stages, poses, clearance)
            air, diag, kin = scan_motion(st, camera, path=path, pose_overrides=poses)
            diag.update(clearance)
        elif mode == "single":
            air, diag, kin = scan_motion(st, camera, path=((0.0, 0.0, "air"),))
        else:
            for i in range(100):
                if i % 5 == 0:
                    st.servo(st.start, st.armR)
                st.step(0.0)
                record(st)
            kin = np.asarray(observations)
            air = kin[:, -6:].mean(axis=0)
    except (SimulationTimeout, ValueError, QhullError, IndexError) as exc:
        no_table = (
            camera is not None and camera.frames and not np.any(camera.frames[-1]["mask"] == 2)
        )
        if (
            not isinstance(exc, SimulationTimeout)
            and not _valid_sensor_failure(exc)
            and not no_table
        ):
            raise
        failure = (
            "timeout" if isinstance(exc, SimulationTimeout) else "refused",
            str(exc).splitlines()[0],
        )
        kin = np.asarray(observations).reshape(-1, 46)
        air = kin[-20:, -6:].mean(axis=0) if len(kin) else np.zeros(6)
    finally:
        st.scan_observer = None
    if camera is not None and camera.frames:
        packet = {k: np.asarray(v) for k, v in camera.arrays().items() if k in SENSOR_KEYS}
    elif camera is not None:
        packet = dict(
            K=camera.K,
            camera_origins=camera.origin,
            camera_rotations=camera.rot,
            depth_unit=np.asarray(camera.unit),
            cloud_voxel_m=np.asarray(camera.voxel_m),
            frame_t=np.empty(0),
        )
    else:
        packet = dict(frame_t=np.asarray([st.d.time - st.dt]))
    packet["air_history"] = kin
    diag.update(
        start_time_s=trace.t0,
        start_sha256=origin,
        acquisition_mode=mode,
        acquisition_s=float(st.d.time - trace.t0),
        acquisition_rows=trace.rows(),
        sensor_failure=failure,
    )
    return st, packet, air, diag, CLOCK


def _executor_geometry(scan):
    from .load_registered_surface import observe

    shell, _, plane = observe(scan, fixed_grasp=True, estimate_center=False)
    return dict(
        observed=shell[ConvexHull(shell).vertices],
        plane=plane,
        hand=scan["frame_R"][-1],
        start=scan["frame_tcp"][-1],
    )


def _extend_release_window(st, trace):
    # A native driver may finish just as the object clears the fingers. Keep its final
    # held motor and jaw commands for the rest of the recorded observation interval.
    if trace.opening is None or (trace.release is None and trace.free_samples == 0):
        return
    while trace.release is None or trace.count <= trace.release + 500:
        st.step(trace.last_jaw)
        w = st.wrench()
        note_row(st, 4, w, w, st.ref[2], 0.0)
        if trace.release is None and trace.free_samples == 0:
            break
