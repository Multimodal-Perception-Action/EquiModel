import numpy as np

from . import coverage_probe
from . import first_view as previous

MAX_SUPPLEMENTAL_VIEWS = 2


def move_and_capture(st, target, camera):
    """Continue from current encoder-reported command; do not reset the old start."""
    from scipy.spatial.transform import Rotation

    from .scene import GRASP_PATH_BIT
    from .signals import note_row, smooth

    kin = st.kin()
    position = kin[26:29].copy()
    rotation = Rotation.from_quat(kin[[30, 31, 32, 29]]).as_matrix()
    requested = np.asarray(target["R_world_tcp"])
    if not np.allclose(rotation, requested, atol=1.0e-10, rtol=0.0):
        raise ValueError("Supplemental translation unexpectedly changed wrist orientation")
    goal = np.asarray(target["tcp_xyz"])
    rows, table_peak, held, hit = [], 0.0, True, False
    for i in range(1350 + 650):
        if i % 5 == 0:
            st.servo(position + smooth(i / 1350.0) * (goal - position), rotation)
        st.step(0.0)
        wrench = st.wrench()
        if i % 5 == 0:
            rows.append(np.r_[st.kin(), wrench])
        table, _, bits, robot_table = st.truth()
        table_peak = max(table_peak, table)
        held &= (bits & 3) == 3 or bool(bits & GRASP_PATH_BIT)
        hit |= robot_table
        note_row(st, -1, wrench, wrench, st.ref[2], 0.0)
    camera.capture(st, "coverage_2")
    history = np.asarray(rows)
    return (
        history[-20:, -6:].mean(axis=0),
        dict(
            scan_max_table_N=float(table_peak),
            scan_held=bool(held),
            scan_robot_table=bool(hit),
            extra_ticks=len(rows) * 5,
        ),
        history,
    )


class CoverageCollector(previous.CoverageCollector):
    """Same constructor/call interface as v1 for trusted runner integration.

    Constructor: (original_collect, anonymous_planner, prefix_verifier=None).
    Keeps all initial accepted plans and all first-supplement accepted plans.
    The runner's 300 s AttemptTrace limit covers every acquisition and release.
    """

    def __call__(self, st, origin, trace, mode):
        from .depth_sensor import ObservedStereo

        returned = super().__call__(st, origin, trace, mode)
        st, scan, air, diag, settings = returned
        self.audit["max_supplemental_views"] = MAX_SUPPLEMENTAL_VIEWS
        self.audit["supplemental_views"] = int(self.audit["supplemental_view_issued"])
        if diag["sensor_failure"] is not None or not self.audit["supplemental_view_issued"]:
            return returned
        first_plan = self.planner(scan, settings)
        self.audit["first_supplement_plan"] = first_plan
        if first_plan["action"] is not None:
            self.audit["stop_reason"] = "action_after_first_supplement"
            return returned
        latest = coverage_probe.boundary_evidence(scan)[-1]
        if not latest["border_sides"] and not latest["depth_limits"]:
            self.audit["stop_reason"] = "no_current_boundary_evidence"
            return returned
        proposal = coverage_probe.view_proposal(scan)
        self.audit["second_view_proposal"] = proposal
        if proposal["action"] is None:
            self.audit["stop_reason"] = "no_safe_second_view"
            return returned
        camera = ObservedStereo(st)
        camera.archive_unresolved_exposures = True
        self.audit["supplemental_views"] = 2
        try:
            new_air, extra_diag, history = move_and_capture(st, proposal["action"], camera)
        except Exception as exc:
            self.audit.update(stop_reason="second_acquisition_failed", second_error=repr(exc))
            failed = dict(
                diag,
                acquisition_s=float(st.d.time - trace.t0),
                acquisition_rows=trace.rows(),
                sensor_failure=("refused", "Second supplemental acquisition failed: " + str(exc)),
            )
            return st, scan, air, failed, settings
        extra = camera.arrays()
        updated = {
            key: np.concatenate((value, extra[key])) if key.startswith("frame_") else value
            for key, value in scan.items()
            if key != "air_history"
        }
        updated["air_history"] = np.vstack((scan["air_history"], history))
        prefix = self.audit["original_prefix_ticks"]
        if not np.array_equal(trace.rows()[:prefix], self.original_rows) or not np.array_equal(
            trace.commands()[:prefix], self.original_commands
        ):
            raise ValueError("Second supplement altered the original acquisition prefix")
        self.audit.update(
            second_supplemental_diagnostics=extra_diag,
            after_second_boundary_evidence=coverage_probe.boundary_evidence(updated)[-1],
            total_exposures=len(updated["frame_t"]),
            total_acquisition_ticks=trace.count,
            stop_reason="supplemental_view_budget_reached",
        )
        failure = None
        if (
            extra_diag["scan_robot_table"]
            or not extra_diag["scan_held"]
            or extra_diag["scan_max_table_N"] > 0.012
        ):
            failure = (
                "refused",
                "Second supplemental motion did not remain suspended and collision free",
            )
        updated_diag = dict(
            diag,
            acquisition_s=float(st.d.time - trace.t0),
            acquisition_rows=trace.rows(),
            sensor_failure=failure,
        )
        return st, updated, new_air, updated_diag, settings
