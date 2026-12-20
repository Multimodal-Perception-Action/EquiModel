from hashlib import sha256

import numpy as np

from . import coverage_probe


class CoverageCollector:
    def __init__(self, original_collect, planner, prefix_verifier=None):
        self.original_collect = original_collect
        self.planner = planner
        self.prefix_verifier = prefix_verifier
        self.audit = {}
        self.original_scan = None
        self.original_rows = None
        self.original_commands = None

    def __call__(self, st, origin, trace, mode):
        from .collect import scan as scan_motion
        from .depth_sensor import ObservedStereo
        from .signals import note_row, scan_fingerprint

        returned = self.original_collect(st, origin, trace, mode)
        st, scan, air, diag, settings = returned
        self.original_scan = {key: value.copy() for key, value in scan.items()}
        self.original_rows = trace.rows().copy()
        self.original_commands = trace.commands().copy()
        prefix = trace.count
        fingerprint = scan_fingerprint(scan)
        self.audit = dict(
            original_prefix_ticks=prefix,
            original_sensor_sha256=fingerprint,
            original_rows_sha256=sha256(self.original_rows.tobytes()).hexdigest(),
            original_commands_sha256=sha256(self.original_commands.tobytes()).hexdigest(),
            supplemental_view_issued=False,
        )
        if self.prefix_verifier is not None:
            self.prefix_verifier(scan, trace, origin)
        if diag["sensor_failure"] is not None:
            self.audit["branch"] = "original_sensor_failure"
            return returned
        prior = self.planner(scan, settings)
        self.audit["initial_plan"] = prior
        if prior["action"] is not None:
            self.audit["branch"] = "original_action_preserved"
            return returned
        proposal = coverage_probe.view_proposal(scan)
        self.audit["view_proposal"] = proposal
        if proposal["action"] is None:
            self.audit["branch"] = "no_safe_supplemental_view"
            return returned
        self.audit.update(branch="supplemental_view", supplemental_view_issued=True)
        camera = ObservedStereo(st)
        camera.archive_unresolved_exposures = True

        def record(s, contacts=None):
            wrench = s.wrench()
            note_row(s, -1, wrench, wrench, s.ref[2], 0.0)

        st.scan_observer = record
        try:
            new_air, extra_diag, history = scan_motion(
                st,
                camera,
                path=((0.0, 0.0, "coverage"),),
                pose_overrides={"coverage": (np.asarray(proposal["action"]["tcp_xyz"]), 0.0, st.u)},
            )
        except Exception as exc:
            self.audit.update(branch="supplemental_acquisition_failed", error=repr(exc))
            failed = dict(
                diag,
                acquisition_s=float(st.d.time - trace.t0),
                acquisition_rows=trace.rows(),
                sensor_failure=("refused", "Supplemental acquisition failed: " + str(exc)),
            )
            return st, scan, air, failed, settings
        finally:
            st.scan_observer = None
        extra = camera.arrays()
        updated = {
            key: np.concatenate((value, extra[key])) if key.startswith("frame_") else value
            for key, value in scan.items()
            if key != "air_history"
        }
        updated["air_history"] = np.vstack((scan["air_history"], history))
        preserved = np.array_equal(trace.rows()[:prefix], self.original_rows) and np.array_equal(
            trace.commands()[:prefix], self.original_commands
        )
        if not preserved:
            raise ValueError("Supplement changed the original physical prefix")
        self.audit.update(
            original_prefix_preserved=True,
            supplemental_diagnostics=extra_diag,
            after_boundary_evidence=coverage_probe.boundary_evidence(updated)[-1],
            total_exposures=len(updated["frame_t"]),
            total_acquisition_ticks=trace.count,
        )
        failure = None
        # Executed-path admissibility is reported by the trusted evaluator. It
        # neither proposes the motion nor supplies geometry/COM to the planner.
        if (
            extra_diag["scan_robot_table"]
            or not extra_diag["scan_held"]
            or extra_diag["scan_max_table_N"] > 0.012
        ):
            failure = ("refused", "Supplemental motion did not remain suspended and collision free")
        updated_diag = dict(
            diag,
            acquisition_s=float(st.d.time - trace.t0),
            acquisition_rows=trace.rows(),
            sensor_failure=failure,
        )
        return st, updated, new_air, updated_diag, settings
