import numpy as np

from . import supplemental_views
from .support_visibility import need_view


def return_for_placement(scan, origin):
    """Check the return from a camera viewpoint to the measured work area."""
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation

    from .equipment import bare_hand, collision_robot, observed_table
    from .kinematics import arm_can_reach
    from .load_registered_surface import archived_material_coordinates
    from .support_face_placement import observe_held_workpiece

    obs = observe_held_workpiece(scan)
    cloud = np.vstack(archived_material_coordinates(scan)[0])
    shell = cloud[ConvexHull(cloud).vertices]
    table = observed_table(scan)
    robot = collision_robot(shell, table)
    kin = scan["air_history"][-1]
    rotation = Rotation.from_quat(kin[[30, 31, 32, 29]]).as_matrix()
    target = origin["air_history"][-1, 26:29]
    hand = bare_hand()
    envelope = np.vstack(
        [
            shell,
            hand.parts[0],
            *[part + obs["jaw"][i - 1] * hand.axes[i] for i, part in enumerate(hand.parts[1:], 1)],
        ]
    )
    lowest = min(target[2], kin[28]) + float((envelope @ rotation[2]).min())
    clearance = lowest - table["height_m"]
    if clearance <= 0.012 or not arm_can_reach(
        robot, kin[8:17], obs["tcp"], obs["hand"], [(target, rotation, 1.35)]
    ):
        return None
    return dict(
        tcp_xyz=target.tolist(),
        R_world_tcp=rotation.tolist(),
        observed_hardware_clearance_m=clearance,
    )


class CoverageCollector(supplemental_views.CoverageCollector):
    def __init__(self, original_collect, planner, prefix_verifier=None):
        self.sensing_decisions = []

        def sensing_plan(scan, settings):
            plan = planner(scan, settings)
            need = need_view(scan, plan)
            self.sensing_decisions.append(dict(frames=len(scan["frame_t"]), **need))
            if need["request"]:
                return dict(action=None, status="measure_unresolved_support", provisional_plan=plan)
            return plan

        super().__init__(original_collect, sensing_plan, prefix_verifier)

    def __call__(self, *args):
        result = super().__call__(*args)
        self.audit["support_observation_decisions"] = self.sensing_decisions
        station, scan, air, diag, settings = result
        first = self.audit.get("first_supplement_plan", {})
        if (
            diag["sensor_failure"]
            or self.audit.get("supplemental_views") != 1
            or not self.audit["initial_plan"].get("provisional_plan")
            or "status" not in first
            or first.get("action")
            or first.get("provisional_plan")
        ):
            return result

        # The camera viewpoint can leave a usable part of the table out of
        # reach. Use the remaining real exposure back at the original work area.
        # All preceding geometry and wrist samples remain in the fused packet.
        target = return_for_placement(scan, self.original_scan)
        self.audit["return_to_work_area"] = target
        if target is None:
            return result
        from .depth_sensor import ObservedStereo

        camera = ObservedStereo(station)
        camera.archive_unresolved_exposures = True
        trace = args[2]
        new_air, measured, history = supplemental_views.move_and_capture(station, target, camera)
        frame = camera.arrays()
        updated = {
            key: np.concatenate((value, frame[key])) if key.startswith("frame_") else value
            for key, value in scan.items()
            if key != "air_history"
        }
        updated["air_history"] = np.vstack((scan["air_history"], history))
        self.audit.update(
            supplemental_views=2,
            total_exposures=len(updated["frame_t"]),
            total_acquisition_ticks=trace.count,
            return_diagnostics=measured,
            stop_reason="returned_to_work_area_with_fused_scan",
        )
        failure = None
        if (
            measured["scan_robot_table"]
            or not measured["scan_held"]
            or measured["scan_max_table_N"] > 0.012
        ):
            failure = ("refused", "Return to work area did not remain suspended and collision free")
        return (
            station,
            updated,
            new_air,
            dict(
                diag,
                sensor_failure=failure,
                acquisition_s=float(station.d.time - trace.t0),
                acquisition_rows=trace.rows(),
            ),
            settings,
        )
