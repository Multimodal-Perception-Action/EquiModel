"""Run a headless simulation and measure the outcome from the recorded trace."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import QhullError
from scipy.spatial.transform import Rotation

from equimodel.solver import VARIANTS

from . import acquisition, joint_path, scene, views
from .approach_rate import place as place_and_release
from .gravity_excitation import collect
from .reset import prepare_start, restore_start
from .scene import attached_or_two_fingers
from .signals import FIELDS, note_row
from .support_face_placement import observe_held_workpiece
from .support_selection import plan_support


def score(trace, issued):
    """Independently measure peak excess force and 500 ms of free motion."""
    rows = trace.rows().astype(float)
    station = trace.st
    if not len(rows) or not np.isfinite(rows).all() or any(w.number for w in station.d.warning):
        raise RuntimeError("Invalid simulation trace")
    table = rows[:, FIELDS.index("support_z")]
    touch = np.flatnonzero(table > 0.012)
    contacts = rows[:, FIELDS.index("contact_bits")].astype(int)
    held = bool(len(touch) and np.all(attached_or_two_fingers(contacts[: touch[0] + 1])))
    hit = bool(rows[:, FIELDS.index("robot_table")].any())
    release = trace.release
    complete_window = release is not None and release + 500 < len(rows)
    impact = motion = None
    if issued:
        weight = float(station.m.body_mass[station.body] * 9.81)
        hand = rows[:, FIELDS.index("hand_z")]
        impact = float(np.maximum(table - np.maximum(0.0, weight - hand), 0.0).max())
    if issued and complete_window:
        window = rows[release : release + 501]
        xyz = window[:, [FIELDS.index("obj_" + k) for k in "xyz"]]
        rotation = Rotation.from_quat(
            window[:, [FIELDS.index("obj_q" + k) for k in "xyzw"]]
        ).as_matrix()
        motion = 0.0
        for start in range(0, len(station.hull), 128):
            points = station.hull[start : start + 128]
            loc = np.einsum("tij,pj->tpi", rotation, points) + xyz[:, None, :]
            motion = max(motion, float(np.linalg.norm(loc - loc[0], axis=2).max()) * 1000)
    return dict(
        completed=bool(issued and held and not hit and complete_window),
        held_until_touch=held,
        robot_table_collision=hit,
        impact_N=impact,
        motion_mm=motion,
    )


def place(station, origin, trace, record, variant):
    def preliminary(scan, settings):
        return plan_support(scan, settings, refine=False)[0]

    collector = views.CoverageCollector(collect, preliminary)
    _, scan, air, diagnostics, settings = collector(station, origin, trace, "multi")
    record["exposures"] = len(scan["frame_t"])
    if diagnostics["sensor_failure"]:
        record["reason"] = diagnostics["sensor_failure"][1]
        return
    plan, guide = plan_support(scan, settings, refine=True)
    if plan["action"] is None or guide is None:
        record["reason"] = plan.get("status", "no feasible path")
        return
    geometry = acquisition._executor_geometry(scan)
    observation = observe_held_workpiece(scan)
    measured = plan.get("surface_observation", {})
    confidence = measured.get("support_confidence", {})
    uncertain = bool(
        measured.get("prior_barrier_mm", [0.0])[0] <= 0
        or confidence.get("single_return_critical", False)
        or confidence.get("initially_outside", False)
    )
    geometry.update(
        variant=variant,
        loaded_observation=observation,
        depth_step=float(scan["depth_unit"]),
        voxel=float(scan["cloud_voxel_m"]),
        unresolved=bool(
            measured and uncertain and measured.get("selected_barrier_mm", [0.0])[0] <= 0
        ),
        minimal_scan=scan,
        minimal_prefix=[],
    )
    robot = joint_path.JointPathIO(station, guide=guide, wrench_compensation=False)

    def log(stage, wrench, filtered, z):
        if stage == 2 and "coupled_audit" not in geometry:
            geometry["minimal_prefix"].append((station.kin().copy(), wrench.copy()))
        note_row(station, stage, wrench, filtered, z, 0.0)

    record["issued"] = True
    place_and_release(robot, scan["air_history"][-1], air, settings, geometry, plan["action"], log)
    acquisition._extend_release_window(station, trace)
    audit = geometry["coupled_audit"]
    record["solver"] = audit["status"]
    record["observations"] = len(audit["samples"])
    record["opening_reverted"] = audit.get("opening_pose_reverted", False)
    return audit


def run(row, snapshot, *, variant="full"):
    """Execute one held reset. All variants share the same sensing and motion code."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown solver variant {variant!r}")
    station, origin = restore_start(row, snapshot)
    trace = acquisition.AttemptTrace(station, 300.0)
    record = dict(issued=False, case=row["case_id"], variant=variant)
    audit = None
    try:
        audit = place(station, origin, trace, record, variant)
    except acquisition.SimulationTimeout as error:
        record["reason"] = str(error)
    except (ValueError, QhullError, RuntimeError) as error:
        if not (
            acquisition._valid_sensor_failure(error)
            or str(error).startswith("Continuous target IK failed: ")
        ):
            raise
        record["reason"] = str(error).splitlines()[0]
    record.update(score(trace, record["issued"]))
    if record.get("reason"):
        record["completed"] = False
    return record, audit


def main():
    parser = argparse.ArgumentParser(description="Run a held-object placement in MuJoCo.")
    parser.add_argument(
        "--variant",
        choices=VARIANTS,
        default="full",
        help="Use EquiModel or one of the three Table III ablations.",
    )
    parser.add_argument(
        "--case",
        type=Path,
        default=scene.ASSETS / "tool/case.json",
        help="Path to the trusted workpiece's case JSON and adjacent model files.",
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        help="Optional saved reset state for the same asset and MuJoCo version.",
    )
    parser.add_argument(
        "--audit",
        type=Path,
        help="Save measured tilt, load and moment histories to a new JSON file.",
    )
    args = parser.parse_args()
    row = json.loads(args.case.read_bytes())
    row["shape"] = str(args.case.resolve().parent)
    row.pop("asset_key", None)
    if args.audit and args.audit.exists():
        parser.error("Choose a new audit filename")
    with TemporaryDirectory() as scratch:
        snapshot = args.snapshot
        if snapshot is None:
            snapshot = Path(scratch) / "held.npz"
            result = prepare_start(row, snapshot)
            if result["status"] != "admitted":
                raise SystemExit("Held reset failed: " + result["reason"])
        record, audit = run(row, snapshot, variant=args.variant)
    print(json.dumps(record, indent=2, allow_nan=False))
    if args.audit and audit is not None:
        body = json.dumps(audit, indent=2, allow_nan=False, default=lambda data: data.tolist())
        with args.audit.open("x", encoding="utf8") as output:
            output.write(body + "\n")
    if not record["completed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
