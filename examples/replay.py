"""Replay the tilt commands of one recorded MuJoCo placement."""

import json
from pathlib import Path

import numpy as np

from equimodel import fit_response, solve

TRACE = Path(__file__).with_name("flashlight.json")


def replay(path=TRACE):
    """Check each command before exposing its recorded outcome to the solver."""
    data = json.loads(path.read_bytes())
    steps = np.asarray(data["steps_rad"])
    samples = data["samples"]
    index = 0

    def sample(command):
        nonlocal index
        if index >= len(samples):
            raise ValueError("The solver requested an extra measurement")
        row = samples[index]
        np.testing.assert_allclose(
            command,
            row["command"],
            atol=1e-8,
            rtol=1e-8,
            err_msg=f"Command mismatch at observation {index + 1}",
        )
        index += 1
        return np.asarray(row["encoder"]), np.asarray(row["arm_mm"]) * 1e-3

    # The log covers a feasible route. The nominal 30 mm COM height only
    # initializes the curvature scale and its regularization floor here.
    command, info = solve(sample, lambda _: True, steps, height=0.03, depth=0.0001, pitch=0.0005)
    if info["status"] != data["status"] or index != data["evaluations"]:
        raise ValueError("Solver termination differs from the archived run")
    np.testing.assert_allclose(command, data["selected"], atol=1e-8, rtol=1e-8)
    # The final remeasurement happens after the solver chooses a command.
    # Exclude it when reconstructing the model used for that decision.
    observed = samples[:index]
    tilt = np.array([r["encoder"] for r in observed]) * steps / np.sqrt(np.prod(steps))
    moments = np.array([r["arm_mm"] for r in observed]) * 1e-3
    radius = next(e["radius"] for e in reversed(info["joint_steps"]) if "radius" in e)
    model = fit_response(tilt, moments, tilt[-1], radius)
    np.testing.assert_allclose(model.curvature, data["curvature"], atol=1e-10, rtol=1e-8)
    sample(command)
    if index != len(samples):
        raise ValueError("Unconsumed observations at the end of the trace")
    return dict(
        case=data["case"],
        observations=index,
        status=info["status"],
        command_deg=np.rad2deg(command * steps).tolist(),
        curvature=model.curvature.tolist(),
    )


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
