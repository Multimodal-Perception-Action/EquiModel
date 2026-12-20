from dataclasses import dataclass

import numpy as np

from .depth import FixedDepth


@dataclass(frozen=True)
class StereoSpec:
    label: str
    shape: tuple
    baseline: float
    depth_fov: tuple
    fov_reference_m: float
    reference_intrinsics: tuple = ()

    def matrix(self):
        height, width = self.shape
        if self.reference_intrinsics:
            fx, fy, cx, cy = self.reference_intrinsics
        else:
            # Invert the specified binocular overlap at its stated distance.
            # For symmetric rectified principal points, FOV = atan(t-B/Z)+atan(t).
            # The calibrated physical camera can replace all four nominal values.
            cx, cy = (width - 1) / 2, (height - 1) / 2
            h, v = np.deg2rad(self.depth_fov)
            cot = 1.0 / np.tan(h)
            r = self.baseline / self.fov_reference_m
            slope = 0.5 * r - cot + np.sqrt(1.0 + cot**2 + 0.25 * r * r)
            fx, fy = cx / slope, cy / np.tan(v / 2)
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]], dtype=float)


SPECS = {
    # Orbbec Gemini 305 datasheet v1.0 Table 4-7-2 gives reference intrinsics.
    "gemini305": StereoSpec(
        "Orbbec Gemini 305 USB",
        (800, 1280),
        0.018,
        (88.0, 65.0),
        0.20,
        (620.0, 620.0, 640.0, 400.0),
    ),
    # Orbbec Gemini 210 Series v1.4 Table 4-3-2. Extended Distance working preset.
    "gemini215": StereoSpec("Orbbec Gemini 215", (800, 1280), 0.075, (63.0, 44.8), 0.70),
    # RealSense D400 March 2026, D405 HD depth specification at 20 cm.
    "d405": StereoSpec("RealSense D405", (720, 1280), 0.018, (84.0, 58.0), 0.20),
}
TARGET = np.array([0.5545, 0.050, 0.500])
VIEW = np.array([0.3855, -0.108, 0.0825])
VIEW /= np.linalg.norm(VIEW)
PROJECT_RANGE = (0.20, 0.50)  # Application gate common to all heads, axial metres.
WORK_DISTANCE = 0.30


def left_mount(eye, aim, baseline):
    """Specify the left optical centre and sight line for a parallel stereo pair."""
    right = np.cross(aim - eye, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    offset = 0.5 * baseline * right
    return dict(
        center_m=(eye + offset).tolist(),
        target_m=(aim + offset).tolist(),
        distance_m=float(np.linalg.norm(aim - eye)),
    )


def pitched_mount(pitch_deg, azimuth_deg=0.0):
    eye = TARGET + WORK_DISTANCE * VIEW
    az = np.deg2rad(azimuth_deg)
    xy = np.array([[np.cos(az), -np.sin(az)], [np.sin(az), np.cos(az)]]) @ (eye - TARGET)[:2]
    eye[:2] = TARGET[:2] + xy
    pitch = np.deg2rad(pitch_deg)
    forward = np.r_[-np.cos(pitch) * xy / np.linalg.norm(xy), np.sin(pitch)]
    return left_mount(eye, eye + WORK_DISTANCE * forward, SPECS["gemini305"].baseline)


class WorkstationStereo(FixedDepth):
    unit = 0.0001  # Common simulation file encoding. Measurement quality is assessed separately.

    def __init__(self, station, model, distance=WORK_DISTANCE, *, mount=None):
        self.spec = SPECS[model]
        self.model_key = model
        if mount is None:
            self.working_distance = distance
            target, origin = TARGET, TARGET + distance * VIEW
        else:
            self.working_distance = mount["distance_m"]
            target = np.asarray(mount["target_m"])
            center = np.asarray(mount["center_m"])
            right = np.cross(target - center, [0.0, 0.0, 1.0])
            right /= np.linalg.norm(right)
            origin = center - 0.5 * self.spec.baseline * right
            target = origin + (target - center)
        super().__init__(
            station,
            shape=self.spec.shape,
            voxel_m=0.0005,
            camera_ids=(0,),
            intrinsics=self.spec.matrix(),
            origins=[origin],
            look=target,
        )
        self.visibility = []

    def arrays(self):
        return dict(
            super().arrays(),
            sensor_model=self.spec.label,
            stereo_baseline_m=self.spec.baseline,
            nominal_fps=30,
            axial_gate_m=PROJECT_RANGE,
            pitch_up_deg=float(np.rad2deg(np.arcsin(self.rot[0, 2, 2]))),
            target_distance_m=self.working_distance,
            left_and_stereo_counts=self.visibility,
        )
