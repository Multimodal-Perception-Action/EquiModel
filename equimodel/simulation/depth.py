import numpy as np


class FixedDepth:
    shape = (144, 224)
    unit = 0.00025

    def __init__(
        self,
        station,
        *,
        shape=None,
        camera_ids=(0, 1),
        voxel_m=0.001,
        intrinsics=None,
        origins=None,
        look=None,
    ):
        s = station
        if shape is not None:
            self.shape = tuple(shape)
        self.camera_ids = tuple(camera_ids)
        self.voxel_m = voxel_m
        # Ray selection uses the visible CAD surface and the physical robot
        # envelope. The workpiece collision decomposition stays invisible.
        robot = (s.m.geom_bodyid != s.body) & (s.m.geom_bodyid != 0)
        s.m.geom_group[robot] = 2
        self.groups = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        self.visual = s.m.geom("visual").id
        self.origin = np.asarray(
            [[0.94, -0.09, 0.590], [0.31, 0.26, 0.535]] if origins is None else origins
        )
        look = np.asarray([0.5545, 0.018, 0.5075] if look is None else look)
        h, w = self.shape
        focal = w / (2 * np.tan(np.deg2rad(25)))
        self.K = (
            np.array([[focal, 0, (w - 1) / 2], [0, focal, (h - 1) / 2], [0, 0, 1.0]])
            if intrinsics is None
            else np.asarray(intrinsics, dtype=float)
        )
        y, x = np.indices(self.shape)
        local = np.stack(
            ((x - self.K[0, 2]) / self.K[0, 0], (y - self.K[1, 2]) / self.K[1, 1], np.ones_like(x)),
            axis=-1,
        )
        self.axial = local.reshape(-1, 3)
        self.rot, self.directions = [], []
        for cam, origin in enumerate(self.origin):
            front = look - origin
            front /= np.linalg.norm(front)
            right = np.cross(front, [0.0, 0.0, 1.0])
            right /= np.linalg.norm(right)
            down = np.cross(front, right)
            rot = np.column_stack([right, down, front])
            self.rot.append(rot)
            if cam not in self.camera_ids:
                self.directions.append(None)
                continue
            rays = self.axial @ rot.T
            self.directions.append(
                np.ascontiguousarray(rays / np.linalg.norm(rays, axis=1)[:, None])
            )
        self.rot = np.asarray(self.rot)
        self.frames = []

    def points(self, f, kind):
        pick = (f["mask"] == kind).ravel()
        c = f["camera"]
        z = f["depth"].ravel()[pick].astype(float) * self.unit
        return (self.axial[pick] * z[:, None]) @ self.rot[c].T + self.origin[c]

    def table_z(self):
        points = self.points(self.frames[0], 2)
        # Only the calibrated horizontal top is used. A depth camera can
        # also see the vertical edge of the box used as the workbench.
        top = np.percentile(points[:, 2], 82)
        return float(np.median(points[np.abs(points[:, 2] - top) < 0.001, 2]))

    def arrays(self):
        return dict(
            K=self.K,
            camera_origins=self.origin,
            camera_rotations=self.rot,
            depth_unit=self.unit,
            cloud_voxel_m=self.voxel_m,
            **{"frame_" + k: np.asarray([f[k] for f in self.frames]) for k in self.frames[0]},
        )
