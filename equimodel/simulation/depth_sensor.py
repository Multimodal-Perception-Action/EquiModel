from functools import lru_cache
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .collect import DEFAULT_GEOMETRY, INPLACE_PROFILES
from .stereo_depth import PROJECT_RANGE, WorkstationStereo, pitched_mount
from .support_world import fixed_robot


@lru_cache(maxsize=1)
def bare_robot():
    xml, assets = fixed_robot()
    root = ET.fromstring(xml)
    world = root.find("worldbody")
    for geom in list(world.findall("geom")):
        world.remove(geom)
    robot = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=assets)
    return robot, mj.MjData(robot)


def estimated_table_height(xyz_world, tcp):
    # Restrict the search to horizontal returns below the wrist; the modal height
    # of points away from the held workpiece identifies the unoccluded bench.
    away = np.linalg.norm(xyz_world[:, :2] - tcp[:2], axis=1) > 0.085
    z = xyz_world[away & (xyz_world[:, 2] < tcp[2] - 0.012), 2]
    if len(z) < 80:
        raise ValueError("Insufficient free work surface visible")
    bins = np.rint(z / 0.0005).astype(np.int64)
    ids, count = np.unique(bins, return_counts=True)
    peak = ids[np.argmax(count)] * 0.0005
    near = z[np.abs(z - peak) < 0.0005]
    return float(np.median(near))


def segment(depth, K, origin, R, unit, joints, tcp):
    """Estimate material/table pixels without renderer identifiers or a workpiece model."""
    y, x = np.nonzero(depth)
    rays = np.c_[(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones(len(y))] @ R.T
    ray_norm = np.linalg.norm(rays, axis=1)
    z = depth[y, x].astype(float) * unit
    model, data = bare_robot()
    data.qpos[:9] = joints
    mj.mj_forward(model, data)
    ids = np.empty(len(z), np.int32)
    distance = np.empty(len(z))
    mj.mj_multiRay(
        model,
        data,
        origin,
        np.ascontiguousarray(rays / ray_norm[:, None]).ravel(),
        None,
        True,
        -1,
        ids,
        distance,
        None,
        len(z),
        1.5,
    )
    # Predict the robot's own silhouette using only its public mechanism and the encoder readout.
    self_return = (distance >= 0.0) & (distance / ray_norm <= z + 0.00015)
    world = origin + rays * z[:, None]
    plane = estimated_table_height(world[~self_return][::3], tcp)
    height = world[:, 2] - plane
    table = (~self_return) & (np.abs(height) <= 0.0004)
    material = (~self_return) & (height > 0.0004)
    masks = np.zeros(depth.shape, dtype=np.uint8)
    masks[y, x] = np.where(material, 1, np.where(table, 2, 3))
    return masks, plane


class ObservedStereo(WorkstationStereo):
    def __init__(self, station):
        super().__init__(
            station, "gemini305", mount=pitched_mount(*INPLACE_PROFILES[DEFAULT_GEOMETRY])
        )
        self.sensed_heights = []

    def capture(self, st, tag):
        origin, rays = self.origin[0], self.directions[0]
        ids = np.empty(len(rays), np.int32)
        dist = np.empty(len(rays))
        # Ray returns are private camera formation. Only axial distance and
        # range/occlusion validity cross the sensor boundary.
        mj.mj_multiRay(
            st.m, st.d, origin, rays.ravel(), self.groups, True, -1, ids, dist, None, len(rays), 1.5
        )
        z = dist * (rays @ self.rot[0, :, 2])
        lo, hi = PROJECT_RANGE
        hits = np.flatnonzero((dist >= 0.0) & (z >= lo) & (z <= hi))
        right_col = hits % self.shape[1] - self.K[0, 0] * self.spec.baseline / z[hits]
        hits = hits[(right_col >= 0.0) & (right_col <= self.shape[1] - 1)]
        right = origin + self.spec.baseline * self.rot[0, :, 0]
        delta = origin - right + rays[hits] * dist[hits, None]
        expected = np.linalg.norm(delta, axis=1)
        ids2 = np.empty(len(hits), np.int32)
        dist2 = np.empty(len(hits))
        if len(hits):
            mj.mj_multiRay(
                st.m,
                st.d,
                right,
                np.ascontiguousarray(delta / expected[:, None]).ravel(),
                self.groups,
                True,
                -1,
                ids2,
                dist2,
                None,
                len(hits),
                1.5,
            )
        hits = hits[np.abs(dist2 - expected) < 1.0e-6]
        depth = np.zeros(len(rays), np.uint16)
        depth[hits] = np.rint(z[hits] / self.unit).astype(np.uint16)
        depth = depth.reshape(self.shape)
        kin = st.kin()
        from scipy.spatial.transform import Rotation

        tcp = kin[1:4]
        hand = Rotation.from_quat(kin[[5, 6, 7, 4]]).as_matrix()
        try:
            mask, plane = segment(depth, self.K, origin, self.rot[0], self.unit, kin[8:17], tcp)
        except ValueError:
            if getattr(self, "archive_unresolved_exposures", False):
                self.frames.append(
                    dict(
                        tag=tag,
                        camera=0,
                        t=float(kin[0]),
                        tcp=tcp.copy(),
                        R=hand,
                        q=kin[8:17].copy(),
                        depth=depth,
                        mask=np.zeros_like(depth, dtype=np.uint8),
                    )
                )
            raise
        self.sensed_heights.append(plane)
        self.frames.append(
            dict(
                tag=tag,
                camera=0,
                t=float(kin[0]),
                tcp=tcp.copy(),
                R=hand,
                q=kin[8:17].copy(),
                depth=depth,
                mask=mask,
            )
        )

    def arrays(self):
        from .calibrated_self_returns import remove_arm_islands

        packet = super().arrays()
        masks = []
        for i, c in enumerate(packet["frame_camera"]):
            masks.append(
                remove_arm_islands(
                    packet["frame_mask"][i],
                    packet["frame_depth"][i],
                    packet["K"],
                    packet["camera_origins"][c],
                    packet["camera_rotations"][c],
                    float(packet["depth_unit"]),
                    packet["frame_q"][i],
                    float(packet["cloud_voxel_m"]),
                )
            )
        return dict(packet, frame_mask=np.stack(masks))
