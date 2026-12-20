from functools import lru_cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull

ROBOT_FILE = Path(__file__).parent / "assets/panda_collision.zip"


@lru_cache(maxsize=1)
def equipment():
    with ZipFile(ROBOT_FILE) as archive:
        root = ET.fromstring(archive.read("panda.xml"))
        files = {
            Path(k).name: archive.read(k) for k in archive.namelist() if k.startswith("assets/")
        }
    root.remove(root.find("keyframe"))
    root.find("compiler").attrib.pop("meshdir")
    world = root.find("worldbody")
    assets = root.find("asset")
    root.find("option").set("timestep", ".001")
    if any(x.tag != "body" for x in world):
        raise ValueError("Robot calibration unexpectedly contains a scene surface")
    for body in world.iter("body"):
        for geom in list(body.findall("geom")):
            if geom.get("class") == "visual":
                body.remove(geom)
    used = {g.get("mesh") for g in world.iter("geom")}
    for mesh in list(assets.findall("mesh")):
        if mesh.get("name", Path(mesh.get("file")).stem) not in used:
            assets.remove(mesh)
    hand = world.find(".//body[@name='hand']")
    ET.SubElement(hand, "site", name="tcp", pos="0 0 .107", size=".002")
    motor = root.find("actuator")
    motor.remove(motor.find("general[@name='actuator8']"))
    return ET.tostring(root), files


@lru_cache(maxsize=1)
def bare_robot():
    xml, files = equipment()
    return mj.MjModel.from_xml_string(xml.decode(), assets=files)


@lru_cache(maxsize=1)
def bare_hand():
    m = bare_robot()
    d = mj.MjData(m)
    d.qpos[7:9] = 0.0
    mj.mj_forward(m, d)
    tcp = m.site("tcp").id
    R = d.site_xmat[tcp].reshape(3, 3).copy()
    o = d.site_xpos[tcp].copy()
    bodies = [m.body(b).id for b in ("hand", "left_finger", "right_finger")]
    x0 = d.xpos[bodies].copy()
    parts = []
    for body in bodies:
        points = []
        for i in np.flatnonzero(m.geom_bodyid == body):
            if not (m.geom_contype[i] or m.geom_conaffinity[i]):
                continue
            if m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
                k = m.geom_dataid[i]
                first = m.mesh_vertadr[k]
                vertices = m.mesh_vert[first : first + m.mesh_vertnum[k]]
            elif m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX:
                vertices = np.array(list(product((-1.0, 1.0), repeat=3))) * m.geom_size[i]
            else:
                raise ValueError("Unrecognized gripper collision surface")
            world = vertices @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]
            points.append((world - o) @ R)
        p = np.vstack(points)
        parts.append(p[ConvexHull(p).vertices])
    d.qpos[7:9] = 0.01
    mj.mj_forward(m, d)
    return SimpleNamespace(parts=parts, axes=(d.xpos[bodies] - x0) @ R / 0.01)


def observed_table(scan):
    K = scan["K"]
    unit = float(scan["depth_unit"])
    pitch = float(scan["cloud_voxel_m"])
    points = []
    for i, c in enumerate(scan["frame_camera"]):
        y, x = np.nonzero((scan["frame_mask"][i] == 2) & (scan["frame_depth"][i] > 0))
        y, x = y[::16], x[::16]
        z = unit * scan["frame_depth"][i, y, x]
        ray = np.c_[(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones(len(x))]
        points.append(
            (ray * z[:, None]) @ scan["camera_rotations"][c].T + scan["camera_origins"][c]
        )
    world = np.vstack(points)
    if len(world) < 30:
        raise ValueError("The camera failed to resolve a planar work surface")
    # Mode of horizontal elevations in the independently inferred table class, including possible table sides.
    dz = max(pitch, 2 * unit)
    ids = np.rint(world[:, 2] / dz).astype("i4")
    unique, counts = np.unique(ids, return_counts=True)
    mode = unique[np.argmax(counts)] * dz
    height = float(np.median(world[np.abs(world[:, 2] - mode) < 2 * dz, 2]))
    top = world[np.abs(world[:, 2] - height) <= max(0.001, 3 * unit)]
    hull = ConvexHull(top[:, :2])
    polygon = top[hull.vertices, :2]
    return dict(
        height_m=height,
        polygon_xy_m=polygon.tolist(),
        halfspaces=hull.equations.tolist(),
        area_m2=float(hull.volume),
        table_returns=len(world),
        coplanar_returns=len(top),
        p90_vertical_residual_mm=float(1000 * np.quantile(abs(top[:, 2] - height), 0.9)),
    )


def array_text(points):
    return " ".join(format(v, ".12g") for v in np.asarray(points).ravel())


def collision_robot(vertices, table):
    xml, files = equipment()
    root = ET.fromstring(xml)
    assets = root.find("asset")
    world = root.find("worldbody")
    xy = np.asarray(table["polygon_xy_m"])
    upper = table["height_m"]
    # Occupancy beneath the visible tabletop is assumed solid down to the calibrated robot-base plane.
    lower = min(0.0, upper - 0.002)
    prism = np.vstack((np.c_[xy, np.full(len(xy), upper)], np.c_[xy, np.full(len(xy), lower)]))
    ET.SubElement(assets, "mesh", name="visible_table_prism", vertex=array_text(prism))
    ET.SubElement(
        world,
        "geom",
        name="worktable",
        type="mesh",
        mesh="visible_table_prism",
        contype="2",
        conaffinity="5",
    )
    ET.SubElement(assets, "mesh", name="depth_object_hull", vertex=array_text(vertices))
    hand = world.find(".//body[@name='hand']")
    ET.SubElement(
        hand,
        "geom",
        name="held_optical_shell",
        type="mesh",
        mesh="depth_object_hull",
        pos=hand.find("site[@name='tcp']").get("pos"),
        contype="4",
        conaffinity="3",
        mass=".1",
    )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=files)
