import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
HOME = np.array([0.0, 0.0, 0.0, -np.pi / 2, 0.0, np.pi / 2, -0.7853])
UP = np.array([0.0, 0.0, 1.0])
TABLE_HALF_WIDTH_M = {"pilot": 0.25, "wide": 0.40}


def robot_template(dt, bench_profile):
    with ZipFile(HERE / "assets/panda_collision.zip") as archive:
        xml = ET.fromstring(archive.read("panda.xml"))
        files = {
            Path(p).name: archive.read(p) for p in archive.namelist() if p.startswith("assets/")
        }
    xml.remove(xml.find("keyframe"))
    xml.find("compiler").attrib.pop("meshdir")
    xml.find("option").set("timestep", str(dt))
    xml.find("option").set("cone", "elliptic")
    xml.find("option").set("impratio", "40")
    xml.find("option").set("noslip_iterations", "8")
    world, asset = xml.find("worldbody"), xml.find("asset")
    for body in world.iter("body"):
        for geom in list(body.findall("geom")):
            if geom.get("class") == "visual":
                body.remove(geom)
            elif "finger" in body.get("name", ""):
                geom.set("friction", "1.0 0.005 0.0001")
                geom.set("condim", "4")
                geom.set("solref", ".004 1")
                geom.set("solimp", ".98 .995 .0003")
                geom.set("priority", "1")
    needed = {g.get("mesh") for g in world.iter("geom")}
    for mesh in list(asset.findall("mesh")):
        if mesh.get("name", Path(mesh.get("file")).stem) not in needed:
            asset.remove(mesh)
    hand = world.find(".//body[@name='hand']")
    ET.SubElement(hand, "site", name="wrist", pos="0 0 0", size=".002")
    ET.SubElement(hand, "site", name="tcp", pos="0 0 .107", size=".002")
    sensor = ET.SubElement(xml, "sensor")
    ET.SubElement(sensor, "force", name="wrist_f", site="wrist")
    ET.SubElement(sensor, "torque", name="wrist_t", site="wrist")
    motors = xml.find("actuator")
    motors.remove(motors.find("general[@name='actuator8']"))
    ET.SubElement(
        world,
        "geom",
        name="worktable",
        type="box",
        size=f".27 {TABLE_HALF_WIDTH_M[bench_profile]} .015",
        pos=".5545 0 .4475",
        friction=".65 .005 .0001",
        contype="2",
        conaffinity="5",
    )
    return xml, files


GRASP_PATH_BIT = 8


def attached_or_two_fingers(bits):
    values = np.asarray(bits, dtype=np.int64)
    return (values == 3) | ((values & GRASP_PATH_BIT) != 0)


def add_fixed_grasp(xml, body):
    equalities = xml.find("equality")
    if equalities is None:
        equalities = ET.SubElement(xml, "equality")
    ET.SubElement(
        equalities,
        "weld",
        name="held_workpiece",
        body1="hand",
        body2=body,
        active="false",
        solref=".002 1",
        solimp=".9999 .9999 .0001",
        torquescale="1",
    )


def build(name, variant, dt, bench_profile="pilot", *, fixed_grasp=False, mass_properties=None):
    objdir = ASSETS / name
    xml, files = robot_template(dt, bench_profile)
    world, asset = xml.find("worldbody"), xml.find("asset")
    work = ET.SubElement(world, "body", name="workpiece")
    ET.SubElement(work, "freejoint", name="loose")
    if mass_properties is None:
        work.append(ET.parse(objdir / (variant + ".xml")).find(".//body/inertial"))
    else:
        center = np.asarray(mass_properties["center_m"], dtype=float)
        inertia = np.asarray(mass_properties["inertia_kg_m2"], dtype=float)
        mass = float(mass_properties["mass_kg"])
        if (
            center.shape != (3,)
            or inertia.shape != (3, 3)
            or not np.isfinite(center).all()
            or not np.isfinite(inertia).all()
            or not np.isfinite(mass)
            or mass <= 0
            or not np.allclose(inertia, inertia.T)
        ):
            raise ValueError(
                "Expected finite positive mass, center and symmetric rigid-body inertia"
            )
        eigenvalues = np.linalg.eigvalsh(inertia)
        if eigenvalues[0] <= 0.0 or eigenvalues[2] > eigenvalues[:2].sum() + 1.0e-12:
            raise ValueError("Mass distribution violates the rigid-body inertia constraints")
        tensor = inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
        ET.SubElement(
            work,
            "inertial",
            mass=str(mass),
            pos=" ".join(map(str, center)),
            fullinertia=" ".join(map(str, tensor)),
        )
    asset.extend(ET.parse(objdir / "geometry.xml").getroot().find("asset"))
    physical = ET.parse(objdir / "object_geoms.xml").getroot()
    separate_table = any(g.get("contype") == "8" for g in physical)
    if separate_table:
        world.find("geom[@name='worktable']").set("conaffinity", "9")
    for g in physical:
        if g.get("contype") != "0":
            table_only = separate_table and g.get("contype") == "8"
            g.set("contype", "8" if table_only else "4")
            g.set("conaffinity", "2" if table_only else "1" if separate_table else "3")
            g.set("friction", ".6 .005 .0001")
            g.set("solref", ".005 1")
            g.set("solimp", ".96 .99 .0005")
        work.append(g)
    raw = (objdir / "visual.obj").read_bytes()
    files["visual.obj"] = raw
    vertices = np.array(
        [line.split()[1:4] for line in raw.splitlines() if line.startswith(b"v ")], float
    )
    hull = vertices[ConvexHull(vertices).vertices]
    if fixed_grasp:
        add_fixed_grasp(xml, "workpiece")
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"), assets=files)
    return model, hull, (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5


class Station:
    def __init__(
        self,
        name,
        variant,
        angle,
        dt,
        *,
        grasp_region=0,
        table_profile=0,
        grasp_anchor=None,
        grasp_roll_deg=None,
        calibrated_wrist=False,
        bench_profile="pilot",
        fixed_grasp=False,
        mass_properties=None,
    ):
        m, self.hull, self.center = build(
            name,
            variant,
            dt,
            bench_profile,
            fixed_grasp=fixed_grasp,
            mass_properties=mass_properties,
        )
        self.grasp_equality = m.equality("held_workpiece").id if fixed_grasp else -1
        self.m, self.d, self.dt = m, mj.MjData(m), dt
        self.calibrated_wrist = calibrated_wrist
        d = self.d
        self.body = m.body("workpiece").id
        self.table = m.geom("worktable").id
        if table_profile == 1:
            m.geom_priority[self.table] = 2
            m.geom_friction[self.table] = [0.88, 0.006, 0.0002]
            m.geom_solref[self.table] = [0.010, 1.0]
            m.geom_solimp[self.table, :3] = [0.90, 0.97, 0.001]
        elif table_profile != 0:
            raise ValueError("unknown table profile")
        self.wrist = m.site("wrist").id
        self.tcp = m.site("tcp").id
        self.hand = m.body("hand").id
        self.fingers = [m.body(x).id for x in ("left_finger", "right_finger")]
        self.jpos = m.joint("loose").qposadr[0]
        self.jdof = m.joint("loose").dofadr[0]
        d.qpos[:7] = HOME
        d.qpos[7:9] = 0.014
        d.ctrl[:7] = HOME
        mj.mj_forward(m, d)
        self.start = d.site_xpos[self.tcp].copy()
        self.armR = d.site_xmat[self.tcp].reshape(3, 3).copy()
        self.v = self.armR[:, 1].copy()
        self.v[2] = 0
        self.v /= np.linalg.norm(self.v)
        self.u = np.cross(self.v, UP)
        fixture = json.loads((ASSETS / name / "fixture.json").read_text(encoding="utf8"))
        self.long = fixture["long_axis"]
        self.anchor = np.array(fixture["anchors_m"][grasp_region])
        if grasp_roll_deg is None:
            grasp_roll_deg = fixture.get("grasp_roll_deg", {}).get(str(grasp_region), 0.0)
        if grasp_anchor is not None:
            self.anchor = np.asarray(grasp_anchor, dtype=float).copy()
            if self.anchor.shape != (3,) or not np.isfinite(self.anchor).all():
                raise ValueError(
                    "Expected a finite grasp position in the workpiece frame, in metres"
                )
        flat = (
            np.column_stack((-self.v, self.u, UP))
            if self.long == 1
            else np.column_stack((-UP, self.v, self.u))
        )
        if grasp_roll_deg:
            flat = (
                flat
                @ Rotation.from_rotvec(
                    np.deg2rad(grasp_roll_deg) * np.eye(3)[self.long]
                ).as_matrix()
            )
        R = Rotation.from_rotvec(np.deg2rad(angle) * self.v).as_matrix() @ flat
        self.angle = angle
        p = self.start - R @ self.anchor
        self.setup_pose = np.r_[p, Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]]
        d.qpos[self.jpos : self.jpos + 7] = self.setup_pose
        # A fixed bench at the same position for every angle and mass configuration.
        self.tabletop = self.start[2] - 0.055
        assert np.allclose(
            m.geom_pos[self.table], [self.start[0], self.start[1], self.tabletop - 0.015], atol=2e-6
        )
        self.targetxy = (self.start + flat @ (self.center - self.anchor))[:2]
        mj.mj_forward(m, d)
        self.jacp, self.jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        self.cf = np.empty(6)
        self.isobj = m.geom_bodyid == self.body
        self.gripper = np.isin(m.geom_bodyid, [self.hand, *self.fingers])
        self.finger1 = m.geom_bodyid == self.fingers[0]
        self.finger2 = m.geom_bodyid == self.fingers[1]

    def servo(self, pos, rotation):
        m, d = self.m, self.d
        mj.mj_jacSite(m, d, self.jacp, self.jacr, self.tcp)
        J = np.vstack((self.jacp[:, :7], self.jacr[:, :7]))
        current_R = d.site_xmat[self.tcp].reshape(3, 3)
        error = np.r_[
            pos - d.site_xpos[self.tcp], Rotation.from_matrix(rotation @ current_R.T).as_rotvec()
        ]
        adj = J.T @ np.linalg.solve(J @ J.T + 0.001**2 * np.eye(6), error)
        d.ctrl[:7] = np.clip(
            d.qpos[:7] + 1.8 * np.clip(adj, -0.065, 0.065),
            m.actuator_ctrlrange[:, 0],
            m.actuator_ctrlrange[:, 1],
        )

    def step(self, jaw):
        m, d = self.m, self.d
        weld = getattr(self, "grasp_equality", -1)
        if weld >= 0 and jaw > 0.0:
            d.eq_active[weld] = 0
        d.qfrc_applied[:7] = d.qfrc_bias[:7]
        d.qfrc_applied[7:9] = np.clip(6000 * (jaw - d.qpos[7:9]) - 12 * d.qvel[7:9], -35.0, 35.0)
        mj.mj_step(m, d)

    def truth(self):
        m, d = self.m, self.d
        geom1, geom2 = d.contact.geom1, d.contact.geom2
        obj1, obj2 = self.isobj[geom1], self.isobj[geom2]
        other = np.where(obj1, geom2, geom1)
        mask = obj1 | obj2
        relevant = np.flatnonzero(mask & ((other == self.table) | self.gripper[other]))
        support, grip = 0.0, 0.0
        sides = 0
        for i in relevant:
            mj.mj_contactForce(m, d, i, self.cf)
            if self.cf[0] <= 1e-7:
                continue
            forcez = (self.cf[:3] @ d.contact.frame[i].reshape(3, 3)[:, 2]) * (-1 if obj1[i] else 1)
            g = other[i]
            if g == self.table:
                support += forcez
            else:
                grip += forcez
                sides |= 1 if self.finger1[g] else 2 if self.finger2[g] else 4
        weld = getattr(self, "grasp_equality", -1)
        if weld >= 0 and d.eq_active[weld]:
            # Include the ideal grasp's vertical reaction in the load still carried by the hand.
            # A separate bit identifies this path in the raw record, including during unloading.
            eq = (d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == weld)
            generalized = np.zeros(m.nv)
            mj.mj_mulJacTVec(m, d, generalized, np.where(eq, d.efc_force, 0.0))
            grip += generalized[self.jdof + 2]
            sides |= GRASP_PATH_BIT
        touches_bench = np.any(((geom1 == self.table) | (geom2 == self.table)) & ~mask)
        return support, grip, sides, bool(touches_bench)
