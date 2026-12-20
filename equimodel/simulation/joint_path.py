import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


def guarded_arm_path(model, q, start, hand, stages, *, margin):
    """Keep original hand/finger checks; add positive clearance to arm links only."""
    data = mj.MjData(model)
    data.qpos[:9] = q
    tcp, table, held = (
        model.site("tcp").id,
        model.geom("worktable").id,
        model.geom("held_optical_shell").id,
    )
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    arm_bodies = {model.body("link" + str(i)).id for i in range(1, 8)}
    geoms = [
        i
        for i in range(model.ngeom)
        if model.geom_bodyid[i] in arm_bodies
        and (model.geom_contype[i] or model.geom_conaffinity[i])
    ]
    final, rotation, _ = stages[-1]
    low = np.asarray(final) - [0.0, 0.0, margin]
    corridor = [
        (low, rotation, 0.0),
        (np.asarray(final), rotation, 0.0),
        (np.asarray(final), rotation, 0.0),
        (np.asarray(final) + [0.0, 0.0, 0.045], rotation, 0.0),
    ]
    nominal_q = None
    for si, (xyz, orient, _) in enumerate([*stages, *corridor]):
        if si == len(stages):
            nominal_q = data.qpos.copy()
        if si == len(stages) + 1:
            data.qpos[:] = nominal_q
            start, hand = np.asarray(final), rotation
        if si == len(stages) + 2:
            data.qpos[7:9] = 0.036
        position_tol = min(0.00005, margin / 10.0) if si == len(stages) else 0.0006
        delta = Rotation.from_matrix(orient @ hand.T).as_rotvec()
        for alpha in np.linspace(0.0, 1.0, 9)[1:]:
            goal = start + alpha * (xyz - start)
            desired = Rotation.from_rotvec(alpha * delta).as_matrix() @ hand
            for _ in range(55):
                mj.mj_forward(model, data)
                dp = goal - data.site_xpos[tcp]
                dr = Rotation.from_matrix(desired @ data.site_xmat[tcp].reshape(3, 3).T).as_rotvec()
                if np.linalg.norm(dp) < position_tol and np.linalg.norm(dr) < 0.01:
                    break
                mj.mj_jacSite(model, data, jp, jr, tcp)
                J = np.vstack((jp[:, :7], jr[:, :7]))
                dq = J.T @ np.linalg.solve(J @ J.T + 0.0001 * np.eye(6), np.r_[dp, dr])
                data.qpos[:7] = np.clip(
                    data.qpos[:7] + np.clip(dq, -0.085, 0.085), *model.jnt_range[:7].T
                )
            else:
                return False
            # The synthetic downward-and-back segment tests arm links only.
            # Thin supported tools must not be rejected because their fingers
            # would touch a hypothetical lower plane. At nominal height,
            # opening and retreat retain the original zero-collision rule.
            if si not in (len(stages), len(stages) + 1):
                for contact in data.contact:
                    if {contact.geom1, contact.geom2} == {table, held}:
                        if contact.dist < -0.0007:
                            return False
                    elif contact.dist <= 0.0:
                        return False
            if min(mj.mj_geomDistance(model, data, table, g, 0.1, None) for g in geoms) < margin:
                return False
        start, hand = xyz, orient
    return True


def checked_joint_guide(scan, action, settings):
    """Reconstruct the frozen planner's eight IK samples per Cartesian segment."""
    from scipy.spatial import ConvexHull

    from .descent import gap_schedule
    from .equipment import collision_robot, observed_table
    from .load_registered_surface import archived_material_coordinates
    from .reachability import approach_stages
    from .support_face_placement import observe_held_workpiece

    obs = observe_held_workpiece(scan)
    cloud = np.vstack(archived_material_coordinates(scan)[0])
    table = observed_table(scan)
    model = collision_robot(cloud[ConvexHull(cloud).vertices], table)
    data = mj.MjData(model)
    kin = scan["air_history"][-1]
    data.qpos[:9] = kin[8:17]
    reference = Rotation.from_quat(kin[[30, 31, 32, 29]]).as_matrix()
    target = np.asarray(action["R_world_tcp"])
    gap = obs["tcp"][2] - obs["plane"] + (obs["vertices"] @ obs["hand"][2]).min()
    schedule = gap_schedule(float(gap), settings[2], settings[1])
    stages = approach_stages(
        obs["hand"],
        obs["tcp"],
        reference,
        target,
        obs["vertices"],
        action,
        table["height_m"],
        schedule,
    )
    tcp, table_id, held = (
        model.site("tcp").id,
        model.geom("worktable").id,
        model.geom("held_optical_shell").id,
    )
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    start, hand = obs["tcp"], obs["hand"]
    turn = Rotation.from_matrix(target @ reference.T).as_rotvec()
    qs, phase = [kin[8:15].copy()], [0.0]
    for index, (xyz, orient, _) in enumerate(stages):
        delta = Rotation.from_matrix(orient @ hand.T).as_rotvec()
        for alpha in np.linspace(0.0, 1.0, 9)[1:]:
            goal = start + alpha * (xyz - start)
            rotation = Rotation.from_rotvec(alpha * delta).as_matrix() @ hand
            for _ in range(55):
                mj.mj_forward(model, data)
                dp = goal - data.site_xpos[tcp]
                dr = Rotation.from_matrix(
                    rotation @ data.site_xmat[tcp].reshape(3, 3).T
                ).as_rotvec()
                if np.linalg.norm(dp) < 0.0006 and np.linalg.norm(dr) < 0.01:
                    break
                mj.mj_jacSite(model, data, jp, jr, tcp)
                J = np.vstack((jp[:, :7], jr[:, :7]))
                dq = J.T @ np.linalg.solve(J @ J.T + 0.0001 * np.eye(6), np.r_[dp, dr])
                data.qpos[:7] = np.clip(
                    data.qpos[:7] + np.clip(dq, -0.085, 0.085), *model.jnt_range[:7].T
                )
            else:
                raise RuntimeError("Frozen guide IK no longer passes")
            for contact in data.contact:
                threshold = -0.0007 if {contact.geom1, contact.geom2} == {table_id, held} else 0.0
                if contact.dist < threshold or (threshold == 0.0 and contact.dist == 0.0):
                    raise RuntimeError("Frozen guide collision check no longer passes")
            qs.append(data.qpos[:7].copy())
            phase.append(
                1.0 + alpha
                if index == len(stages) - 1
                else float(
                    Rotation.from_matrix(rotation @ reference.T).as_rotvec()
                    @ turn
                    / max(turn @ turn, 1.0e-12)
                )
            )
        start, hand = xyz, orient
    return dict(
        q=np.asarray(qs),
        phase=np.asarray(phase),
        reference=reference,
        turn=turn,
        high_z=float(stages[-2][0][2]),
        low_z=float(stages[-1][0][2]),
    )


class JointPathIO:
    """Robot-only kinematics; measured encoders/wrist wrench; motor writes only."""

    def __init__(self, station, *, wrench_compensation=False, guide=None):
        from .equipment import bare_robot

        self.station = station
        self.model = bare_robot()
        self.data = mj.MjData(self.model)
        kin = station.kin()
        self.data.qpos[:9] = kin[8:17]
        self.goal_q = kin[8:15].copy()
        self.command = kin[33:40].copy()
        self.tcp = self.model.site("tcp").id
        self.jp, self.jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        self.compensate = bool(wrench_compensation)
        self.guide = guide
        self.filtered_wrench = station.wrench().copy()
        self.steps = iter(())
        self.rows = []

    def cartesian(self, xyz, rotation, ramp):
        from .bounded_pose_ik import retry

        try:
            return self._cartesian(xyz, rotation, ramp)
        except (ValueError, RuntimeError) as error:
            return retry(self, xyz, rotation, ramp, self._cartesian, error)

    def _cartesian(self, xyz, rotation, ramp):
        # Unlike the native incremental servo, seed from the previous target q.
        # No measured tracking deviation is allowed to select a new IK branch.
        seed = self.goal_q
        if self.guide is not None:
            g = self.guide
            fraction = float(
                Rotation.from_matrix(rotation @ g["reference"].T).as_rotvec()
                @ g["turn"]
                / max(g["turn"] @ g["turn"], 1.0e-12)
            )
            if fraction >= 1.0 - 1.0e-6:
                fraction = 1.0 + float(
                    np.clip(
                        (g["high_z"] - xyz[2]) / max(g["high_z"] - g["low_z"], 1.0e-9), 0.0, 1.0
                    )
                )
            seed = np.array([np.interp(fraction, g["phase"], g["q"][:, j]) for j in range(7)])
        self.data.qpos[:7] = seed
        position_tol, rotation_tol = (0.0006, 0.01) if self.guide is not None else (0.0001, 0.001)
        for iteration in range(80):
            mj.mj_forward(self.model, self.data)
            dp = np.asarray(xyz) - self.data.site_xpos[self.tcp]
            dr = Rotation.from_matrix(
                rotation @ self.data.site_xmat[self.tcp].reshape(3, 3).T
            ).as_rotvec()
            # Stricter than the frozen planner's 0.6 mm / 0.01 rad IK
            # convergence tolerances, without demanding micrometre residuals.
            if np.linalg.norm(dp) < position_tol and np.linalg.norm(dr) < rotation_tol:
                break
            mj.mj_jacSite(self.model, self.data, self.jp, self.jr, self.tcp)
            J = np.vstack((self.jp[:, :7], self.jr[:, :7]))
            dq = J.T @ np.linalg.solve(J @ J.T + 1.0e-4 * np.eye(6), np.r_[dp, dr])
            self.data.qpos[:7] = np.clip(
                self.data.qpos[:7] + np.clip(dq, -0.085, 0.085), *self.model.jnt_range[:7].T
            )
        else:
            raise RuntimeError(
                f"Continuous target IK failed: {np.linalg.norm(dp):.6g} m, {np.linalg.norm(dr):.6g} rad"
            )
        previous = self.goal_q.copy()
        self.goal_q = self.data.qpos[:7].copy()
        target = self.goal_q.copy()
        if self.compensate:
            # hardware_wrench returns world force and moment about TCP. Positive
            # suspended Fz is the upward support wrench demanded of the arm.
            mj.mj_jacSite(self.model, self.data, self.jp, self.jr, self.tcp)
            torque = (
                self.jp[:, :7].T @ self.filtered_wrench[:3]
                + self.jr[:, :7].T @ self.filtered_wrench[3:]
            )
            torque = np.clip(torque, *self.model.actuator_forcerange[:7].T)
            target += torque / self.model.actuator_gainprm[:7, 0]
        target = np.clip(target, *self.model.actuator_ctrlrange[:7].T)
        # A 5 ms motor ramp preserves the existing Cartesian update period.
        self.steps = iter([self.command + (target - self.command) * (i / 5.0) for i in range(1, 6)])
        quat = Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]
        self.station.ref = np.r_[xyz, quat]
        kin = self.station.kin()
        self.rows.append(
            np.r_[
                kin[0],
                xyz,
                quat,
                previous,
                self.goal_q,
                kin[8:15],
                kin[17:24],
                (self.goal_q - previous) / 0.005,
                np.linalg.norm(dp),
                np.linalg.norm(dr),
                np.linalg.norm(np.asarray(xyz) - kin[1:4]),
                self.filtered_wrench,
                iteration,
            ]
        )

    def tick(self, jaw):
        command = next(self.steps, None)
        if command is not None:
            self.command = command
            self.station.d.ctrl[:7] = command
        self.station.step(jaw)
        sensed = self.station.wrench().copy()
        self.filtered_wrench += -np.expm1(-0.001 / 0.012) * (sensed - self.filtered_wrench)
        return sensed
