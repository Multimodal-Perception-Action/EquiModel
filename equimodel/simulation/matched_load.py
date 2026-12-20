"""Drive tilt probes, match normal load and measure the resulting holding moments."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from equimodel import solve

from .equipment import bare_hand
from .measured_clearance import clear_route

DT = 0.001


def contact_wrench(kin, wrench, center, weight, plane):
    """Translate the settled wrist moment to the COM and remove the shear contribution."""
    rotation = Rotation.from_quat(kin[[5, 6, 7, 4]]).as_matrix()
    wcenter = rotation @ center
    z = kin[3] + wcenter[2]
    normal = weight - wrench[2]
    holding = wrench[3:] - np.cross(wcenter, wrench[:3])
    shear = np.r_[-wrench[:2], 0.0]
    shear_moment = np.cross([0.0, 0.0, plane - z], shear)
    return rotation, normal, holding + shear_moment, z


def correct_pose(io, kin0, air, geometry, target, xy, z, filtered, recorder):
    obs = geometry["loaded_observation"]
    unit = geometry["depth_step"]
    pitch = geometry["voxel"]
    c = obs["center"]
    pts = obs["vertices"]
    plane = obs["plane"]
    audit = dict(status="keep_pose", samples=[], ticks=0)
    geometry["coupled_audit"] = audit

    def keep():
        return xy, z, target, filtered.copy(), audit

    history = geometry["minimal_prefix"][-36:]
    moment_conflict = False
    if history:
        # Horizontal moment divided by load is the observed support offset in metres.
        values = [contact_wrench(k, f, c, air[2], plane) for k, f in history]
        halves = np.array_split(np.arange(len(values)), 2)
        offsets = []
        for indices in halves:
            load = sum(values[i][1] for i in indices)
            if len(indices) and load > 0:
                offsets.append(sum(values[i][2][:2] for i in indices) / load)
        if len(offsets) == 2:
            agreement = np.linalg.norm(offsets[1] - offsets[0])
            moment_conflict = max(map(np.linalg.norm, offsets)) + agreement > pitch
    load_reversal = False
    if not moment_conflict:
        # Estimate support moments at the same normal load on the loading
        # and unloading sides of a measured cycle.
        h = geometry["minimal_prefix"][-72:]
        windows = []
        for i in range(0, len(h) - 17, 18):
            obs_window = [contact_wrench(k, f, c, air[2], plane) for k, f in h[i : i + 18]]
            windows.append(
                (
                    np.mean([v[1] for v in obs_window]),
                    np.mean([v[2][:2] for v in obs_window], axis=0),
                )
            )
        crossings = []
        for (n0, m0), (n1, m1) in zip(windows, windows[1:]):
            if (n0 - air[2]) * (n1 - air[2]) < 0.0:
                ratio = (air[2] - n0) / (n1 - n0)
                crossings.append(((1.0 - ratio) * m0 + ratio * m1) / air[2])
        if len(crossings) >= 2:
            first, last = crossings[-2:]
            load_reversal = (
                first @ last < 0.0 and min(np.linalg.norm(first), np.linalg.norm(last)) > pitch
            )
    moment_conflict = moment_conflict or load_reversal
    audit["load_reversal"] = bool(load_reversal)
    audit["moment_conflict"] = bool(moment_conflict)
    if not (geometry["unresolved"] or moment_conflict):
        return keep()
    io.data.qpos[:7] = io.goal_q
    mujoco.mj_forward(io.model, io.data)
    base = io.data.site_xmat[io.tcp].reshape(3, 3).copy()
    xyz = io.data.site_xpos[io.tcp].copy()
    world = obs["points"] @ base.T
    bottom = world[:, 2].min()
    near = world[world[:, 2] <= bottom + pitch]
    if len(near) < 3:
        return keep()
    eig, vec = np.linalg.eigh(np.cov(near[:, :2].T, bias=True))
    axis = np.r_[vec[:, -1], 0.0]
    basis = np.stack((axis, np.cross([0.0, 0.0, 1.0], axis)))
    pivot = base.T @ near.mean(axis=0)
    offsets = (pts - pivot) @ base.T
    radius = np.array([np.linalg.norm(np.cross(offsets, a), axis=1).max() for a in basis])
    if min(radius) <= pitch:
        return keep()
    step = pitch / radius
    hand = bare_hand()
    pads = np.vstack(
        [
            hand.parts[0],
            *[
                part + h * hand.axes[i]
                for i, part in enumerate(hand.parts[1:], 1)
                for h in (obs["jaw"][i - 1],)
            ],
        ]
    )

    def matrix(q):
        return Rotation.from_rotvec((q * step) @ basis).as_matrix() @ base

    def permitted(q):
        return clear_route(np.array([base, matrix(q)]), pts, pads, c, pitch, unit)[0]

    stencil = np.r_[np.eye(2), -np.eye(2)]
    audit["initial_stencil_feasible"] = [bool(permitted(q)) for q in stencil]
    io.guide = None
    shift = np.zeros(3)
    q_now = np.zeros(2)
    cmd = xyz.copy()
    Rcmd = base.copy()
    sampling = False
    gain = -np.expm1(-DT / 0.012)
    ticks = 0
    raw = filtered.copy()
    samples = audit["samples"]

    def servo(pos, rot):
        io.data.qpos[:7] = io.goal_q
        mujoco.mj_forward(io.model, io.data)
        delta = np.r_[
            pos - io.data.site_xpos[io.tcp],
            Rotation.from_matrix(rot @ io.data.site_xmat[io.tcp].reshape(3, 3).T).as_rotvec(),
        ]
        mujoco.mj_jacSite(io.model, io.data, io.jp, io.jr, io.tcp)
        J = np.vstack((io.jp[:, :7], io.jr[:, :7]))
        old = io.goal_q.copy()
        io.goal_q = np.clip(
            old + np.clip(J.T @ np.linalg.solve(J @ J.T + 1.0e-6 * np.eye(6), delta), -0.05, 0.05),
            *io.model.jnt_range[:7].T,
        )
        q = np.clip(io.goal_q, *io.model.actuator_ctrlrange[:7].T)
        io.steps = iter(io.command + (q - io.command) * i / 5.0 for i in range(1, 6))
        quat = Rotation.from_matrix(rot).as_quat()[[3, 0, 1, 2]]
        io.station.ref = np.r_[pos, quat]
        k = io.station.kin()
        io.rows.append(
            np.r_[
                k[0],
                pos,
                quat,
                old,
                io.goal_q,
                k[8:15],
                k[17:24],
                (io.goal_q - old) / 0.005,
                np.linalg.norm(delta[:3]),
                np.linalg.norm(delta[3:]),
                np.linalg.norm(pos - k[1:4]),
                io.filtered_wrench,
                1,
            ]
        )

    def tick(u):
        nonlocal q_now, ticks, cmd, Rcmd, raw
        frac = (air[2] - filtered[2]) / air[2]
        speed = np.r_[-0.007 * (filtered[:2] - air[:2]), 0.007 * air[2] * (frac - 1.0)]
        speed /= max(1.0, np.linalg.norm(speed) / 0.008)
        if not sampling:
            shift[:] += DT * speed
        if ticks % 5 == 0:
            Rcmd = matrix(u)
            cmd = xyz + (base - Rcmd) @ pivot + shift
            cmd[2] = xyz[2] + bottom - (pts @ Rcmd[2]).min() + shift[2]
            servo(cmd, Rcmd)
        raw = io.tick(0.0)
        filtered[:] += gain * (raw - filtered)
        recorder(2, raw, filtered, cmd[2])
        q_now = u.copy()
        ticks += 1

    if load_reversal:
        for _ in range(150):
            tick(np.zeros(2))

    def sample(u):
        nonlocal sampling
        sampling = False
        prev = q_now.copy()
        travel = int(np.ceil(1.5 * pitch * np.linalg.norm(u - prev) / (0.008 * DT)))
        for i in range(travel):
            s = (i + 1) / travel
            tick(prev + (u - prev) * s * s * (3.0 - 2.0 * s))
        sampling = True

        def stationary():
            history = []
            for i in range(240):
                tick(u)
                if i >= 180:
                    k = io.station.kin()
                    R, N, m, h = contact_wrench(k, raw, c, air[2], plane)
                    angles = (Rotation.from_matrix(R @ base.T).as_rotvec() @ basis.T) / step
                    history.append(np.r_[angles, basis @ m, N, np.linalg.norm(raw[:2] - air[:2])])
            return history

        history = stationary()
        probes = []
        normal_budget = 5 + int(
            np.ceil(abs(float(cmd[2]) - float(io.station.kin()[3])) / (pitch * 0.1))
        )
        for correction in range(normal_budget):
            if not history:
                break
            values = np.asarray(history)
            N = float(values[:, 4].mean())
            probes.append((float(shift[2]), N))
            if abs(N - air[2]) <= 0.02 * air[2] and values[:, 4].std() <= 0.02 * air[2]:
                break
            if correction == normal_budget - 1:
                break
            # At a fixed orientation, normal load decreases with height. Solve
            # this measured monotone relation instead of integrating force while
            # simultaneously treating the samples as a static angular response.
            high_load = [p for p in probes if p[1] >= air[2]]
            low_load = [p for p in probes if p[1] <= air[2]]
            pairs = [(b[0] - a[0], a, b) for a in high_load for b in low_load if b[0] > a[0]]
            if pairs:
                _, a, b = min(pairs, key=lambda row: row[0])
                fraction = float(np.clip((a[1] - air[2]) / (a[1] - b[1]), 0.1, 0.9))
                goal = a[0] + fraction * (b[0] - a[0])
            elif len(probes) > 1 and abs(probes[-1][0] - probes[-2][0]) > 1.0e-8:
                a, b = probes[-2:]
                slope = (b[1] - a[1]) / (b[0] - a[0])
                change = (air[2] - N) / slope if slope < -1.0 else (N - air[2]) * 1.0e-4
                goal = shift[2] + float(np.clip(change, -pitch * 0.1, pitch * 0.1))
            else:
                goal = shift[2] + float(np.clip((N - air[2]) * 1.0e-4, -pitch * 0.1, pitch * 0.1))
            initial = float(shift[2])
            travel = max(50, int(np.ceil(abs(goal - initial) / (0.001 * DT))))
            for j in range(travel):
                f = (j + 1) / travel
                shift[2] = initial + (goal - initial) * f * f * (3.0 - 2.0 * f)
                tick(u)
            history = stationary()
        audit.setdefault("matched_load_samples", []).append(
            dict(heights_loads=probes, command=u.tolist(), normal_budget=int(normal_budget))
        )
        sampling = False
        if not history:
            return None
        a = np.array(history)
        measured = a.mean(axis=0)
        if measured[4] <= 0:
            return None
        means = np.r_[measured[:2], measured[2:4] / measured[4], measured[4] / air[2], measured[5]]
        a[:, 2:4] /= measured[4]
        samples.append(
            dict(
                command=u.tolist(),
                encoder=means[:2].tolist(),
                arm_mm=(1000 * means[2:4]).tolist(),
                N_over_W=float(means[4]),
                horizontal_N=float(means[5]),
                sd_mm=(1000 * a.std(0)[2:4]).tolist(),
            )
        )
        return means[:2], means[2:4]

    height = float((base @ c)[2] - bottom)
    selected, fit = solve(sample, permitted, step, height, unit, pitch, variant=geometry["variant"])
    final = sample(selected)
    k = io.station.kin()
    measured_R = Rotation.from_quat(k[[5, 6, 7, 4]]).as_matrix()
    opened = np.vstack(
        [hand.parts[0], *[part + 0.036 * hand.axes[i] for i, part in enumerate(hand.parts[1:], 1)]]
    )
    opening_clearance = float(k[3] - plane + (opened @ measured_R[2]).min())
    audit["opening_clearance_mm"] = 1000 * opening_clearance
    audit["opening_pose_reverted"] = False
    if opening_clearance < 0.0:
        audit["opening_pose_reverted"] = True
        selected = np.zeros(2)
        final = sample(selected)
    audit.update(
        **fit,
        selected_deg=np.rad2deg(selected * step).tolist(),
        ticks=ticks,
        final_arm_mm=(1000 * final[1]).tolist() if final else None,
    )
    return cmd[:2].copy(), float(cmd[2]), Rcmd.copy(), raw, audit
