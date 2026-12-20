import numpy as np
from scipy.spatial.transform import Rotation


def capture_roundtrip(st, scan, trace, target):
    from .depth_sensor import ObservedStereo
    from .scene import GRASP_PATH_BIT
    from .signals import note_row, smooth

    p, base, observed = target
    camera = ObservedStereo(st)
    camera.archive_unresolved_exposures = True
    history = []
    valid = True
    for start, end, label in ((base, observed, "support_view"), (observed, base, "work_area")):
        turn = Rotation.from_matrix(end @ start.T).as_rotvec()
        ticks = max(1350, round(1350 * np.rad2deg(np.linalg.norm(turn)) / 32.0))
        for i in range(ticks + 650):
            if i % 5 == 0:
                st.servo(
                    p, Rotation.from_rotvec(smooth(min(i / ticks, 1.0)) * turn).as_matrix() @ start
                )
            st.step(0.0)
            w = st.wrench()
            if i % 5 == 0:
                history.append(np.r_[st.kin(), w])
            # The evaluator may invalidate an acquisition but supplies no action or observation.
            table, _, bits, hit = st.truth()
            valid &= table <= 0.012 and not hit and ((bits & 3) == 3 or bool(bits & GRASP_PATH_BIT))
            note_row(st, -1, w, w, st.ref[2], 0.0)
        try:
            camera.capture(st, label)
        except ValueError as error:
            if "work surface" not in str(error):
                raise
    stack = np.asarray(history)
    extra = camera.arrays()
    updated = {
        key: np.concatenate((v, extra[key])) if key.startswith("frame_") else v
        for key, v in scan.items()
    }
    updated["air_history"] = np.vstack((scan["air_history"], stack))
    return updated, stack[-20:, -6:].mean(0), bool(valid)
