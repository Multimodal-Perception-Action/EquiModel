import numpy as np

from .support_face_placement import margin


def material_faces(hull, vertices, center, hand, envelope, depth_step):
    faces = []
    for index, normal in enumerate(hull.equations[:, :3]):
        levels = vertices @ normal
        top = levels.max()
        height = top - center @ normal
        if height <= 0.0 or top - (envelope @ normal).max() <= depth_step:
            continue
        gaps = top - levels
        exact = margin(vertices[gaps <= 1.0e-10], center, normal)
        radius = exact if exact > 0.0 else margin(vertices[gaps <= depth_step], center, normal)
        if radius <= 0.0:
            continue
        turn = np.arccos(np.clip(-hand[2] @ normal, -1.0, 1.0))
        faces.append(((exact > 0.0, radius / height, -turn), index, normal, radius, height))
    return sorted(faces, key=lambda f: f[0], reverse=True)


def closest_headings():
    yield 0
    for magnitude in range(1, 180):
        yield magnitude
        yield -magnitude
    yield 180
