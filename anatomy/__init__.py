"""Anatomical anchors on the canonical MediaPipe topology; left/right name the subject."""

import numpy as np

LANDMARKS = {
    "nasion": 168,
    "rhinion": 197,
    "pronasale": 4,
    "subnasale": 2,
    "supratip": 5,
    "columella": 94,
    "alare_right": 98,
    "alare_left": 327,
    "wing_right": 48,
    "wing_left": 278,
    "nostril_right": 59,
    "nostril_left": 289,
    "sidewall_right": 174,
    "sidewall_left": 399,
    "tip_right": 45,
    "tip_left": 275,
    "dorsum": 195,
    "root": 168,
    "tip": 4,
    "glabella": 9,
    "upper_lip": 0,
    "forehead": 10,
    "chin": 152,
}


def unit(vector):
    length = np.linalg.norm(vector)
    if length < 1e-7:
        raise ValueError("Anatomik referans noktaları çakışıyor.")
    return vector / length


def frame(vertices):
    """Orthonormal anatomical frame fixed on the unedited face."""
    x = unit(vertices[263] - vertices[33])
    up = vertices[10] - vertices[152]
    y = unit(up - np.dot(up, x) * x)
    z = unit(np.cross(x, y))
    return x, y, z, (vertices[33] + vertices[263]) / 2


def anchors(overrides, count):
    result = LANDMARKS.copy()
    for key, index in (overrides or {}).items():
        if key not in result or type(index) is not int or not 0 <= index < count:
            raise ValueError("Geçersiz anatomik etiket.")
        result[key] = index
    return result
