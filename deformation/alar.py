"""Patient-relative surface fields for the paired domes, nasal base, rim and ridge."""

import numpy as np
from scipy.spatial.distance import cdist

from anatomy import frame
from .basis import wendland


# Values are RHINOVA's visual design controls per mm on the slider. Each row gives
# lateral excursion per side and sagittal excursion. Distinct attachments make
# e.g. a convex free alar margin possible without widening the attached sill.
_WIDTH_HANDLES = {
    "tip_width": {
        "tip": (0.50, 0.0),
        "wing": (0.09, -0.018),
        "nostril": (0.05, -0.015),
        "alare": (0.0, 0.0),
        "pronasale": (0.0, -0.14),
        "supratip": (0.0, -0.035),
    },
    "base_width": {
        "alare": (0.50, 0.0),
        "wing": (0.39, -0.035),
        "nostril": (0.34, -0.025),
        "tip": (0.0, 0.0),
        "pronasale": (0.0, 0.0),
        "supratip": (0.0, 0.0),
    },
    "flare": {
        "nostril": (0.50, 0.0),
        "wing": (0.43, 0.075),
        "alare": (0.0, 0.0),
        "tip": (0.0, 0.0),
        "pronasale": (0.0, 0.0),
        "supratip": (0.0, 0.0),
    },
}


def _smoothstep(r):
    t = np.clip(r, 0, 1)
    return t * t * (3 - 2 * t)


def _gate_lower_face(vertices, marks, up, active):
    # The edge of the upper lip and the subjacent mouth stay at rest, including
    # with a large manual radius. Fade across the philtrum up to the nasal sill.
    lip = vertices[marks["upper_lip"]]
    # A low alar insertion can sit below subnasale on an asymmetric face.
    # Start the fade at the lower attachment so its stated mm remains exact.
    rise = np.min((vertices[[marks["subnasale"], *active]] - lip) @ up)
    if rise <= 1e-6:
        return np.ones(len(vertices))
    return _smoothstep((vertices - lip) @ up / rise)


def _paired_field(key, v, marks, distances, radius, x, z):
    control = _WIDTH_HANDLES[key]
    fixed = ["columella", "subnasale", "sidewall_right", "sidewall_left", "upper_lip"]
    handles = {marks[name]: np.zeros(3) for name in fixed}
    # Geodesic distance distinguishes rim/vestibule attachment from nearby
    # disconnected surfaces. Smooth Cartesian kernels shape the visible contour.
    for name, (lateral, anterior) in reversed(control.items()):
        if name in ("pronasale", "supratip"):
            handles[marks[name]] = anterior * z
        else:
            for side, sign in (("right", -1), ("left", 1)):
                handles[marks[f"{name}_{side}"]] = sign * lateral * x + anterior * z

    ids = list(handles)
    geodesic = np.stack([distances[i] for i in ids], axis=1)
    topological_gate = 1 - _smoothstep((geodesic / radius - 1.0) / 0.6)
    kernels = wendland(cdist(v, v[ids]), radius) * topological_gate
    # Minimum norm also handles coincident UV seam positions and edited labels.
    coefficients = np.linalg.lstsq(kernels[ids], np.array(list(handles.values())), rcond=1e-7)[0]
    field = kernels @ coefficients
    # Extrapolation through nearly coincident manually placed handles is bounded.
    norm = np.linalg.norm(field, axis=1)
    return field / np.maximum(1, norm / 0.65)[:, None]


def _straighten(v, marks, distances, radius, ridge, x, y, z, origin):
    names = ("nasion", "rhinion", "dorsum", "supratip", "pronasale", "columella")
    ids = list(dict.fromkeys(ridge or [marks[name] for name in names]))
    ids.sort(key=lambda i: v[i] @ y, reverse=True)
    center = v[ids]
    offsets = (center - origin) @ x
    sagittal = np.column_stack(((v - origin) @ y, (v - origin) @ z))
    offset_distance = cdist(sagittal, sagittal[ids])
    geodesic = np.stack([distances[i] for i in ids], axis=1)
    falloff = 1 - _smoothstep(geodesic / radius)
    envelope = 1 - np.prod(1 - falloff, axis=1)
    glabella = marks["glabella"]
    if glabella not in ids:
        # Fade into the fixed forehead at its measured glabella. Use the
        # patient's spacing so a short nasofrontal segment still moves fully.
        forehead_distance = distances[glabella]
        spacing = max(1e-6, np.min(forehead_distance[ids]))
        envelope *= _smoothstep(forehead_distance / spacing)
    # A lateral cross-section shares its ridge's correction. Interpolation
    # takes place in sagittal coordinates so opposite sidewalls track each other.
    weights = falloff / np.maximum(offset_distance, 1e-8) ** 2
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-16)
    result = -(weights @ offsets)[:, None] * x

    if len(ids) > 1:
        # Transport a transverse strip partway with the local tilt of the ridge.
        # Smoothly bound the estimated tilt at noisy or very close manual handles.
        tangent = np.gradient(center, axis=0)
        sagittal_tangent = tangent - (tangent @ x)[:, None] * x
        length = np.linalg.norm(sagittal_tangent, axis=1)
        sagittal_tangent /= np.maximum(length[:, None], 1e-8)
        angle = 0.32 * np.tanh((tangent @ x) / np.maximum(0.52 * length, 1e-8))
        sin = np.sin(angle)
        cos_delta = np.cos(angle) - 1
        for i, station in enumerate(center):
            side_arm = (v - station) @ x
            along = (v - station) @ sagittal_tangent[i]
            turn = (cos_delta[i] * side_arm - sin[i] * along)[:, None] * x
            turn += (sin[i] * side_arm + cos_delta[i] * along)[:, None] * sagittal_tangent[i]
            result += weights[:, i, None] * turn

    # 100 is the entire correction. The glabella and mouth do not define
    # movable handles. Preserve the exact target at every chosen ridge vertex.
    return result * (envelope / 100)[:, None]


def alar_basis(key, vertices, marks, distances, radius, ridge=None):
    """Return a vector per vertex per unit of the selected width or straightening tool."""
    v = np.asarray(vertices, dtype=float)
    x, y, z, origin = frame(v)
    if key == "straighten":
        field = _straighten(v, marks, distances, radius, ridge, x, y, z, origin)
        active = ridge or [marks["columella"], marks["pronasale"]]
    else:
        field = _paired_field(key, v, marks, distances, radius, x, z)
        active = [
            marks[f"{region}_{side}"]
            for region in ("alare", "nostril", "tip", "wing")
            for side in ("left", "right")
        ]
    return field * _gate_lower_face(v, marks, y, active)[:, None]
