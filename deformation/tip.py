"""Landmark-constrained motion of the tip lobule, columella and alar shoulders."""

import numpy as np
from scipy.spatial.distance import cdist

from anatomy import frame, unit
from .basis import wendland


# Unit surface response at paired and central anatomical sites. Fractions are
# interpolation design choices, not measured cartilage stiffness constants.
_SITES = (
    "nasion",
    "rhinion",
    "dorsum",
    "supratip",
    "pronasale",
    "tip",
    "columella",
    "subnasale",
    "nostril",
    "wing",
    "alare",
    "upper_lip",
)
_PAIRED = {"tip", "nostril", "wing", "alare"}
_RESPONSE = {
    "projection": (0, 0, 0.12, 0.53, 1, 0.96, 0.43, 0, 0.25, 0.19, 0, 0),
    "rotation": (0, 0, 0.10, 0.49, 1, 0.97, 0.72, 0, 0.31, 0.23, 0, 0),
    "length": (0, 0.08, 0.29, 0.61, 1, 0.94, 0.54, 0, 0.29, 0.19, 0, 0),
    "columella": (0, 0, 0, 0, 0.07, 0.06, 1, 0, 0.08, 0, 0, 0),
}


# v10 tip rotation slider, in mm of vertical tip travel. Downward (negative) the
# dropping lobule also brings out a soft dorsal convexity, growing as (|s|/range)^power
# so it is absent near zero and fades smoothly as the tip comes back up.
ROTATION_V10 = dict(
    range_mm=3.8,   # slider limit (either side): vertical pronasale travel in mm
    hump_mm=0.9,    # hump-tool millimetres added at the lowest setting
    hump_power=2.0,  # onset of that hump along the negative half of the slider
)


def _smoothstep(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def _surface_motion(vertices, anchors, values, radius, envelope):
    kernel = wendland(cdist(anchors, anchors), radius)
    coefficients = np.linalg.lstsq(kernel, values, rcond=1e-7)[0]
    active = envelope > 0
    motion = np.zeros((len(vertices), values.shape[1]))
    motion[active] = (wendland(cdist(vertices[active], anchors), radius) @ coefficients) * envelope[
        active, None
    ]
    return motion


# v11 projection: only the tip lobule moves. The whole dorsum (and the hump on it) down
# to the supratip point stays put; motion grows from there and is full once `full` of
# the way from the supratip to the pronasale.
PROJECTION_V11 = dict(full=0.6)


def tip_field(key, vertices, marks, distances, radius, still_dorsum=False):
    """Return a per-model unit translation field or Rodrigues rotation parameters."""
    x, y, z, _ = frame(vertices)
    # One unit of length changes the measured nasion-to-pronasale segment by
    # exactly one model mm; projection displaces the apex along the anterior axis.
    primary = "columella" if key == "columella" else "pronasale"
    apex = marks["pronasale"]
    col = marks["columella"]
    axis = {"projection": z, "columella": -y, "rotation": np.ones(1)}.get(key)
    if key == "length":
        length_axis = vertices[apex] - vertices[marks["nasion"]]
        axis = unit(length_axis) if np.linalg.norm(length_axis) > 1e-6 else -y
    handles = {}
    response = dict(zip(_SITES, _RESPONSE[key]))
    if still_dorsum:
        response.update(rhinion=0.0, dorsum=0.0, supratip=0.0)
    for site, amount in response.items():
        names = (site + "_right", site + "_left") if site in _PAIRED else (site,)
        for name in names:
            index = marks[name]
            motion = amount * axis
            if key == "length" and site in ("rhinion", "dorsum", "supratip"):
                # Extend the patient's existing dorsal contour progressively.
                tangent = vertices[index] - vertices[marks["nasion"]]
                if np.linalg.norm(tangent) > 1e-6:
                    motion = amount * unit(tangent)
            if key == "length" and site in ("columella", "nostril", "wing"):
                # The basal attachments stay fixed while the infratip skin
                # translates caudally with a smaller anterior component.
                motion = amount * (axis - 0.45 * (axis @ z) * z)
            if key == "projection" and site in ("nostril", "wing"):
                # As the tip advances relative to each fixed alar attachment,
                # the adjacent alar envelope follows the local medial pull.
                toward_lobule = vertices[apex] - vertices[index]
                lateral = toward_lobule @ x / max(np.linalg.norm(toward_lobule), 1e-6)
                motion = motion + 0.12 * amount * lateral * x
            handles[index] = motion
    # The columella changes the medial nostril margins and infratip lobule while
    # each outer alar contour stays registered. These interior support locations
    # lie between the user's movable anchors; they require no hidden cartilage mesh.
    primary_id = marks[primary]
    handles[primary_id] = axis
    anchors = list(vertices[list(handles)])
    values = list(handles.values())
    if key == "columella":
        for side in ("right", "left"):
            rim = vertices[marks["nostril_" + side]]
            anchors.append(0.66 * vertices[col] + 0.34 * rim)
            values.append(-0.68 * y)
        anchors.append(0.56 * vertices[col] + 0.44 * vertices[apex])
        values.append(-0.54 * y)
    # Physical kernels smooth the skin on both sides of each landmark. The
    # graph envelope prevents influence crossing a disconnected surface or lip.
    envelope = 1 - _smoothstep((distances[primary_id] / radius - 0.86) / 0.54)
    # Broad custom radii can otherwise transmit extrapolated motion to the
    # orbital margin and the cheek. Bound the footprint by the person's alae.
    lateral = (vertices - vertices[primary_id]) @ x
    half_width = max(
        abs(lateral[marks[name]]) for name in ("alare_right", "alare_left", "wing_right", "wing_left")
    )
    if half_width > 1e-6:
        envelope *= 1 - _smoothstep((abs(lateral) / half_width - 1.0) / 0.40)
    upper_extent = (vertices[marks["nasion"]] - vertices[marks["rhinion"]]) @ y
    if upper_extent > 1e-6:
        above_bridge = (vertices - vertices[marks["rhinion"]]) @ y
        envelope *= 1 - _smoothstep(above_bridge / upper_extent)
    lip = marks["upper_lip"]
    philtrum = vertices[marks["subnasale"]] - vertices[lip]
    if np.linalg.norm(philtrum) > 1e-6:
        levels = (vertices - vertices[lip]) @ unit(philtrum)
        # Clip to the half-space above the vermilion; let manually corrected
        # nasal anchors supersede that guard if they approach the lip.
        transition = min(np.linalg.norm(philtrum), levels[primary_id])
        if transition > 1e-6:
            envelope *= _smoothstep((levels / transition - 0.40) / 0.60)
    if still_dorsum:
        # Nothing at or above the supratip point moves; the lobule below it carries the motion.
        # Measured by height alone, so the nostril rims and alae below follow the lobule.
        start = vertices[marks["supratip"]]
        span = PROJECTION_V11["full"] * ((start - vertices[apex]) @ y)
        if span > 1e-6:
            envelope *= _smoothstep((start - vertices) @ y / span)
    motion = _surface_motion(vertices, np.asarray(anchors), np.asarray(values), radius, envelope)
    if key == "rotation":
        return {
            "weights": np.clip(motion[:, 0], 0, 1),
            "axis": -x,
            "pivot": vertices[marks["subnasale"]],
        }
    # A signed interpolation can overshoot zero at a pinned attachment.
    # Feather those lobes to rest instead of moving the philtrum backwards.
    motion *= _smoothstep((motion @ axis) / 0.05)[:, None]
    return {"basis": motion}
