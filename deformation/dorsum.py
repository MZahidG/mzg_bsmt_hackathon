"""Pose dorsal surface patches using measured nasal landmarks, in model mm per slider mm."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import solve
from scipy.signal import find_peaks
from scipy.spatial.distance import cdist

from anatomy import frame
from .basis import wendland


# Eyelid loops and the vermilion boundary on the public 468-point topology.
_RIGHT_EYELID = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
_LEFT_EYELID = (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466)
_OUTER_LIP = (61, 185, 40, 37, 0, 267, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
_FIXED_RIMS = np.array(_RIGHT_EYELID + _LEFT_EYELID + _OUTER_LIP)


def _smoothstep(t):
    t = np.clip(t, 0, 1)
    return t**3 * (10 + t * (-15 + 6 * t))


# v8: deeper dorsal roof and a stronger pull onto the measured hump. Older
# deformation versions keep their archived constants unchanged.
HUMP_V8 = dict(
    gain=1.30,          # dorsal roof travel per slider mm (rhinion), tip coupling unchanged
    dorsum=1.25,        # caudal dorsum share (v7: 0.89)
    wall_z=0.45,        # sidewall forward share (v7: 0.33)
    wall_n=0.28,        # sidewall normal share (v7: 0.24)
    min_excess=0.012,   # smallest hump (x nasal width) that is fitted; lower values fit flat noses
    ramp=0.008,         # certainty ramp: a real hump reaches full fit sooner (v7: 0.010)
    peak_floor=0.62,    # strength away from the crest (v7: 0.76)
    peak_gain=0.48,     # extra strength at the crest (v7: 0.24)
    roof_width=0.14,    # half-width of the moving roof (v7: 0.11)
    roof_depth=0.10,    # depth below the ridge that still moves fully (v7: 0.075)
    tip_turn_deg=0.0,   # extra lobule turn per slider mm about the subnasale (v7: 0)
    tilt_per_abs_mm=-1.0,  # rotation-tool degrees per |hump mm|: a larger or a reduced hump
                           # both lower the tip (smaller nasolabial angle), applied in deform()
    strut_scale=0.0,    # share of the lobule's forward/back travel that follows the hump (v7: 1);
                        # 0 keeps tip projection and stops the alar-lip folds that clipped -8
    supratip=0.29,      # supratip share before basal transfer (v7: 0.29)
    kernel_scale=1.6,   # RBF support x radius; larger gives a softer dorsum-to-tip run (v7: 1.6)
    aperture=0.0,       # share of the nostril-opening strain that follows the hump (v7: 1)
)
# v9: the hump slider follows the person's own dorsal arc (height above the straight
# radix-to-tip line). Minus the arc height in mm gives a straight bridge.
HUMP_V9 = dict(
    gain=1.15,         # silhouette mm at the highest point per slider mm; 1.15 offsets the
                       # tip drop (tilt_per_abs_mm) so minus the arc height reads straight
    floor=0.15,        # share spread evenly along the bridge (keeps flat noses responsive)
    min_arc=0.01,      # arcs lower than this (x alar width) are not reshaped
    ramp=0.02,         # arc height over which the reshaping fades in
    max_ratio=3.0,     # largest rescale of the coupled field at one station
    vault_width=0.30,  # half-width (x alar width) that follows the ridge fully, sidewalls included
    vault_depth=0.22,  # depth below the ridge (x alar width) that follows fully
    tip_start=0.88,    # station where the reshaping hands over to the tip field
    passes=3,          # silhouette calibration passes
    dorsum_share=0.7,  # dorsum travel relative to the rhinion when the hump grows or shrinks
    knee=-3.5,         # slider value of the straight bridge; below it the dorsum sinks
    slide_end=-8.0,    # slider value at which the dorsum reaches the full scoop
    slide_ratio=6.0,   # largest rescale (either sign) of the field for the scoop
    # Below the knee, as in a reduction rhinoplasty, the bridge stays straight from the radix
    # to a tip that is set back and turned up, so the whole nose gets smaller, and sinks below
    # that line by slide_mm, most at the rhinion.
    slide_mm=4.5,      # how far the bridge sinks below the radix-to-tip line at slide_end (mm)
    slide_center=None,  # where it sinks most (0 radix, 1 tip); None = at the rhinion
    slide_shape=1.0,   # larger narrows the scoop around its centre, smaller widens it
    slide_deproject=4.0,  # tip projection lost by slide_end (mm), along the projection tool
    slide_tip_deg=3.5,  # lobule turn-up (rotation-tool degrees) per slider mm below the knee
)
_HUMP_V7 = dict(gain=1.0, min_excess=0.012, ramp=0.010, peak_floor=0.76, peak_gain=0.24, roof_width=0.11, roof_depth=0.075)


def fit_hump_field(basis, vertices, edges, marks, radius, version=7, tip_move=None):
    """Move the convex segments of the actual profile and retain the coupled basal field."""
    k = HUMP_V8 if version >= 8 else _HUMP_V7
    x, y, z, _ = frame(vertices)
    relative = vertices - vertices[marks["nasion"]]
    height, depth, lateral = relative @ -y, relative @ z, relative @ x
    length = height[marks["pronasale"]]
    width = np.linalg.norm(vertices[marks["alare_left"]] - vertices[marks["alare_right"]])
    if length <= 0.2 * width or width < 1e-6:
        return basis
    station = height / length
    # Orthographic lateral silhouette: intersect the anterior roof with equally
    # spaced horizontal slices. The generator can be off the anatomical midline.
    near = (abs(lateral) < 0.36 * width) & (depth > -0.5 * width) & (station > -0.45) & (station < 1.45)
    a, b = edges[near[edges].all(axis=1)].T
    span = station[b] - station[a]
    steps = np.linspace(0, 1, 101)
    profile = np.zeros_like(steps)
    crest = np.zeros_like(steps)
    for i, h in enumerate(steps):
        crosses = (abs(span) > 1e-7) & ((station[a] - h) * (station[b] - h) <= 0)
        if not crosses.any():
            return basis
        first, second = a[crosses], b[crosses]
        t = (h - station[first]) / span[crosses]
        depths = depth[first] + t * (depth[second] - depth[first])
        peak = np.argmax(depths)
        profile[i] = depths[peak]
        crest[i] = lateral[first[peak]] + t[peak] * (lateral[second[peak]] - lateral[first[peak]])
    profile = gaussian_filter1d(profile, 3, mode="nearest")
    if version >= 9:
        origin = vertices[marks["nasion"]]

        def silhouette(points):
            rel = points - origin
            st, dp = (rel @ -y) / length, rel @ z
            sp = st[b] - st[a]
            out = np.full_like(steps, np.nan)
            for i, h in enumerate(steps):
                c = (abs(sp) > 1e-7) & ((st[a] - h) * (st[b] - h) <= 0)
                if c.any():
                    t = (h - st[a][c]) / sp[c]
                    out[i] = (dp[a][c] + t * (dp[b][c] - dp[a][c])).max()
            return out

        # tip_move: the vertical lobule turn at slide_end (|hump| drop plus the below-knee
        # turn-up) that fields() adds. The reference is read against that final pose.
        if tip_move is None:
            tip_move = np.zeros_like(vertices)
        return _fit_arc(
            basis, vertices, profile, steps, crest, station, lateral, depth, width, radius, silhouette, length,
            depth[marks["pronasale"]] + tip_move[marks["pronasale"]] @ z, tip_move, tip_move[marks["pronasale"]] @ y,
            station[marks["rhinion"]], station[marks["dorsum"]],
        )
    # Distance above chords of several lengths distinguishes a bony shoulder
    # and a longer convex vault from both a straight sloping bridge and the tip.
    end = np.clip(station[marks["supratip"]] + 0.05, 0.62, 0.86)
    heights = np.clip(steps, 0.02, end)
    excess = np.zeros_like(steps)
    for half_span in (0.13, 0.20, 0.27):
        lo, hi = np.maximum(0.02, heights - half_span), np.minimum(end, heights + half_span)
        left = np.interp(lo, steps, profile)
        chord = left + (np.interp(hi, steps, profile) - left) * (heights - lo) / (hi - lo)
        excess += np.maximum(0, np.interp(heights, steps, profile) - chord) / 3
    peaks = find_peaks(excess, height=max(k["min_excess"] * width, 0.45 * excess.max()), prominence=0.005 * width)[0]
    if not len(peaks):
        return basis
    certainty = _smoothstep((excess.max() / width - k["min_excess"]) / k["ramp"])
    # Keep the bridge between two genuine shoulders connected. Its recession
    # differs by the measured prominence, preventing narrow paired hollows.
    first, last = steps[peaks[[0, -1]]]
    reach = radius / length * 0.58
    proximal = (steps - max(0, first - reach)) / min(first, reach)
    root = _smoothstep(proximal)
    # At a high shoulder there is little span between the fixed radix and
    # the peak. A flat-ended S-curve concentrates retreat into one steep
    # segment. Join the root along its existing tangent and ease into the crest.
    at_radix = 1 - _smoothstep((first / reach - 0.65) / 0.35)
    tangent = 1 - (1 - np.clip(proximal / 1.30, 0, 1)) ** 2
    root += at_radix * (tangent - root)
    tip = 1 - _smoothstep((steps - last) / min(1 - last, reach))
    strength = k["gain"] * (k["peak_floor"] + k["peak_gain"] * excess / excess.max())
    target = np.interp(station, steps, root * tip * strength)
    crest = np.interp(station, steps, gaussian_filter1d(crest, 4, mode="nearest"))
    behind = np.interp(station, steps, profile) - depth
    roof = 1 - _smoothstep((abs(lateral - crest) - k["roof_width"] * width) / (0.60 * radius))
    roof *= 1 - _smoothstep((behind - k["roof_depth"] * width) / (0.54 * radius))
    # Blend back into the existing tip and columella response below the roof.
    roof *= _smoothstep(station / 0.022) * (1 - _smoothstep((station - last) / (0.99 - last)))
    correction = certainty * roof * (target - basis @ z)
    return basis + correction[:, None] * z


def _fit_arc(
    basis, vertices, profile, steps, crest, station, lateral, depth, width, radius, silhouette, length, tip_depth,
    tip_move, tip_rise, at_rhinion, at_dorsum,
):
    """v9: reshape the dorsal field along its length to the person's own arc.

    The arc is the silhouette's height above the straight radix-to-tip line. Per
    slider mm the highest point of the arc travels HUMP_V9["gain"] mm and every
    other station travels in proportion to its own height, so a slider of minus
    the arc height leaves a straight dorsum and a positive value enlarges the
    same hump. Sidewalls keep their share of the ridge motion at each station.
    """
    k = HUMP_V9
    arc = profile - (profile[0] + (profile[-1] - profile[0]) * steps)
    arc = np.maximum(gaussian_filter1d(arc, 2, mode="nearest"), 0)
    height = arc.max()
    certainty = _smoothstep((height / width - k["min_arc"]) / k["ramp"])
    if certainty <= 0:
        return basis
    # A small even share keeps a straight bridge responsive and joins the ends.
    shape = (1 - k["floor"]) * arc / height + k["floor"] * np.sin(np.pi * steps)
    # Growing or reducing, the rhinion (bony-cartilage junction) moves most and the lower
    # dorsum a little less: the share runs from 1 at the rhinion to dorsum_share at the dorsum.
    lean = np.interp(steps, [at_rhinion, max(at_dorsum, at_rhinion + 0.05)], [1.0, k["dorsum_share"]])
    shape = shape * lean
    shape = shape / shape.max()
    target = k["gain"] * shape
    crest = np.interp(station, steps, gaussian_filter1d(crest, 4, mode="nearest"))
    behind = np.interp(station, steps, profile) - depth
    # The dorsal vault, both sidewalls included, fading into the radix and the lobule.
    region = 1 - _smoothstep((abs(lateral - crest) - k["vault_width"] * width) / (0.60 * radius))
    region *= 1 - _smoothstep((behind - k["vault_depth"] * width) / (0.54 * radius))
    region *= _smoothstep(station / 0.03) * (1 - _smoothstep((station - k["tip_start"]) / (1.0 - k["tip_start"])))
    w = certainty * region
    # Rescale the field station by station until one slider mm moves the visible
    # silhouette by the target (vertical travel on the sloped bridge included).
    rest = silhouette(vertices)

    def calibrate(field, goal, low, high=k["max_ratio"]):
        for _ in range(int(k["passes"])):
            response = silhouette(vertices - field) - rest
            response = -np.interp(steps, steps[np.isfinite(response)], response[np.isfinite(response)])
            response = gaussian_filter1d(response, 2, mode="nearest")
            # Signed: the slope field may also raise a station (the rounded supratip lobule).
            denom = np.where(abs(response) < 0.05, 0.05, response)
            ratio = np.clip(goal / denom, low, high)
            if low > 0:
                ratio = np.where(goal < 0.02, 1.0, ratio)
            field = field * (1 - w + w * np.interp(station, steps, ratio))[:, None]
        return field

    fitted = calibrate(basis, target, 1 / k["max_ratio"])
    # Past the straight bridge (slider below `knee`) the dorsum is carried, linearly per
    # slider mm, from its silhouette at the knee to the scoop reached at
    # slide_end: a bowl below the line from the radix to the tip, deepest at slide_center,
    # with the tip at its final height. Stations past that tip are left to the tip field.
    def line_of(points):
        line = silhouette(points)
        return np.interp(steps, steps[np.isfinite(line)], line[np.isfinite(line)])

    # The silhouette at the knee with the lobule already in its final pose: the slope
    # field then corrects the supratip the turned-up lobule pushes forward as well.
    at_knee = line_of(vertices + k["knee"] * fitted + tip_move)
    final = length - tip_rise
    u = steps * length / final
    # A sine bowl, deepest (slide_mm below the line) at the rhinion, or at slide_center if set.
    center = k["slide_center"] if k["slide_center"] is not None else at_rhinion * length / final
    warp = np.clip(u, 0, 1) ** (np.log(0.5) / np.log(np.clip(center, 0.1, 0.9)))
    reference = -k["slide_mm"] * np.sin(np.pi * warp) ** k["slide_shape"]
    wanted = at_knee[0] + (tip_depth - at_knee[0]) * u + reference
    span = k["knee"] - k["slide_end"]
    slide = np.where(u <= 1, (at_knee - wanted) / span, 0.0)
    slide = gaussian_filter1d(slide, 2, mode="nearest")
    return fitted, calibrate(basis, slide, -k["slide_ratio"], k["slide_ratio"])


def _wall_normal(vertices, marks, sidewall, axes):
    """Cross-section normal from the individual's ridge-to-wall rise and half-width."""
    x, y, z = axes
    root = vertices[marks["nasion"]]
    lower = vertices[marks["supratip"]]
    wall = vertices[sidewall]
    span = (lower - root) @ y
    station = np.clip(((wall - root) @ y) / span, 0, 1) if abs(span) > 1e-7 else 0.5
    ridge = root + station * (lower - root)
    width = (wall - ridge) @ x
    rise = max(0, (ridge - wall) @ z)
    slope = np.arctan2(rise, max(abs(width), 1e-6))
    return np.sign(width) * np.sin(slope) * x + np.cos(slope) * z


def _hump_base_handles(v, marks, x, z, mobile_strut, turn=0.0, scale=1.0):
    """Follow the flexing tip envelope along the person's basal midline and both alar rims.

    turn (v8, radians per slider mm): as in the aesthetic clinic, a larger hump comes with
    a drooping tip (smaller nasolabial angle) and a reduced hump lets the tip rotate up.
    The lobule turns about the planted subnasale, the same pivot as the rotation tool.
    """
    apex = v[marks["pronasale"]]
    foot = v[marks["subnasale"]]
    sagittal = apex - foot
    sagittal -= (sagittal @ x) * x
    length = np.linalg.norm(sagittal)
    if length < 1e-6:
        return []
    tangent = sagittal / length

    def along_strut(point):
        arm = (point - foot) / length
        station = np.clip(arm @ tangent, 0, 1)
        # A small pitch about the basal attachment accompanies anterior travel.
        # Use normalized rest lever arms so head scale and pose do not set the gains.
        if mobile_strut:
            # The foot stays planted. The middle of the visible columella bows
            # with the advancing lobule, with a little pitch about its attachment.
            advance = 0.48 * np.sqrt(station) + 0.16 * station * (1 - station)
            return scale * (advance * z + 0.145 * np.cross(x, arm)) + turn * np.cross(x, point - foot)
        return scale * (0.36 * np.sqrt(station) * z + 0.115 * np.cross(x, arm)) + turn * np.cross(x, point - foot)

    # Two intermediate ring pairs bound the skin strip between the nostrils.
    # Carry these controls with any manually repositioned apex or columella.
    col = marks["columella"]
    handles = [(marks["pronasale"], along_strut(apex)), (col, along_strut(v[col]))]
    for idx, canonical, label in (
        (1, 4, "pronasale"),
        (19, 94, "columella"),
        (125, 94, "columella"),
        (354, 94, "columella"),
        (141, 94, "columella"),
        (370, 94, "columella"),
    ):
        point = v[idx] + v[marks[label]] - v[canonical]
        handles.append((point, along_strut(point)))
    for side in ("right", "left"):
        dome = marks["tip_" + side]
        handles.append((dome, 0.93 * along_strut(v[dome])))
        # The mobile rim follows the lobule with a small medial component. At
        # the alar cheek attachment the interpolant is pinned independently.
        for site, share in (("nostril_", 0.37), ("wing_", 0.18)):
            idx = marks[site + side]
            toward_tip = apex - v[idx]
            lateral = (toward_tip @ x) / max(np.linalg.norm(toward_tip), 1e-6)
            handles.append((idx, share * (along_strut(apex) + 0.15 * lateral * x)))
    return handles


def dorsal_basis(
    key, vertices, marks, distances, radius, ridge=None, *, basal_coupling=True, mobile_strut=False, version=7
):
    """Construct four dorsal fields. The caller applies side masks and paint, then subdivision."""
    deep = version >= 8
    v = np.asarray(vertices, dtype=float)
    x, y, z, _ = frame(v)
    walls = [marks["sidewall_right"], marks["sidewall_left"]]
    normals = [_wall_normal(v, marks, idx, (x, y, z)) for idx in walls]
    tips = [marks["tip_right"], marks["tip_left"]]
    # All displacements are per unit control, not healthy target proportions.
    # The sign of the supratip tool denotes deepening the break.
    basal_centres = []
    if key == "hump":
        primary = list(ridge) if ridge else [marks["rhinion"]]
        mask_centres = primary if ridge else [marks["rhinion"], marks["dorsum"]]
        crown = HUMP_V8["gain"] if deep else 1.0
        handles = [(i, crown * z) for i in primary]
        if not ridge:
            handles.append((marks["dorsum"], (HUMP_V8["dorsum"] if deep else 0.89) * z))
        if basal_coupling:
            # The dorsal field formerly ended before the tip. Permit a connected
            # path down the septal envelope, while the subnasale and alar feet stay fixed.
            tip = marks["pronasale"]
            reach = min(distances[i][tip] for i in mask_centres)
            transfer = 1 - _smoothstep((reach / radius - 1.30) / 1.15)
            shoulder_gain = 0.41 if mobile_strut else 0.30
            base = HUMP_V8["supratip"] if deep else 0.29
            handles.append((marks["supratip"], (base + shoulder_gain * transfer) * z))
            turn = np.deg2rad(HUMP_V8["tip_turn_deg"]) if deep else 0.0
            scale = HUMP_V8["strut_scale"] if deep else 1.0
            handles.extend(
                (i, transfer * vector)
                for i, vector in _hump_base_handles(v, marks, x, z, mobile_strut, turn, scale)
            )
            if transfer > 0:
                basal_centres = [
                    tip,
                    marks["columella"],
                    marks["supratip"],
                    marks["nostril_right"],
                    marks["nostril_left"],
                ]
        else:
            handles += [(marks["nasion"], 0.12 * z), (marks["supratip"], 0.29 * z)]
        wz, wn = (HUMP_V8["wall_z"], HUMP_V8["wall_n"]) if deep else (0.33, 0.24)
        handles += [(i, wz * z + wn * n) for i, n in zip(walls, normals)]
    elif key == "root":
        mask_centres = [marks["nasion"]]
        handles = [(marks["nasion"], z), (marks["glabella"], 0.14 * z)]
        handles += [(marks["rhinion"], 0.34 * z), (marks["dorsum"], 0.10 * z)]
        handles += [(i, 0.12 * z + 0.14 * n) for i, n in zip(walls, normals)]
    elif key == "bridge_width":
        mask_centres = walls
        handles = [(walls[0], -0.5 * x), (walls[1], 0.5 * x)]
        # Widen the same dorsal line through the upper and lower vault. Place
        # the two shoulder controls on this person's existing surface, indexed
        # symmetrically in the fixed 468-point chart (upper / caudal midvault).
        for i, upper, lower, sign in zip(walls, (122, 351), (236, 456), (-1, 1)):
            canonical = 174 if sign < 0 else 399
            offset = v[i] - v[canonical]
            handles.extend(
                [
                    (v[upper] + offset, sign * 0.32 * x),
                    (v[lower] + offset, sign * 0.37 * x),
                ]
            )
    elif key == "supratip":
        mask_centres = [marks["supratip"]]
        handles = [(marks["supratip"], -z), (marks["dorsum"], -0.39 * z)]
        handles += [(i, -0.08 * z - 0.12 * n) for i, n in zip(walls, normals)]
        # The apex remains the reference against which the break is read.
        handles += [(i, -0.09 * z) for i in tips]
    else:
        raise ValueError(f"Unsupported dorsal control: {key}")

    # Fixed borders on the dorsal line, nasal base, inner eye corners and cheeks
    # let the moving vault fade back into the unchanged rest surface.
    fixed = (
        "glabella",
        "nasion",
        "rhinion",
        "dorsum",
        "supratip",
        "pronasale",
        "tip_right",
        "tip_left",
        "alare_right",
        "alare_left",
        "wing_right",
        "wing_left",
        "subnasale",
        "columella",
        "upper_lip",
        "forehead",
        "chin",
    )
    handles += [(marks[name], np.zeros(3)) for name in fixed]
    handles += [(idx, np.zeros(3)) for idx in (133, 362, 33, 263, 116, 345, 50, 280, 13)]
    points, displacement = [], []
    # Moved labels can coincide with a stationary border. Prefer the user's
    # handle and merge nearly coincident controls to avoid ill-conditioned fits.
    facial_width = np.linalg.norm(v[33] - v[263])
    merge_mm = facial_width * 0.012
    for handle, value in handles:
        p = v[handle] if np.isscalar(handle) else handle
        if points and np.min(np.linalg.norm(np.asarray(points) - p, axis=1)) < merge_mm:
            continue
        points.append(p)
        displacement.append(value)
    points = np.asarray(points)
    kernel_radius = radius * (HUMP_V8["kernel_scale"] if deep and key == "hump" else 1.6)
    # On distinct points in three spatial dimensions this Wendland Gram matrix
    # is positive definite. Only one small Cholesky factorization is needed.
    kernel = wendland(cdist(points, points), kernel_radius)
    coefficients = solve(kernel, displacement, assume_a="pos", check_finite=False)

    # A surface-distance gate prevents nearby disconnected scalp charts and
    # folded undersides from receiving the interpolant across empty space.
    distance = np.min([distances[i] for i in mask_centres], axis=0)
    roi = distance < 1.55 * radius
    if basal_centres:
        basal_distance = np.min([distances[i] for i in basal_centres], axis=0)
        roi |= basal_distance < 1.55 * radius
    basis = np.zeros_like(v)
    envelope = 1 - _smoothstep((distance[roi] / radius - 0.58) / 0.97)
    if basal_centres:
        basal_envelope = 1 - _smoothstep((basal_distance[roi] / radius - 0.58) / 0.97)
        envelope += (1 - envelope) * transfer * basal_envelope
    # Leave a narrow collar around the eyelids and lips so a wide nasal brush
    # cannot tug them. Preserve explicitly reassigned handles inside this collar.
    collar = 0.055 * facial_width
    fixed_rims = v[_FIXED_RIMS]
    fixed_rims = fixed_rims[cdist(fixed_rims, v[mask_centres]).min(axis=1) > collar]
    if len(fixed_rims):
        clearance = cdist(v[roi], fixed_rims).min(axis=1)
        envelope *= _smoothstep((clearance / collar - 0.2) / 0.8)
    basis[roi] = envelope[:, None] * (wendland(cdist(v[roi], points), kernel_radius) @ coefficients)
    # Numerical residuals of the solve at stationary handles are not intended motion.
    basis[np.abs(basis) < 1e-12] = 0
    return basis
