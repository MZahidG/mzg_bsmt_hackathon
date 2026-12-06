"""External ears, placed from dataset proportions and kept off where the photos show them covered.

Each ear is a separate mesh component appended after the head (like the neck), so the
nose tools never reach it. Its lateral surface is an anatomical relief over a real ear
outline (helix rim, scapha, Y-shaped antihelix with its crura, triangular fossa, crus of
helix, a two-part concha down to the head, tragus, antitragus and a fleshy lobule); the
back of the ear runs from the rim down to an attachment ring tucked into the head.

Placement and size scale with the person's own face (outer-canthal width e). Measuring
the ear itself on the skin segmentation proved unreliable on the team dataset (the ear
island merges with the cheek or the nape), so every photo that faces the ear only
decides whether it is visible (a scarf or hair over it means no ear on that side) and
gives the ear its skin colour.
"""

import numpy as np

# Ear proportions in units of e (|v33 - v263|), from the eye centre: back (-z), down (-y).
# Team dataset, 6 people / 12 profiles with visible ears: the skin island ends at
# ~0.75 e (front of the ear) and ~1.25 e (back of the helix) behind the eye centre, the
# helix top near eye level; this agrees with adult anthropometry (ear length ~60-65 mm,
# tragion ~75 mm behind the eye). Two people wore scarves: both sides covered.
EAR_PRIOR = dict(back=1.0, centre_down=0.30, length=0.68, width_ratio=0.55, protrusion=0.19, tilt_deg=15.0)
EAR_UV = {"right": (0.012, 0.135, 0.012, 0.105), "left": (0.60, 0.723, 0.012, 0.105)}
ANGLES = 96
# Outline of the ear in its own plane (x posterior, y up; units of ear length, origin at
# the front-bottom), clockwise from the helix root: helix over the top, down the back,
# the lobule, then up the attached front edge past the intertragic notch and tragus.
OUTLINE = np.array([
    (0.10, 0.70), (0.11, 0.80), (0.15, 0.89), (0.22, 0.955), (0.32, 0.995), (0.43, 0.99),
    (0.52, 0.945), (0.575, 0.87), (0.60, 0.76), (0.595, 0.64), (0.57, 0.52), (0.53, 0.41),
    (0.48, 0.31), (0.44, 0.21), (0.40, 0.12), (0.34, 0.045), (0.26, 0.0), (0.18, 0.01),
    (0.12, 0.06), (0.095, 0.15), (0.10, 0.24), (0.06, 0.29), (0.04, 0.37), (0.05, 0.46),
    (0.08, 0.53), (0.085, 0.62),
])
POLE = np.array([0.27, 0.45])  # cavum conchae: polar centre of the lateral mesh
MID = np.array([0.32, 0.50])   # the point params["centre"] refers to
# Lateral rows (fraction of the outline radius from the pole), outline first.
LATERAL_S = np.array([1.0, 0.985, 0.965, 0.94, 0.91, 0.875, 0.83, 0.78, 0.73, 0.68, 0.62, 0.56,
                      0.50, 0.44, 0.38, 0.32, 0.26, 0.20, 0.15, 0.10])
# Back of the ear, from just under the rim to the attachment: (position between the rim
# and the attachment ring, height as a fraction of the rim height).
MEDIAL = np.array([(0.03, 0.88), (0.12, 0.70), (0.30, 0.48), (0.55, 0.27), (0.80, 0.10)])
SINK_MM = 1.5  # the attachment ring tucks into the head so no gap can show
LATERAL_UV = 0.72  # UV disc radius of the outer ear; the rest is the back of the ear
SKIN = (2, 3)


def _sides(vertices):
    """Lateral eye corner and outward direction for each side ('right' = subject's right)."""
    from anatomy import frame

    x, y, z, origin = frame(vertices)
    return x, y, z, {"right": (33, -x), "left": (263, x)}


def _frame_at(params, axes):
    x, y, z, out = axes
    tilt = np.deg2rad(params["tilt_deg"])
    up = np.cos(tilt) * y - np.sin(tilt) * z      # the top of the ear leans back
    back = np.cos(tilt) * (-z) - np.sin(tilt) * y  # posterior in the ear plane
    return up, back, out


def _height_field(head, centre, up, back, out, a, b, head_faces=None):
    """Head surface height (along `out`) under each in-plane point, relative to `centre`.

    A ray along -out hits the head triangles exactly; points with no hit fall back to an
    inverse-distance blend of nearby vertex heights.
    """
    from scipy.spatial import cKDTree

    rel = head - centre
    pa, pb, pn = rel @ back, rel @ up, rel @ out
    near = (pn > -40) & (np.hypot(pa, pb) < 80)
    tree = cKDTree(np.c_[pa[near], pb[near]])
    dist, idx = tree.query(np.c_[a, b], k=6)
    w = 1 / np.maximum(dist, 0.5)
    height = np.sum(pn[near][idx] * w, axis=1) / w.sum(axis=1)
    if head_faces is None or not len(head_faces):
        return height
    keep = near[head_faces].all(axis=1)
    if not keep.any():
        return height
    tri = np.stack([np.stack([pa, pb, pn], 1)[head_faces[keep][:, k]] for k in range(3)], 1)
    # 2D point-in-triangle in the ear plane, then the plane height at that point.
    p = np.c_[a, b][:, None, :]
    v0, v1, v2 = tri[None, :, 0, :2], tri[None, :, 1, :2], tri[None, :, 2, :2]
    d = (v1[..., 0] - v0[..., 0]) * (v2[..., 1] - v0[..., 1]) - (v2[..., 0] - v0[..., 0]) * (v1[..., 1] - v0[..., 1])
    d = np.where(np.abs(d) < 1e-9, np.nan, d)
    u = ((p[..., 0] - v0[..., 0]) * (v2[..., 1] - v0[..., 1]) - (v2[..., 0] - v0[..., 0]) * (p[..., 1] - v0[..., 1])) / d
    v = ((v1[..., 0] - v0[..., 0]) * (p[..., 1] - v0[..., 1]) - (p[..., 0] - v0[..., 0]) * (v1[..., 1] - v0[..., 1])) / d
    inside = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
    z = tri[None, :, 0, 2] + u * (tri[None, :, 1, 2] - tri[None, :, 0, 2]) + v * (tri[None, :, 2, 2] - tri[None, :, 0, 2])
    z = np.where(inside, z, -np.inf)
    hit = z.max(axis=1)  # the outermost surface under the point
    ok = np.isfinite(hit)
    height[ok] = hit[ok]
    return height


def _smooth(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _gauss(t):
    return np.exp(-t * t)


def _segment_distance(p, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def _polyline_distance(p, points, closed=False):
    pts = np.asarray(points, float)
    segs = list(zip(pts[:-1], pts[1:])) + ([(pts[-1], pts[0])] if closed else [])
    return np.min([_segment_distance(p, a, b) for a, b in segs], axis=0)


def _outline_radius(theta):
    """Distance from POLE to the outline along each direction (the outline is star-shaped)."""
    d = np.stack([np.cos(theta), np.sin(theta)], -1)
    a = OUTLINE - POLE
    b = np.roll(OUTLINE, -1, axis=0) - POLE
    e = b - a
    best = np.full(theta.shape, np.inf)
    for ai, ei in zip(a, e):
        det = d[..., 0] * (-ei[1]) - d[..., 1] * (-ei[0])
        ok = np.abs(det) > 1e-12
        safe = np.where(ok, det, 1.0)
        t = (ai[0] * (-ei[1]) - ai[1] * (-ei[0])) / safe
        u = (d[..., 0] * ai[1] - d[..., 1] * ai[0]) / safe
        hit = ok & (t > 0) & (u >= -1e-9) & (u <= 1 + 1e-9)
        best = np.where(hit, np.minimum(best, t), best)
    return best


def anatomy(x, y):
    """Relief of the lateral ear surface (units of ear length) and the concha bowl (0..1)."""
    p = np.stack([x, y], -1)
    edge = _polyline_distance(p, OUTLINE, closed=True)
    # Helix: a rolled rim from the helix root over the top and down the back, fading
    # into the lobule; the scapha is the groove inside it.
    helix = _smooth(y, 0.22, 0.32) * (1 - (1 - _smooth(y, 0.60, 0.70)) * (1 - _smooth(x, 0.13, 0.20)))
    relief = helix * (0.034 * _gauss((edge - 0.03) / 0.022) - 0.017 * _gauss((edge - 0.085) / 0.028))
    # Antihelix: a Y-shaped ridge from the antitragus up to the superior and inferior crura.
    anti = np.minimum(_polyline_distance(p, [(0.40, 0.29), (0.465, 0.45), (0.50, 0.62), (0.43, 0.86)]),
                      _polyline_distance(p, [(0.50, 0.62), (0.36, 0.70), (0.22, 0.735)]))
    relief += 0.026 * _gauss(anti / 0.032) * _smooth(y, 0.24, 0.32)
    relief -= 0.013 * _gauss(np.hypot(x - 0.37, y - 0.79) / 0.055)  # triangular fossa
    relief += 0.020 * _gauss(_segment_distance(p, (0.10, 0.70), (0.31, 0.575)) / 0.022)  # crus of helix
    relief += 0.036 * _gauss(np.hypot((x - 0.08) / 0.04, (y - 0.40) / 0.065))  # tragus
    relief += 0.022 * _gauss(np.hypot(x - 0.39, y - 0.275) / 0.045)  # antitragus
    lobule = 1 - _smooth(y, 0.12, 0.26)
    relief += 0.020 * lobule * _gauss(np.hypot((x - 0.27) / 0.16, (y - 0.10) / 0.10))
    cavum = _smooth(1 - np.hypot((x - 0.235) / 0.135, (y - 0.43) / 0.12), 0.0, 0.55)
    cymba = _smooth(1 - np.hypot((x - 0.33) / 0.125, (y - 0.64) / 0.06), 0.0, 0.6)
    return relief, np.maximum(cavum, 0.65 * cymba)


def _plane_xy(params, theta, s):
    """Ear-plane coordinates (units of ear length) of polar samples around the pole."""
    r = s * _outline_radius(theta)
    return POLE[0] + r * np.cos(theta), POLE[1] + r * np.sin(theta)


def _place(params, axes, head, x, y, height, head_faces):
    """3D points from ear-plane coordinates and a height above the head surface (mm)."""
    up, back, out = _frame_at(params, axes)
    length = params["length"]
    widen = params["width_ratio"] / 0.56
    a = (x - MID[0]) * length * widen
    b = (y - MID[1]) * length
    centre = params["centre"]
    base = _height_field(head, centre, up, back, out, a.ravel(), b.ravel(), head_faces).reshape(a.shape)
    return centre + a[..., None] * back + b[..., None] * up + (base + height)[..., None] * out


def _lift(params, x, y):
    """Stand-off of the ear plate: hinged at the front, open ~25-30 degrees at the back."""
    lift = params["protrusion"] * (0.12 + 0.88 * _smooth(x, 0.10, 0.60))
    return lift * (1 - 0.3 * (1 - _smooth(y, 0.0, 0.3)))  # the lobule hangs closer


def lateral_height(params, x, y):
    relief, bowl = anatomy(x, y)
    h = _lift(params, x, y) * (1 - bowl) + params["length"] * relief * (1 - 0.7 * bowl)
    # The concha floor meets the side of the head; elsewhere the ear stays off it.
    floor = 0.4 * (1 - bowl)
    return floor + np.logaddexp(0, (h - floor) / 0.3) * 0.3 + 0.3 * _smooth(bowl, 0.85, 1.0)


def lateral_points(params, axes, head, theta, s, head_faces=None):
    x, y = _plane_xy(params, theta, s)
    return _place(params, axes, head, x, y, lateral_height(params, x, y), head_faces)


def _attach_s(theta):
    # The front edge (tragus, helix root) joins the cheek almost at its rim.
    return 0.62 + 0.28 * _smooth(-np.cos(theta), 0.2, 0.8)


def ear_mesh(params, axes, head, start, uv_box, flip, head_faces=None):
    """Vertices, faces and UVs of one ear; face indices start at `start`.

    Rows run from the attachment ring (tucked into the head) up the back of the ear to
    the rim, then across the anatomical lateral surface to a single concha vertex.
    """
    theta = np.linspace(0, 2 * np.pi, ANGLES, endpoint=False)
    rim_h = lateral_height(params, *_plane_xy(params, theta, np.ones_like(theta)))
    attach = _attach_s(theta)
    rows, uv_r = [], []
    # Attachment ring, then the back of the ear towards the rim.
    xa, ya = _plane_xy(params, theta, attach)
    rows.append(_place(params, axes, head, xa, ya, np.full_like(theta, -SINK_MM), head_faces))
    uv_r.append(np.ones_like(theta))
    for frac, (pos, height) in zip(range(len(MEDIAL), 0, -1), MEDIAL[::-1]):
        s = 1 - pos * (1 - attach)
        x, y = _plane_xy(params, theta, s)
        rows.append(_place(params, axes, head, x, y, height * rim_h, head_faces))
        uv_r.append(np.full_like(theta, LATERAL_UV + (1 - LATERAL_UV) * frac / (len(MEDIAL) + 1)))
    for s in LATERAL_S:
        rows.append(lateral_points(params, axes, head, theta, np.full_like(theta, s), head_faces))
        uv_r.append(np.full_like(theta, LATERAL_UV * s))
    hub = lateral_points(params, axes, head, np.zeros(1), np.zeros(1), head_faces)
    k = len(rows)
    vertices = np.vstack([np.stack(rows, 1).reshape(-1, 3), hub])  # index i * k + row
    hub_i = len(vertices) - 1
    faces = []
    for i in range(ANGLES):
        j = (i + 1) % ANGLES
        for r in range(k - 1):
            p, q = i * k + r, j * k + r
            faces += [(p, q, p + 1), (q, q + 1, p + 1)]
        faces.append((i * k + k - 1, j * k + k - 1, hub_i))
    faces = np.asarray(faces)
    # Outward winding: the lateral surface faces along `out`.
    tri = vertices[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    lateral = (faces[:, 0] < hub_i) & (faces[:, 0] % k >= len(MEDIAL) + 3)
    if np.sum(normal[lateral] @ axes[3]) < 0:
        faces = faces[:, ::-1]
    u0, u1, v0, v1 = uv_box
    rr = np.r_[np.stack(uv_r, 1).ravel(), 0.0]
    tt = np.r_[np.repeat(theta, k), 0.0]
    uu = 0.5 + 0.5 * rr * np.cos(tt) * (-1 if flip else 1)
    vv = 0.5 + 0.5 * rr * np.sin(tt)
    return vertices, faces + start, np.stack([u0 + (u1 - u0) * uu, v0 + (v1 - v0) * vv], -1)


def _eye(vertices, side):
    """Eye centre (mean of the two corners) on one side."""
    return vertices[[33, 133]].mean(0) if side == "right" else vertices[[263, 362]].mean(0)


def prior_params(vertices, side):
    x, y, z, sides = _sides(vertices)
    e = float(np.clip(np.linalg.norm(vertices[33] - vertices[263]), 40.0, 200.0))
    out = sides[side][1]
    p = EAR_PRIOR
    lateral = vertices[234 if side == "right" else 454]
    centre = _eye(vertices, side) - p["back"] * e * z - p["centre_down"] * e * y
    centre = centre + ((lateral - centre) @ out) * out  # onto the side of the head
    return {"centre": centre, "length": p["length"] * e, "width_ratio": p["width_ratio"],
            "protrusion": p["protrusion"] * e, "tilt_deg": p["tilt_deg"]}, e


def _coverage(params, vertices, side, cameras, label_lookups):
    """Label fractions in the ear region over the photos that face it (None if none does)."""
    out = _sides(vertices)[3][side][1]
    centre = params["centre"] + 0.5 * params["protrusion"] * out
    ring = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    x, y, z, _ = _sides(vertices)
    r = 0.3 * params["length"]
    disk = centre + r * (np.cos(ring)[:, None] * z + np.sin(ring)[:, None] * y)
    disk = np.vstack([centre, disk, centre + 0.5 * (disk - centre)])
    counts = np.zeros(6)
    for cam, lookup in zip(cameras, label_lookups):
        facing = float(cam.visibility(centre[None], out[None])[0])
        if facing < 0.3:
            continue
        xy, depth = cam.project(disk)
        if (depth <= 1).any():
            continue
        lab = lookup(xy)
        counts += np.bincount(lab[lab >= 0], minlength=6)[:6] * facing
    if counts.sum() == 0:
        return None
    return counts / counts.sum()


def fit_ears(vertices, cameras, observations, classify):
    """Per side: ear parameters (absent where covered) and how that was decided."""
    photos = [(c, o) for c, o in zip(cameras, observations) if getattr(o, "source", "photo") == "photo"]
    lookups = [_label_lookup(o, classify) for _, o in photos]
    params, how, fractions = {}, {}, {}
    for side in ("right", "left"):
        prior, _ = prior_params(vertices, side)
        share = _coverage(prior, vertices, side, [c for c, _ in photos], lookups)
        if share is None:
            params[side], how[side] = prior, "unseen"
            continue
        fractions[side] = {"skin": round(float(share[2] + share[3]), 3), "hair": round(float(share[1]), 3),
                           "cover": round(float(share[4] + share[5]), 3)}
        # A scarf (clothes/accessory label) or a full curtain of hair hides the ear.
        if share[4] + share[5] > 0.45 or share[1] > 0.9:
            how[side] = "covered"
        else:
            params[side], how[side] = prior, "visible"
    return params, {"ears": how, "labels": fractions,
                    "length_mm": {s: round(float(p["length"]), 1) for s, p in params.items()}}, lookups, photos


def ear_texture(atlas, params, axes, head, side, cameras, observations, classify_masks, uv_box, flip,
                head_faces=None, head_tone=None):
    """Bake each ear's UV square from the photos that see it; unseen texels take nearby skin.

    Inside LATERAL_UV of the disc is the outer ear (photographed). The annulus outside it
    is the back of the ear down to the attachment: shaded ear skin at the rim that turns
    into the head's own skin colour at the attachment, so ear and head meet seamlessly.
    Returns (seen fraction, tone gain applied to the outer ear).
    """
    import cv2

    size = atlas.shape[0]
    u0, u1, v0, v1 = uv_box
    c0, c1 = int(u0 * (size - 1)), int(u1 * (size - 1))
    r0, r1 = int((1 - v1) * (size - 1)), int((1 - v0) * (size - 1))
    cols, rows = c1 - c0 + 1, r1 - r0 + 1
    U, V = np.meshgrid(np.linspace(0, 1, cols), np.linspace(1, 0, rows))
    du, dv = (U - 0.5) * 2 * (-1 if flip else 1), (V - 0.5) * 2
    rad = np.hypot(du, dv).ravel()
    theta = np.arctan2(dv, du).ravel()
    outer = rad <= LATERAL_UV
    r_lat = np.clip(rad / LATERAL_UV, 0, 1)
    pts = lateral_points(params, axes, head, theta[outer], r_lat[outer], head_faces)
    bowl = anatomy(*_plane_xy(params, theta[outer], r_lat[outer]))[1]
    out = axes[3]
    colour = np.zeros((len(pts), 3))
    weight = np.zeros(len(pts))
    samples = []
    for cam, obs, labels in zip(cameras, observations, classify_masks):
        if labels is None:
            continue
        facing = np.clip(cam.visibility(pts, np.tile(out, (len(pts), 1))), 0, 1)
        xy, depth = cam.project(pts)
        h, w = obs.rgb.shape[:2]
        ok = (facing > 0.35) & (depth > 1) & (xy[:, 0] >= 0) & (xy[:, 0] < w - 1) & (xy[:, 1] >= 0) & (xy[:, 1] < h - 1)
        if not ok.any():
            continue
        px = np.rint(xy[ok]).astype(int)
        lab = labels(px)
        good = np.isin(lab, SKIN)
        idx = np.flatnonzero(ok)[good]
        if not len(idx):
            continue
        rgb = obs.rgb[px[good, 1], px[good, 0]].astype(float)
        wgt = facing[idx] ** 2
        colour[idx] += wgt[:, None] * rgb
        weight[idx] += wgt
        samples.append(rgb)
    seen = weight > 0
    if samples:
        fill = np.median(np.vstack(samples), axis=0)
    elif head_tone is not None:
        fill = np.asarray(head_tone, float)
    else:
        # Cheek skin of the face atlas: the ear shares the person's skin tone.
        fill = np.median(atlas[int(0.45 * size) : int(0.55 * size), int(0.12 * size) : int(0.2 * size)].reshape(-1, 3), axis=0)
    colour[seen] /= weight[seen, None]
    colour[~seen] = fill
    gain = None
    if head_tone is not None and seen.sum() >= 8:
        # Photos and the face atlas are exposed differently: bring the ear to the head.
        gain = np.clip((np.asarray(head_tone) + 1) / (np.median(colour[seen], axis=0) + 1), 0.8, 1.25)
        colour *= gain
    # A little ambient occlusion in the concha and under the helix rim reads as an ear.
    rl = r_lat[outer]
    shade = 1 - 0.25 * bowl - 0.10 * np.exp(-((rl - 0.93) / 0.05) ** 2)
    colour[~seen] *= shade[~seen, None]
    image = np.zeros((rows * cols, 3))
    image[outer] = colour
    hole = np.zeros(rows * cols, bool)
    hole[np.flatnonzero(outer)[~seen]] = True
    image = image.reshape(rows, cols, 3).clip(0, 255).astype(np.uint8)
    if hole.any() and seen.any():
        image = cv2.inpaint(image, hole.reshape(rows, cols).astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
    # Back of the ear and the attachment: rim skin in its own shadow, fading into the
    # head skin at the attachment ring (outer edge of the disc and beyond).
    flat = image.reshape(-1, 3).astype(float)
    back = ~outer
    rim_u = 0.5 + 0.5 * 0.96 * LATERAL_UV * np.cos(theta[back]) * (-1 if flip else 1)
    rim_v = 0.5 + 0.5 * 0.96 * LATERAL_UV * np.sin(theta[back])
    rim_px = np.rint(np.c_[(1 - rim_v) * (rows - 1), rim_u * (cols - 1)]).astype(int)
    rim = image[rim_px[:, 0], rim_px[:, 1]].astype(float) * 0.84
    tone = np.asarray(head_tone if head_tone is not None else fill, float)
    t = np.clip((rad[back] - LATERAL_UV) / (1 - LATERAL_UV), 0, 1)
    t = t * t * (3 - 2 * t)
    flat[back] = rim * (1 - t[:, None]) + tone * t[:, None]
    image = flat.reshape(rows, cols, 3).clip(0, 255).astype(np.uint8)
    atlas[r0 : r1 + 1, c0 : c1 + 1] = image
    return float(seen.mean()), (None if gain is None else np.round(gain, 3).tolist())


def add_ears(vertices, faces, uv, confidence, atlas, cameras, observations, classify, head_count):
    """Append both ears after the existing mesh; returns the grown arrays and a summary."""
    x, y, z, sides = _sides(vertices)
    params, info, lookups, photos = fit_ears(vertices, cameras, observations, classify)
    head = vertices[:head_count]
    head_faces = faces[faces.max(axis=1) < head_count]
    start = len(vertices)
    for side in ("right", "left"):
        if side not in params:
            continue
        axes = (x, y, z, sides[side][1])
        flip = side == "left"
        head_tone = None
        if atlas is not None:
            from .neck import atlas_colour

            # Head skin in front of and below the ear (cheek side; above and behind
            # the ear there is often hair), sampled across the head triangles.
            mid = head[head_faces].mean(axis=1) - params[side]["centre"]
            near = (np.linalg.norm(mid, axis=1) < 40) & (mid @ z > 0) & (mid @ y < 0.15 * params[side]["length"])
            if near.sum() >= 2:
                bary = np.array([[a, b, 1 - a - b] for a in np.linspace(0.1, 0.8, 4)
                                 for b in np.linspace(0.1, 0.8, 4) if a + b <= 0.9])
                head_uv = np.einsum("kj,njc->nkc", bary, uv[head_faces[near]]).reshape(-1, 2)
                head_tone = np.median(atlas_colour(atlas, head_uv), axis=0)
        nv, nf, nuv = ear_mesh(params[side], axes, head, len(vertices), EAR_UV[side], flip, head_faces)
        vertices = np.vstack([vertices, nv])
        faces = np.vstack([faces, nf])
        uv = np.vstack([uv, nuv])
        confidence = np.r_[confidence, np.zeros(len(nv))]
        if atlas is not None:
            seen, gain = ear_texture(
                atlas, params[side], axes, head, side, [c for c, _ in photos], [o for _, o in photos],
                lookups, EAR_UV[side], flip, head_faces, head_tone)
            info.setdefault("texture_seen_fraction", {})[side] = seen
            info.setdefault("tone_gain", {})[side] = gain
    info["vertex_start"] = start
    return vertices, faces, uv, confidence, info


def _label_lookup(obs, classify):
    """Lazy whole-image label lookup for one photo (segmented once, on first use)."""
    cache = {}

    def lookup(px):
        if "labels" not in cache:
            h, w = obs.rgb.shape[:2]
            ratio = min(1.0, 768 / max(h, w))
            import cv2

            small = cv2.resize(obs.rgb, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
            cache["labels"], cache["ratio"] = classify(np.ascontiguousarray(small)), ratio
        lab, ratio = cache["labels"], cache["ratio"]
        q = np.rint(np.asarray(px) * ratio).astype(int)
        inside = (q[:, 0] >= 0) & (q[:, 0] < lab.shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < lab.shape[0])
        out = np.full(len(q), -1)
        out[inside] = lab[q[inside, 1], q[inside, 0]]
        return out

    return lookup
