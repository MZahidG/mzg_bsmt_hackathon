"""Neck below the head, sized from the body-skin silhouette in each photo.

The tube is a separate mesh component appended after the head, so geodesic tool
fields never reach it. Its top rim sits inside the head; the visible part runs
from under the jaw to the base of the neck.

Front views measure the width, 90 degree profiles the front/back outline. Rows
where hair, the jaw or clothing hide an edge do not constrain it, and rings with
no measurement keep the head-proportional prior.
"""

import cv2
import numpy as np
from scipy.optimize import least_squares

# Free texels above the face atlas (u, v ranges; v grows upward).
NECK_UV = (0.012, 0.80, 0.89, 0.994)
RINGS = 14
SEGMENTS = 48
BACKGROUND, HAIR, BODY_SKIN, FACE_SKIN, CLOTHES = 0, 1, 2, 3, 4


def prior(vertices):
    """Head-proportional neck: per-ring height, centre and half axes (mm)."""
    from .surface import _skull

    side = (vertices[234] + vertices[454]) / 2
    # Outer-canthal width: the same unit as the skull prior (adult mean ~90 mm).
    unit = float(np.clip(np.linalg.norm(vertices[33] - vertices[263]), 40.0, 200.0))
    height = np.linalg.norm(vertices[10] - vertices[152])
    chin = vertices[152]
    top, bottom = side[1], chin[1] - 0.52 * height
    y = np.linspace(top, bottom, RINGS)
    centre, radius = _skull(vertices)
    occiput = centre[2] - radius(np.array([0.0, 0.0, -1.0]))
    # Mean of the team capture set (width ~1.18, depth ~1.16 outer-canthal widths);
    # the earlier 0.58/0.62 prior pinned several fits against their bounds.
    a, b = 0.59 * unit, 0.58 * unit
    cx = np.full(RINGS, (vertices[1, 0] + vertices[152, 0] + side[0]) / 3)
    # The back of the neck starts a few centimetres in front of the occiput.
    cz = np.full(RINGS, occiput + 0.3 * unit + b)
    return {"y": y, "cx": cx, "cz": cz, "a": np.full(RINGS, a), "b": np.full(RINGS, b), "width": unit}


def _smooth(x, lo, hi):
    t = np.clip((np.asarray(x, float) - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


# Section along the neck (t = 0 top ring inside the head, 1 the base): it widens up
# towards the mastoids and nape, so it leaves the head in a soft fillet rather than a
# crease, is narrowest at mid-neck and flares into the trapezius at the base.
def section_scale(t):
    width = 1 + 0.18 * (1 - _smooth(t, 0.05, 0.55)) + 0.30 * _smooth(t, 0.62, 1.0)
    depth = 1 + 0.10 * (1 - _smooth(t, 0.05, 0.50)) + 0.12 * _smooth(t, 0.70, 1.0)
    return width, depth


def ring_points(y, cx, cz, a, b, count=SEGMENTS):
    # Angle 0 is the back of the neck: the UV seam stays out of view.
    t = np.linspace(0, 2 * np.pi, count + 1)
    # Egg-shaped section: fuller at the back (trapezius), slimmer at the throat.
    half = a * (1 + 0.07 * np.cos(t))
    return np.stack([cx + half * np.sin(t), np.full_like(t, y), cz - b * np.cos(t)], axis=1)


def segment_necks(observations, classify):
    """Body-skin label crops below each face; None where no neck is visible."""
    masks = []
    for obs in observations:
        h, w = obs.rgb.shape[:2]
        if len(obs.landmarks) >= 468:
            xy = obs.landmarks[:468, :2] * [w, h]
            lo, hi = xy.min(0), xy.max(0)
        elif "profile" in obs.metrics:
            bounds = np.asarray(obs.metrics["profile"]["bounds"]) * [w, h, w, h]
            lo, hi = bounds[:2], bounds[:2] + bounds[2:]
        else:
            masks.append(None)
            continue
        span = hi - lo
        side = 0.8 if len(obs.landmarks) >= 468 else 1.6  # the neck sits behind a profile's face box
        x0, y0 = np.maximum(0, np.floor([lo[0] - side * span[0], lo[1] + 0.3 * span[1]])).astype(int)
        x1, y1 = np.minimum([w, h], np.ceil([hi[0] + side * span[0], hi[1] + 1.0 * span[1]])).astype(int)
        if x1 - x0 < 16 or y1 - y0 < 16:
            masks.append(None)
            continue
        ratio = min(1, 576 / max(x1 - x0, y1 - y0))
        import cv2

        crop = cv2.resize(obs.rgb[y0:y1, x0:x1], None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        labels = classify(crop)
        if (labels == BODY_SKIN).sum() < 0.02 * labels.size:
            masks.append(None)
            continue
        # Texture may come from neck skin, a beard running down the throat or the short
        # hair of the nape, but never from within a few pixels of the collar or the
        # background: the label edge there is where the photo mixes shirt and skin.
        usable = np.isin(labels, (HAIR, BODY_SKIN, FACE_SKIN)).astype(np.uint8)
        k = max(3, int(round(0.018 * max(labels.shape))) | 1)
        usable = cv2.erode(usable, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
        masks.append({"labels": labels, "offset": np.array([x0, y0]), "ratio": ratio, "usable": usable})
    return masks


def _label_at(mask, xy, key="labels"):
    p = np.rint((np.asarray(xy) - mask["offset"]) * mask["ratio"]).astype(int)
    hh, ww = mask[key].shape
    inside = (p[..., 0] >= 0) & (p[..., 0] < ww) & (p[..., 1] >= 0) & (p[..., 1] < hh)
    out = np.full(p.shape[:-1], -1)
    out[inside] = mask[key][p[inside][:, 1], p[inside][:, 0]]
    return out


def _head_occlusion(cam, head, image_shape):
    """Depth buffer of the head below the eyes as seen by one camera (None without a head)."""
    if head is None:
        return None
    from texture.atlas import source_depth_buffer

    vertices, faces = head
    eye = vertices[[33, 263], 1].mean()
    low = faces[(vertices[faces, 1] < eye).any(axis=1)]
    xy, depth = cam.project(vertices)
    if (depth[np.unique(low)] <= 1).any():
        return None
    return source_depth_buffer(xy, depth, low, image_shape)


def _edges(mask, row_px, centre_px, expected_px):
    """Body-skin run through the expected neck centre on one image row, as (left, right) or NaN."""
    labels = mask["labels"]
    r = int(round((row_px - mask["offset"][1]) * mask["ratio"]))
    if not 0 <= r < len(labels):
        return np.nan, np.nan
    line = labels[r]
    c = int(round((centre_px - mask["offset"][0]) * mask["ratio"]))
    skin = np.flatnonzero(line == BODY_SKIN)
    if not len(skin):
        return np.nan, np.nan
    # Runs of body skin; take the one nearest the predicted centre.
    breaks = np.flatnonzero(np.diff(skin) > 2)
    starts, ends = np.r_[skin[0], skin[breaks + 1]], np.r_[skin[breaks], skin[-1]]
    gap = np.maximum(0, np.maximum(starts - c, c - ends))
    k = int(np.argmin(gap))
    if gap[k] > 0.25 * expected_px * mask["ratio"]:
        return np.nan, np.nan
    s, e = starts[k], ends[k]
    span = (e - s) / mask["ratio"]
    if not 0.45 * expected_px < span < 1.7 * expected_px:
        return np.nan, np.nan
    # An edge next to hair, the face or the image border is occluded, not the neck outline.
    step = max(2, int(0.02 * len(line)))
    ok_left = s - step >= 0 and line[s - step] in (BACKGROUND, CLOTHES)
    ok_right = e + step < len(line) and line[e + step] in (BACKGROUND, CLOTHES)
    left = s / mask["ratio"] + mask["offset"][0] if ok_left else np.nan
    right = e / mask["ratio"] + mask["offset"][0] if ok_right else np.nan
    return left, right


def _rings(p, q):
    """Per-ring (cx, cz, a, b) for one tube: constant section, axis leaning forward with depth."""
    cx, cz, a, b, lean = q
    drop = p["y"][0] - p["y"]
    wa, wb = section_scale(np.linspace(0, 1, RINGS))
    return np.stack([np.full(RINGS, cx), cz + lean * drop, a * wa, b * wb], 1)


def fit_neck(vertices, cameras, masks):
    """Fit one smooth tube to every neck edge seen in the photos (robust to collars and hair)."""
    p = prior(vertices)
    width = p["width"]
    q0 = np.array([p["cx"][0], p["cz"][0], p["a"][0], p["b"][0], -0.15])
    targets = []
    chin = vertices[152, 1]
    for i in range(RINGS):
        ring = _rings(p, q0)[i]
        # Mid-neck only: above, the jaw hides it; below, the trapezius and collar flare out.
        if not chin - 0.75 * width < p["y"][i] < chin - 0.15 * width:
            continue
        for cam, mask in zip(cameras, masks):
            if mask is None:
                continue
            xy, depth = cam.project(ring_points(p["y"][i], *ring))
            if (depth <= 1).any():
                continue
            left, right = _edges(mask, np.median(xy[:, 1]), np.mean(xy[[0, SEGMENTS // 2], 0]), np.ptp(xy[:, 0]))
            mm = np.ptp(xy[:, 0]) / (2 * max(ring[2], ring[3]))  # pixels per mm at this ring
            predicted = (xy[:, 0].min(), xy[:, 0].max())
            for side, edge in ((0, left), (1, right)):
                # An edge far from any plausible neck is hair, a shoulder or a collar.
                if np.isfinite(edge) and abs(edge - predicted[side]) < 0.3 * width * mm:
                    targets.append((i, cam, side, edge, mm))
    shape = {k: v for k, v in zip(("cx", "cz", "a", "b"), _rings(p, q0).T)}
    info = {"edge_samples": len(targets), "rings": RINGS, "measured_rings": len({t[0] for t in targets})}
    if len(targets) >= 3:

        def residual(q):
            rings = _rings(p, q)
            out = []
            for i, cam, side, edge, mm in targets:
                xy, _ = cam.project(ring_points(p["y"][i], *rings[i], count=96))
                out.append(((xy[:, 0].max() if side else xy[:, 0].min()) - edge) / mm)
            # A gentle pull to the head-proportional prior keeps unobserved directions anatomical.
            out.extend(0.2 * (q[:4] - q0[:4]))
            out.append(20.0 * (q[4] - q0[4]))
            return out

        lo = q0 - [0.08 * width, 0.15 * width, 0.12 * width, 0.09 * width, 0.12]
        hi = q0 + [0.08 * width, 0.15 * width, 0.12 * width, 0.09 * width, 0.12]
        result = least_squares(residual, q0, bounds=(lo, hi), loss="soft_l1", f_scale=3.0)
        shape = {k: v for k, v in zip(("cx", "cz", "a", "b"), _rings(p, result.x).T)}
        info["edge_median_abs_mm"] = float(np.median(np.abs(result.fun[: len(targets)])))
    info.update(
        width_mm=float(2 * shape["a"].min()),
        depth_mm=float(2 * shape["b"].min()),
        length_below_chin_mm=float(vertices[152, 1] - p["y"][-1]),
    )
    return {"y": p["y"], **shape}, info


def neck_mesh(shape, start):
    """Vertices, faces and UVs of the tube; face indices start at `start`."""
    rings = [ring_points(shape["y"][i], shape["cx"][i], shape["cz"][i], shape["a"][i], shape["b"][i])
             for i in range(RINGS)]
    vertices = np.vstack(rings)
    n = SEGMENTS + 1
    u0, u1, v0, v1 = NECK_UV
    u = np.tile(np.linspace(u0, u1, n), RINGS)
    v = np.repeat(np.linspace(v1, v0, RINGS), n)
    faces = []
    for i in range(RINGS - 1):
        a = start + i * n + np.arange(SEGMENTS)
        b = a + n
        faces += [np.stack([a, a + 1, b], 1), np.stack([a + 1, b + 1, b], 1)]
    faces = np.vstack(faces)
    # Outward winding: the normal of a side triangle points away from the axis.
    tri = vertices[faces[0] - start]
    normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    axis = np.array([shape["cx"][0], tri[0][1], shape["cz"][0]])
    if normal @ (tri.mean(0) - axis) < 0:
        faces = faces[:, ::-1]
    # Close the base with a flat cut (a bust section) instead of an open tube.
    last = RINGS - 1
    hub = start + len(vertices)
    ring = start + last * n + np.arange(SEGMENTS)
    cap = np.stack([ring, np.full(SEGMENTS, hub), ring + 1], 1)
    tri = np.vstack([vertices, [[shape["cx"][last], shape["y"][last], shape["cz"][last]]]])[cap[0] - start]
    if np.cross(tri[1] - tri[0], tri[2] - tri[0])[1] > 0:  # the cut faces down
        cap = cap[:, ::-1]
    vertices = np.vstack([vertices, [[shape["cx"][last], shape["y"][last], shape["cz"][last]]]])
    uv = np.r_[np.c_[u, v], [[(u0 + u1) / 2, v0]]]
    return vertices, np.vstack([faces, cap]), uv


def neck_texture(atlas, shape, cameras, observations, masks, detail=None, head=None, head_uv=None):
    """Bake visible neck skin into its UV strip; unseen texels take the observed skin colour.

    `head` (vertices, faces) hides neck texels behind the jaw and chin in each photo;
    with `head_uv` the unseen texels just below where the neck leaves the head take
    the head's own colour there (beard, nape hair) and fade into the neck skin.
    """
    import cv2

    size = atlas.shape[0]
    u0, u1, v0, v1 = NECK_UV
    c0, c1 = int(u0 * (size - 1)), int(u1 * (size - 1))
    r0, r1 = int((1 - v1) * (size - 1)), int((1 - v0) * (size - 1))
    cols, rows = c1 - c0 + 1, r1 - r0 + 1
    t = np.linspace(0, 2 * np.pi, cols)
    s = np.linspace(0, 1, rows)  # 0 = top ring
    ring = s * (RINGS - 1)
    params = {k: np.interp(ring, np.arange(RINGS), shape[k]) for k in ("y", "cx", "cz", "a", "b")}
    T, S = np.meshgrid(t, np.arange(rows))
    cx, cz, a, b, y = (params[k][S] for k in ("cx", "cz", "a", "b", "y"))
    half = a * (1 + 0.07 * np.cos(T))
    points = np.stack([cx + half * np.sin(T), y, cz - b * np.cos(T)], -1).reshape(-1, 3)
    normal = np.stack([b * np.sin(T), np.zeros_like(T), -half * np.cos(T)], -1).reshape(-1, 3)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    colour = np.zeros((len(points), 3))
    weight = np.zeros(len(points))
    samples = []
    for cam, obs, mask in zip(cameras, observations, masks):
        if mask is None:
            continue
        facing = np.clip(cam.visibility(points, normal), 0, 1)
        xy, depth = cam.project(points)
        h, w = obs.rgb.shape[:2]
        ok = (facing > 0.25) & (depth > 1) & (xy[:, 0] >= 0) & (xy[:, 0] < w - 1) & (xy[:, 1] >= 0) & (xy[:, 1] < h - 1)
        ok &= _label_at(mask, xy, "usable") == 1
        occluder = _head_occlusion(cam, head, obs.rgb.shape) if ok.any() else None
        if occluder is not None:
            buffer, scale = occluder
            q = np.rint(xy[ok] * scale).astype(int)
            q[:, 0] = q[:, 0].clip(0, buffer.shape[1] - 1)
            q[:, 1] = q[:, 1].clip(0, buffer.shape[0] - 1)
            hidden = depth[ok] > buffer[q[:, 1], q[:, 0]] + 3.0
            ok[np.flatnonzero(ok)[hidden]] = False
        if not ok.any():
            continue
        px = np.rint(xy[ok]).astype(int)
        rgb = obs.rgb[px[:, 1], px[:, 0]].astype(float)
        wgt = facing[ok] ** 2
        colour[ok] += wgt[:, None] * rgb
        weight[ok] += wgt
        samples.append(rgb)
    if samples:
        fill = np.median(np.vstack(samples), axis=0)
    else:
        # Below-chin skin of the face atlas stands in when no photo shows the neck.
        fill = np.median(atlas[int(0.86 * size) : int(0.9 * size), int(0.3 * size) : int(0.45 * size)].reshape(-1, 3), axis=0)
    seen = weight > 0
    colour[seen] /= weight[seen, None]
    colour[~seen] = fill
    image = colour.reshape(rows, cols, 3).clip(0, 255).astype(np.uint8)
    hole = (~seen).reshape(rows, cols).astype(np.uint8)
    if hole.any() and seen.any():
        image = cv2.inpaint(image, hole * 255, 5, cv2.INPAINT_TELEA)
    image = image.astype(np.float32)
    # Unseen skin: the observed colour field, smoothed (no smeared streaks), plus the
    # person's own skin micro-texture so the neck never reads as flat plastic.
    # The strip wraps around the neck: pad it with its own other end so blurs and the
    # inpainting see across the seam at the back, then cut the pad off again.
    pad = cols // 8
    wrap = lambda a: np.concatenate([a[:, -pad:], a, a[:, :pad]], axis=1)  # noqa: E731
    low = cv2.GaussianBlur(wrap(image), (0, 0), sigmaX=max(4.0, cols / 30), sigmaY=max(4.0, rows / 10))[:, pad:-pad]
    seen_img = (~hole.astype(bool)).astype(np.uint8)
    feather = np.clip(cv2.distanceTransform(wrap(seen_img), cv2.DIST_L2, 5)[:, pad:-pad] / 14.0, 0, 1)
    image = feather[..., None] * image + (1 - feather[..., None]) * low
    if head is not None and head_uv is not None:
        image = _head_fade(image, atlas, points.reshape(rows, cols, 3), head, head_uv, feather, float(np.ptp(shape["y"])))
    # Both ends of the strip meet at the back of the neck: blend them into each other.
    m = max(4, cols // 40)
    ramp = np.linspace(0, 1, 2 * m)[None, :, None]
    joined = np.concatenate([image[:, -m:], image[:, :m]], axis=1)
    mean = 0.5 * (joined[:, :1] + joined[:, -1:])
    blend = joined * (1 - np.sin(np.pi * ramp)) + mean * np.sin(np.pi * ramp)
    image[:, -m:], image[:, :m] = blend[:, :m], blend[:, m:]
    if detail is not None:
        circumference = float(np.mean(np.pi * (3 * (params["a"] + params["b"]) - np.sqrt(
            (3 * params["a"] + params["b"]) * (params["a"] + 3 * params["b"])))))
        length = float(np.ptp(shape["y"]))
        grain = skin_grain(detail["patch"], detail["px_per_mm"], cols / circumference, rows / length, (rows, cols))
        image *= 1 + (1 - 0.5 * feather[..., None]) * grain
    atlas[r0 : r1 + 1, c0 : c1 + 1] = np.rint(image).clip(0, 255).astype(np.uint8)
    return float(seen.mean())


def _head_fade(image, atlas, points, head, head_uv, feather, length, fade_mm=22.0):
    """Unseen neck texels just below the head take the head colour there, fading out.

    Without it the cranium's hair or beard stops in a hard line where the neck tube
    leaves the head (the nape, under the jaw); with it the hairline and the beard
    taper into the neck like the photographed fade.
    """
    from scipy.spatial import cKDTree

    from .surface import normals

    vertices, faces = head
    vn = normals(vertices, faces)
    rows, cols = points.shape[:2]
    dist, idx = cKDTree(vertices).query(points.reshape(-1, 3))
    outside = np.einsum("ij,ij->i", points.reshape(-1, 3) - vertices[idx], vn[idx]) > 0
    outside = outside.reshape(rows, cols)
    # First row (from the top) where the neck is outside the head, per column.
    first = np.where(outside.any(axis=0), outside.argmax(axis=0), rows - 1)
    row_mm = length / max(rows - 1, 1)
    r = np.arange(rows)[:, None]
    below = (r - first[None, :]) * row_mm
    start = idx.reshape(rows, cols)[first, np.arange(cols)]
    colour = atlas_colour(atlas, head_uv[start]).astype(np.float32)
    weight = np.where(below >= 0, 1 - _smooth(below, 0.0, fade_mm), 1.0)
    # Photographed texels too get a short blend right at the join, so the crease where
    # the tube meets the head never shows as a colour step.
    join = np.where(below >= 0, 1 - _smooth(below, 0.0, 0.35 * fade_mm), 1.0)
    weight = np.maximum(weight * (1 - feather), 0.6 * join)[..., None]
    return image * (1 - weight) + colour[None, :, :] * weight


def skin_detail(atlas, uv, faces, vertices, centres=(205, 425), half_mm=9.0):
    """High-pass skin texture (relative, mean 0) from the person's cheeks in the face atlas."""
    import cv2

    size = atlas.shape[0]
    near = np.isin(faces, centres).any(axis=1)
    tri = faces[near]
    if not len(tri):
        return None
    uv_len = np.linalg.norm(uv[tri] - np.roll(uv[tri], 1, axis=1), axis=2) * size
    mm_len = np.linalg.norm(vertices[tri] - np.roll(vertices[tri], 1, axis=1), axis=2)
    px_per_mm = float(np.median(uv_len / np.maximum(mm_len, 1e-6)))
    half = int(max(8, half_mm * px_per_mm))
    patches = []
    for c in centres:
        col, row = int(uv[c, 0] * (size - 1)), int((1 - uv[c, 1]) * (size - 1))
        if half <= row < size - half and half <= col < size - half:
            patch = atlas[row - half : row + half, col - half : col + half].astype(np.float32)
            lum = patch.mean(axis=2, keepdims=True)
            base = cv2.GaussianBlur(lum, (0, 0), max(1.5, 1.2 * px_per_mm))[..., None] if lum.ndim == 3 else None
            rel = (lum / np.maximum(base if base is not None else lum, 1.0)) - 1.0
            patches.append(np.clip(rel[..., 0], -0.12, 0.12))
    if not patches:
        return None
    return {"patch": np.mean(patches, axis=0), "px_per_mm": px_per_mm}


def skin_grain(patch, src_px_per_mm, dst_px_per_mm_x, dst_px_per_mm_y, out_shape, strength=0.8):
    """Tile a relative skin patch at the destination texel scale (mirrored, so it has no seams)."""
    import cv2

    fx, fy = dst_px_per_mm_x / src_px_per_mm, dst_px_per_mm_y / src_px_per_mm
    small = cv2.resize(patch, None, fx=max(fx, 0.05), fy=max(fy, 0.05), interpolation=cv2.INTER_AREA)
    tile = np.block([[small, small[:, ::-1]], [small[::-1], small[::-1, ::-1]]])
    reps = (int(np.ceil(out_shape[0] / tile.shape[0])) + 1, int(np.ceil(out_shape[1] / tile.shape[1])) + 1)
    grain = np.tile(tile, reps)[: out_shape[0], : out_shape[1]]
    return (strength * grain)[..., None].astype(np.float32)


def shape_submental(vertices, face_count, ring_size):
    """Slope the skin under the jaw down towards the throat (no bottom photo needed).

    The completed cranium closes the head under the jaw with a level shelf, so the neck
    met the chin at chin height. Real anatomy drops ~1.5 cm from the chin back to the
    throat (cervicomental angle ~110-120 degrees). Only cranium vertices under the jaw
    move, fading out towards the jaw line so the face/cranium seam stays closed.
    """
    from scipy.spatial import cKDTree

    v = vertices.copy()
    e = float(np.clip(np.linalg.norm(v[33] - v[263]), 40.0, 200.0))
    chin = v[152]
    start = face_count + ring_size
    rel = v[start:] - chin
    back = -rel[:, 2]
    half = 0.5 * abs(v[172, 0] - v[397, 0])
    lateral = 1 - _smooth(np.abs(v[start:, 0] - chin[0]), 0.55 * half, 1.0 * half)
    along = _smooth(back, 0.0, 0.55 * e) * (1 - _smooth(back, 0.95 * e, 1.35 * e))
    under = 1 - _smooth(rel[:, 1], 5.0, 25.0)  # only the underside of the head
    seam = cKDTree(v[face_count:start]).query(v[start:])[0]
    away = _smooth(seam, 3.0, 20.0)
    drop = 0.16 * e * along * lateral * under * away
    v[start:, 1] -= drop
    return v, float(drop.max())


def atlas_colour(atlas, uv):
    """Atlas RGB at UV coordinates (v grows upward)."""
    size = atlas.shape[0]
    col = np.rint(np.clip(uv[:, 0], 0, 1) * (size - 1)).astype(int)
    row = np.rint((1 - np.clip(uv[:, 1], 0, 1)) * (size - 1)).astype(int)
    return atlas[row, col].astype(float)


def match_tone(atlas, box, part_rgb, head_rgb, limits=(0.8, 1.25), strength=1.0):
    """Scale one UV box so its colour next to the head matches the head skin there.

    Photos and the face atlas are exposed differently; without this the join between
    the head and an appended part (neck, ear) shows as a colour step.
    """
    if len(part_rgb) < 8 or len(head_rgb) < 8:
        return None
    gain = np.clip(((np.median(head_rgb, 0) + 1) / (np.median(part_rgb, 0) + 1)) ** strength, *limits)
    size = atlas.shape[0]
    u0, u1, v0, v1 = box
    c0, c1 = int(u0 * (size - 1)), int(u1 * (size - 1))
    r0, r1 = int((1 - v1) * (size - 1)), int((1 - v0) * (size - 1))
    patch = atlas[r0 : r1 + 1, c0 : c1 + 1].astype(float) * gain
    atlas[r0 : r1 + 1, c0 : c1 + 1] = np.rint(patch).clip(0, 255).astype(atlas.dtype)
    return np.round(gain, 3).tolist()


def add_neck(vertices, faces, uv, confidence, atlas, cameras, observations, classify):
    masks = segment_necks(observations, classify)
    shape, info = fit_neck(vertices, cameras, masks)
    nv, nf, nuv = neck_mesh(shape, len(vertices))
    detail = skin_detail(atlas, uv, faces, vertices) if atlas is not None else None
    info["texture_seen_fraction"] = neck_texture(atlas, shape, cameras, observations, masks, detail,
                                                 head=(vertices, faces), head_uv=uv)
    info["skin_detail"] = detail is not None
    if atlas is not None:
        from scipy.spatial import cKDTree

        # Head skin next to where the neck leaves the head (under the jaw and at the
        # nape) against the neck texels right there.
        dist, idx = cKDTree(nv).query(vertices, distance_upper_bound=12.0)
        near = np.isfinite(dist) & (vertices[:, 1] < vertices[152, 1] + 40)
        if near.sum() >= 8:
            info["tone_gain"] = match_tone(atlas, NECK_UV, atlas_colour(atlas, nuv[idx[near]]),
                                           atlas_colour(atlas, uv[near]), strength=0.5)
    info["vertex_start"] = len(vertices)
    return (
        np.vstack([vertices, nv]),
        np.vstack([faces, nf]),
        np.vstack([uv, nuv]),
        np.r_[confidence, np.full(len(nv), 0.3 if info["edge_samples"] >= 3 else 0.0)],
        info,
    )
