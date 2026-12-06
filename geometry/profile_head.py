"""Shape the cranium to the head outline seen in 90 degree profile photos.

A true profile shows the whole sagittal outline of the head: forehead, vertex,
occiput and the nape. For every sagittal angle around the skull centre we compare
the photographed head (hair + skin) outline with the model's projected outline
and move the cranium radially in the sagittal plane by the difference, averaged
over the profiles. The face and the stitching ring never move.
"""

import cv2
import numpy as np

from .surface import _skull

# Sagittal angle psi = atan2(y, z) around the skull centre: 90 is the vertex,
# 180 the back of the head. Below the occiput the outline belongs to hair/neck.
PSI = np.deg2rad(np.arange(60, 208, 3))
# The forehead belongs to the measured face and the nape to hair/neck: fade out there.
_t = np.clip(np.minimum(PSI - PSI[0], PSI[-1] - PSI) / np.deg2rad(18), 0, 1)
WINDOW = _t * _t * (3 - 2 * _t)
LIMIT_MM = 32.0
# Mean sagittal correction (units of the outer-canthal width) measured from the
# team's own capture set (6 people with true profile photos). Without profiles
# the skull prior runs too high over the forehead/top and too flat at the back;
# a damped mean of the measured correction is applied instead. Leave-one-out on
# that set lowered the 3-photo midline error from 15.9 to about 12.6 mm RMS.
DATASET_SAGITTAL_E = np.array([
    0.0, 0.001, -0.002, -0.014, -0.044, -0.089, -0.124, -0.135, -0.138, -0.138,
    -0.138, -0.138, -0.137, -0.133, -0.125, -0.115, -0.104, -0.093, -0.082, -0.066,
    -0.047, -0.02, 0.011, 0.039, 0.059, 0.075, 0.087, 0.096, 0.105, 0.118,
    0.128, 0.136, 0.147, 0.155, 0.161, 0.164, 0.164, 0.161, 0.159, 0.158,
    0.159, 0.158, 0.154, 0.147, 0.121, 0.087, 0.055, 0.028, 0.008, 0.0,
])
DATASET_PRIOR_SCALE = 0.8


def _exit_distance(mask, origin, angles, step=1.0, gap=3):
    """Distance from origin along each image ray to where the mask is left for good."""
    h, w = mask.shape
    radius = np.arange(0, np.hypot(h, w), step)
    out = np.full(len(angles), np.nan)
    for i, a in enumerate(angles):
        x = np.rint(origin[0] + radius * np.cos(a)).astype(int)
        y = np.rint(origin[1] + radius * np.sin(a)).astype(int)
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        if not inside[0] or not mask[y[0], x[0]]:
            continue
        hit = np.zeros(len(radius), bool)
        hit[inside] = mask[y[inside], x[inside]] > 0
        miss = np.flatnonzero(~hit)
        # First run of `gap` empty samples: the outline. Reaching the crop border is not one.
        for j in miss:
            if j + gap <= len(hit) and not hit[j : j + gap].any():
                if inside[min(j + gap, len(inside) - 1)]:
                    out[i] = radius[j]
                break
    return out


def _measure(vertices, faces, centre, cam, mask):
    """Outline difference (mm, photo minus model) at each sagittal angle, or NaN."""
    photo = (mask["labels"] > 0).astype(np.uint8)
    xy, depth = cam.project(vertices)
    crop = ((xy - mask["offset"]) * mask["ratio"]).astype(np.float32)
    model = np.zeros_like(photo)
    for tri in np.rint(crop[faces]).astype(np.int32):
        cv2.fillConvexPoly(model, tri, 1)
    c_xy, c_depth = cam.project(centre[None])
    origin = (c_xy[0] - mask["offset"]) * mask["ratio"]
    # Image ray for each sagittal angle: project a point a little along that direction.
    probe = centre + 30.0 * np.stack([np.zeros_like(PSI), np.sin(PSI), np.cos(PSI)], 1)
    p_xy, _ = cam.project(probe)
    d = p_xy - c_xy
    along = np.linalg.norm(d, axis=1)
    # A ray seen nearly end-on (out of the profile plane) measures nothing.
    usable = along > 0.5 * np.median(along)
    angles = np.arctan2(d[:, 1], d[:, 0])
    px_per_mm = cam.focal / float(c_depth[0]) * mask["ratio"]
    delta = (_exit_distance(photo, origin, angles) - _exit_distance(model, origin, angles)) / px_per_mm
    # In-plane distance -> sagittal radius (the projection shortens oblique rays).
    delta = delta * 30.0 / np.maximum(along / (cam.focal / float(c_depth[0])), 1e-6)
    delta[~usable] = np.nan
    return delta


def _register(rows):
    """Remove each profile's sagittal offset relative to the others (camera pose error).

    A translation t of the head outline changes its radius by t . (sin psi, cos psi).
    Per profile we fit that term and keep only the mean across profiles, so the
    profiles agree on the shape without discarding a shared change in head size.
    """
    basis = np.stack([np.sin(PSI), np.cos(PSI)], 1)
    shifts = []
    for row in rows:
        ok = np.isfinite(row)
        shifts.append(np.linalg.lstsq(basis[ok], row[ok], rcond=None)[0] if ok.sum() >= 6 else np.zeros(2))
    shifts = np.array(shifts)
    return rows - (shifts - shifts.mean(0)) @ basis.T, shifts


def _pivot(vertices):
    """Mid-face profile point the profile camera is anchored to (forehead, nasion, tip, chin)."""
    return vertices[[10, 168, 1, 152]].mean(axis=0)


def _view_turns(vertices, centre, raw, rows, limit_deg=8.0):
    """Per profile view, the small pitch about the face that explains its outline offset.

    A profile camera is fitted to the face silhouette, so its error is a few degrees of
    rotation about the face: the face lines up while the back of the head, ~20 cm away,
    drifts by a centimetre or more. Projecting hair from that view then lands shifted on
    the head and shows as breaks between photos. Returns (angle rad, residual mm) pairs.
    """
    from .surface import _skull

    _, radius = _skull(vertices)
    u = np.stack([np.zeros_like(PSI), np.sin(PSI), np.cos(PSI)], 1)
    outline = centre + radius(u)[:, None] * u
    arm = outline - _pivot(vertices)
    # Rotation about the lateral (x) axis moves a point by alpha * (0, -dz, dy).
    basis = -arm[:, 2] * u[:, 1] + arm[:, 1] * u[:, 2]
    shape = np.nanmean(np.where(np.isfinite(rows), rows, np.nan), axis=0) if len(rows) else None
    out = []
    for row in raw:
        res = row - shape
        ok = np.isfinite(res)
        if ok.sum() < 6 or len(raw) < 2:
            out.append((0.0, None))
            continue
        alpha = float(np.clip(res[ok] @ basis[ok] / max(basis[ok] @ basis[ok], 1e-9),
                              -np.deg2rad(limit_deg), np.deg2rad(limit_deg)))
        before = float(np.sqrt(np.mean(res[ok] ** 2)))
        after = float(np.sqrt(np.mean((res[ok] - alpha * basis[ok]) ** 2)))
        out.append((alpha, [round(before, 1), round(after, 1)]))
    return out


def turned_camera(camera, alpha, pivot):
    """The camera that sees each model point where the photo shows it (pitch alpha about pivot)."""
    c, s_ = np.cos(alpha), np.sin(alpha)
    turn = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
    rotation = camera.rotation @ turn
    translation = camera.translation + camera.rotation @ pivot - rotation @ pivot
    return type(camera)(rotation, translation, camera.focal, camera.center.copy())


def fit_profile_head(vertices, faces, face_count, ring_size, cameras, masks, profiles, iterations=3):
    """Per-angle sagittal correction from the profile outlines (mm); None without profiles."""
    views = [(c, m) for c, m, p in zip(cameras, masks, profiles) if p and m is not None]
    centre = _skull(vertices)[0]
    if not views:
        return dataset_prior(vertices, centre), {"profile_head_views": 0, "profile_head_method": "dataset_prior"}
    head_faces = faces[faces.max(1) < len(vertices)]
    total = np.zeros(len(PSI))
    before = after = None
    current = vertices
    history = []  # (outline mismatch, correction that produced it)
    for k in range(iterations):
        rows = np.array([_measure(current, head_faces, centre, cam, mask) for cam, mask in views])
        rows, shifts = _register(rows)
        seen = np.isfinite(rows)
        if seen.sum() < 8:
            break
        delta = np.where(seen.any(0), np.nanmean(np.where(seen, rows, np.nan), 0), 0.0)
        level = np.median(np.abs(delta[seen.any(0)]))
        if before is None:
            before = float(level)
        after = float(level)
        history.append((after, total.copy()))
        # Smooth over neighbouring angles; unmeasured angles stay where the prior put them.
        kernel = np.array([1, 2, 3, 4, 3, 2, 1], float)
        weight = np.convolve(seen.any(0).astype(float), kernel, "same")
        delta = np.convolve(delta, kernel, "same") / np.maximum(weight, 1e-6)
        delta[weight < 2] = 0.0
        total = np.clip(total + 0.8 * delta, -LIMIT_MM, LIMIT_MM) * WINDOW
        current = apply_profile_head(vertices, face_count, ring_size, (total, centre))
    if before is None:
        return dataset_prior(vertices, centre), {
            "profile_head_views": len(views), "profile_head_method": "insufficient_outline_dataset_prior"}
    raw = np.array([_measure(current, head_faces, centre, cam, mask) for cam, mask in views])
    rows, shifts = _register(raw)
    if np.isfinite(rows).any(0).any():
        mean = np.nanmean(np.where(np.isfinite(rows), rows, np.nan), 0)
        history.append((float(np.nanmedian(np.abs(mean))), total.copy()))
        best = min(range(len(history)), key=lambda i: history[i][0])
        if best != len(history) - 1:
            # A later step made the outline match worse (hair, a collar): keep the best one.
            total = history[best][1]
            current = apply_profile_head(vertices, face_count, ring_size, (total, centre))
            raw = np.array([_measure(current, head_faces, centre, cam, mask) for cam, mask in views])
            rows, shifts = _register(raw)
    final = rows[np.isfinite(rows)]
    turns = _view_turns(current, centre, raw, rows)
    view_index = [i for i, (c, m, pr) in enumerate(zip(cameras, masks, profiles)) if pr and m is not None]
    # Keep a turn only if re-measuring through the turned camera really brings that
    # profile closer to the shared outline.
    shape = np.nanmean(np.where(np.isfinite(rows), rows, np.nan), axis=0)
    checked = []
    for (cam, mask), (alpha, fit) in zip(views, turns):
        if fit is None or abs(alpha) < 1e-4:
            checked.append((0.0, fit))
            continue
        again = _measure(current, head_faces, centre, turned_camera(cam, alpha, _pivot(current)), mask) - shape
        old = raw[len(checked)] - shape
        ok_a, ok_b = np.isfinite(again), np.isfinite(old)
        after = float(np.sqrt(np.mean(again[ok_a] ** 2))) if ok_a.sum() >= 6 else np.inf
        before = float(np.sqrt(np.mean(old[ok_b] ** 2)))
        checked.append((alpha, [round(before, 1), round(after, 1)]) if after < 0.9 * before else (0.0, [round(before, 1), None]))
    turns = checked
    return (total, centre), {
        "profile_head_view_rotation_deg": [round(float(np.degrees(a)), 2) for a, _ in turns],
        "profile_head_view_rotation_residual_mm": [r for _, r in turns],
        "_camera_turns": [(i, a, _pivot(current)) for i, (a, _) in zip(view_index, turns)],
        "profile_head_views": len(views),
        "profile_head_method": "sagittal_profile_outline",
        "profile_head_residual_before_mm": before,
        "profile_head_residual_after_mm": float(np.median(np.abs(final))) if len(final) else after,
        "profile_head_max_correction_mm": float(np.abs(total).max()),
        "profile_head_view_offsets_mm": np.round(shifts - shifts.mean(0), 1).tolist(),
        "profile_head_correction_mm": np.round(total, 1).tolist(),
    }


def dataset_prior(vertices, centre):
    """Damped dataset-mean sagittal correction, scaled to this face (mm)."""
    e = float(np.clip(np.linalg.norm(vertices[33] - vertices[263]), 40.0, 200.0))
    return DATASET_PRIOR_SCALE * e * DATASET_SAGITTAL_E * WINDOW, centre


def apply_profile_head(vertices, face_count, ring_size, fit):
    """Move cranium vertices radially in the sagittal plane; rings near the face move less."""
    if fit is None:
        return vertices
    total, centre = fit
    rel = vertices[face_count:] - centre
    psi = np.arctan2(rel[:, 1], rel[:, 2])
    psi = np.where(psi < np.deg2rad(-90), psi + 2 * np.pi, psi)
    shift = np.interp(psi, PSI, total, left=0.0, right=0.0)
    # Rings sweep from the facial border (ring 0, fixed) to the occipital pole.
    rings = max((len(rel) - 1) // ring_size, 1)
    zone = np.minimum(np.arange(len(rel)) // ring_size, rings) / rings
    fade = np.clip(zone * 3.5, 0, 1)
    fade = fade * fade * (3 - 2 * fade)
    direction = np.stack([np.zeros(len(rel)), np.sin(psi), np.cos(psi)], 1)
    # The profile outline is formed near the midline; lateral points follow less,
    # so the sides of the head bend smoothly instead of creasing.
    sagittal = (rel[:, 1] ** 2 + rel[:, 2] ** 2) / np.maximum((rel**2).sum(1), 1e-9)
    out = vertices.copy()
    out[face_count:] += (fade * sagittal * shift)[:, None] * direction
    return out
