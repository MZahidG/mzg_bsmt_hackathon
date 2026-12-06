"""Fit the resting dorsal silhouette to calibrated oblique photographs."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import lsq_linear

from anatomy import frame
from geometry.nostrils import smoothstep
from geometry.quality import intersections
from geometry.surface import constrain_step
from preprocessing.vision import profile_direction

# Heights are fractions of the nasion-to-apex span in the neutral head frame.
_HEIGHTS = np.linspace(0.06, 1.42, 9)
_INFERIOR = smoothstep((_HEIGHTS - 0.73) / 0.39)


def _silhouette_faces(faces):
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]], axis=2).reshape(-1, 2)
    unique, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    return unique, inverse, counts


def _curve(v, faces, topology, cam, axes, rows, *, reference=None):
    """World points along the visible fold of the dorsal roof, before the far cheek."""
    x, y, forward, _ = axes
    edge, inverse, counts = topology
    xy, depth = cam.project(v)
    tri = v[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    camera_center = -cam.rotation.T @ cam.translation
    facing = np.einsum("ij,ij->i", n, camera_center - tri[:, 0]) > 0
    votes = np.bincount(inverse, weights=np.repeat(facing, 3), minlength=len(edge))
    silhouette = (votes > 0) & (votes < counts)
    lateral = (v - v[4]) @ x
    width = np.linalg.norm(v[98] - v[327])
    near = (abs(lateral) < 0.63 * width) & ((v - v[168]) @ forward > -0.24 * width)
    a, b = edge[silhouette & near[edge].all(1)].T
    # Measure in a roll-corrected camera plane. Horizontal advance follows the
    # head's projection axis and a scanline moves inferiorly in the photograph.
    reference = v if reference is None else reference
    projected = cam.project(np.stack((reference[4], reference[4] + y, reference[4] + forward)))[0]
    vertical = projected[0] - projected[1]
    vertical /= np.linalg.norm(vertical)
    horizontal = np.array([vertical[1], -vertical[0]])
    horizontal *= np.sign((projected[2] - projected[0]) @ horizontal)
    screen = np.column_stack((xy @ horizontal, xy @ vertical))
    hi, lo = cam.project(reference[[168, 4]])[0] @ vertical
    heights = hi + rows * (lo - hi)
    if len(a) == 0:
        return None
    distance = screen[b, 1] - screen[a, 1]
    t = (heights[:, None] - screen[a, 1]) / np.where(abs(distance) > 1e-6, distance, np.inf)
    ok = (t >= 0) & (t <= 1) & (abs(distance) > 1e-6)
    sx = screen[a, 0] + t * (screen[b, 0] - screen[a, 0])
    ids = np.argmax(np.where(ok, sx, -np.inf), axis=1)
    valid = ok.any(axis=1)
    aa, bb, t = a[ids], b[ids], t[np.arange(len(rows)), ids]
    wa, wb = (1 - t) / depth[aa], t / depth[bb]
    wb = np.divide(wb, wa + wb, out=np.zeros_like(wb), where=valid)
    world = (1 - wb[:, None]) * v[aa] + wb[:, None] * v[bb]
    px = cam.project(world)[0]
    return px, world, valid, horizontal, vertical, (aa, bb, wb)


def _sample(image, points):
    return cv2.remap(
        image, points.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def _image_edge(image, px, valid, horizontal, face_width):
    # Work in input pixel units. Two scales separate a coherent skin boundary
    # from pores, blemishes and sensor noise. Sampling stays on one scanline.
    step = max(0.36, face_width / 710)
    radius = min(0.064 * face_width, 27.0)
    shifts = np.arange(-radius, radius + step, step)
    coords = px[:, None] + horizontal * shifts[None, :, None]
    blur = max(0.7, face_width / 390)
    # Keep the color transform and gradient filtering local to the actual nose.
    margin = int(np.ceil(5 * blur)) + 2
    low = np.maximum(0, np.floor(coords.min(axis=(0, 1))).astype(int) - margin)
    high = np.minimum(image.shape[1::-1], np.ceil(coords.max(axis=(0, 1))).astype(int) + margin + 1)
    if np.any(high <= low):
        return np.zeros(len(px)), np.zeros(len(px)), np.zeros(len(px), bool)
    raw = cv2.cvtColor(image[low[1] : high[1], low[0] : high[0]], cv2.COLOR_RGB2LAB)
    coords = coords - low
    lab = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), blur)
    inside = _sample(lab, coords - horizontal * blur)
    outside = _sample(lab, coords + horizontal * blur)
    diff = inside - outside
    contrast = np.linalg.norm(diff * [0.67, 1.55, 1.2], axis=2)
    # A contiguous path may cross a short, poorly contrasted part of the ridge.
    # The pose prior keeps it attached to the model when no boundary is visible.
    reward = np.minimum(contrast, 38) / 8.0
    cost = -reward + 0.35 * (shifts / radius) ** 2
    penalty = 0.58 * (np.subtract.outer(shifts, shifts) / max(0.65, face_width / 280)) ** 2
    parents = np.zeros(cost.shape, int)
    total = cost[0]
    for i in range(1, len(cost)):
        cand = total[:, None] + penalty
        parents[i] = np.argmin(cand, axis=0)
        total = cost[i] + cand[parents[i], np.arange(len(shifts))]
    path = np.zeros(len(px), int)
    path[-1] = np.argmin(total)
    for i in range(len(px) - 1, 0, -1):
        path[i - 1] = parents[i, path[i]]
    strength = contrast[np.arange(len(px)), path]
    inside_image = ((px >= 1) & (px < np.array(image.shape[1::-1]) - 1)).all(1)
    support = valid & inside_image & (abs(shifts[path]) < radius - 0.5 * step) & (strength > 4)
    offsets = shifts[path]
    # The strongest color gradient often falls on the shadow just inside a
    # rounded tip. On an optically uniform background, locate the *outside*
    # transition in unsmoothed color samples. This keeps a dark rim attached
    # to the skin as the model rotates. Internal folds keep their gradient match.
    fine_offsets = np.arange(-3.0, 7.1, 0.25)
    samples = coords[:, :1] + horizontal * (
        offsets[:, None, None] - shifts[0] + blur * fine_offsets[None, :, None]
    )
    colors = _sample(raw, samples).astype(float)
    outer = colors[:, fine_offsets > 3.5]
    inner = colors[:, fine_offsets < -1.5].mean(axis=1)
    background = np.median(outer, axis=1)
    direction = inner[:, 1:] - background[:, 1:]
    amplitude = np.linalg.norm(direction, axis=1)
    flat = np.linalg.norm(outer - background[:, None], axis=2).max(1) < 5
    fraction = np.sum((colors[:, :, 1:] - background[:, None, 1:]) * direction[:, None], axis=2)
    fraction /= np.maximum(amplitude[:, None] ** 2, 1)
    exterior = (fine_offsets >= -0.5) & (fraction < 0.28)
    crossing = exterior.argmax(1)
    use = flat & (amplitude > 12) & exterior.any(1) & (crossing > 0)
    i = np.flatnonzero(use)
    j = crossing[i]
    hi, lo = fraction[i, j - 1], fraction[i, j]
    adjustment = fine_offsets[j - 1] + 0.25 * (hi - 0.28) / np.maximum(hi - lo, 1e-6)
    offsets[i] += np.clip(adjustment, 0, 1.65) * blur
    return offsets, strength, support


def _basis(vertices, axes):
    x, up, forward, _ = axes
    ids = [168, 6, 197, 195, 5, 4, 1, 2]
    ridge = vertices[ids]
    span = np.linalg.norm(vertices[98] - vertices[327])
    # The same continuous field works on the initial sparse template and on a
    # subdivided surface. It falls to zero behind the nose and beyond its wings.
    h = (vertices - ridge[0]) @ (-up)
    heights = (ridge - ridge[0]) @ (-up)
    order = np.argsort(heights)
    right = np.interp(h, heights[order], (ridge @ x)[order])
    depth = np.interp(h, heights[order], (ridge @ forward)[order])
    l = (vertices @ x - right) / span
    z = (vertices @ forward - depth) / span
    local = (1 - smoothstep((abs(l) - 0.22) / 0.46)) * (1 - smoothstep((-z - 0.20) / 0.82))
    inner_eyes = vertices[[133, 362]]
    eye_distance = np.linalg.norm(vertices[:, None] - inner_eyes, axis=2).min(axis=1)
    local *= smoothstep(eye_distance / (0.20 * span))
    t = h / max(heights[5], 1e-5)
    local *= smoothstep((t + 0.22) / 0.36) * (1 - smoothstep((t - 1.15) / 0.40))
    # Cubic B-splines have a continuous second derivative and compact support.
    d = abs(t[:, None] - _HEIGHTS) / (_HEIGHTS[1] - _HEIGHTS[0])
    spline = (np.maximum(2 - d, 0) ** 3 - 4 * np.maximum(1 - d, 0) ** 3) / 6
    return local[:, None] * spline, np.tanh(l / 0.18) * (1 - smoothstep((abs(l) - 0.30) / 0.20))


@dataclass
class Contour:
    camera: object
    slot: str
    side: int
    rows: np.ndarray
    target: np.ndarray
    horizontal: np.ndarray
    matrix: np.ndarray
    offsets: np.ndarray
    weights: np.ndarray
    pixel_scale: float


def _constraint(v, faces, topology, axes, basis, lateral, ob, cam):
    if len(ob.landmarks) < 468 or getattr(ob, "source", "photo") != "photo":
        return None
    x, up, forward, _ = axes
    towards = -cam.rotation.T @ cam.translation - v[4]
    yaw = np.rad2deg(np.arctan2(towards @ x, towards @ forward))
    if not 27 < abs(yaw) < 105 or abs(towards @ up) > 0.47 * np.linalg.norm(towards):
        return None
    rows = np.linspace(0.04, 1.27, 59)
    curve = _curve(v, faces, topology, cam, axes, rows)
    if curve is None:
        return None
    px, world, valid, horiz, vertical, edge = curve
    width = np.ptp(ob.landmarks[:468, 0]) * ob.rgb.shape[1]
    if width < 100 or valid.sum() < 20 or np.ptp(px[valid] @ vertical) < 20:
        return None
    # Missing fold rows carry no evidence. Interpolation only supplies a
    # continuous search band across that gap for the dynamic program.
    search = np.column_stack([np.interp(rows, rows[valid], col[valid]) for col in px.T])
    offset, strength, support = _image_edge(ob.rgb, search, valid, horiz, width)
    if np.count_nonzero(support) < 0.34 * len(rows):
        return None
    # A sagittal move shifts a horizontal scanline intersection by dx - (dx/dy)dy.
    # Estimate the slope on supported rows, skipping absent contour intersections.
    along = px @ vertical
    across = px @ horiz
    slope = np.gradient(across[valid], along[valid])
    slope = np.interp(rows, rows[valid], slope)
    direction = horiz - slope[:, None] * vertical
    jacobian = cam.jacobian(world)
    depth = cam.project(world)[1]
    screen_grad = np.einsum("ni,nij->nj", direction, jacobian) * (cam.focal / depth)[:, None]
    i, j, w = edge

    def on_rim(values):
        return (1 - w[:, None]) * values[i] + w[:, None] * values[j]

    # Common depth is triangulated by the two views. Transverse expansion and
    # a smaller asymmetric component let the observed tangent move independently
    # of the dorsal midline. This keeps the person's width and curvature distinct.
    depth_mode = on_rim(basis) * (screen_grad @ forward)[:, None]
    lateral_grad = (screen_grad @ x)[:, None]
    width_mode = on_rim(lateral[:, None] * basis) * lateral_grad
    asymmetric = on_rim(abs(lateral[:, None]) * basis) * lateral_grad
    # Only the lobule has a vertical mode: its front and inferior poles
    # can separate as an extended, rounded dome comes into view from the side.
    inferior_mode = on_rim(basis) * _INFERIOR * (screen_grad @ up)[:, None]
    matrix = np.column_stack((depth_mode, width_mode, asymmetric, inferior_mode))
    weights = np.sqrt(np.clip(strength[support] / 18, 0.26, 1) * len(rows) / support.sum())
    return Contour(
        cam,
        ob.slot,
        int(np.sign(yaw)),
        rows[support],
        (across + offset)[support],
        horiz,
        matrix[support],
        offset[support],
        weights,
        215 / width,
    )


def _solve(contours, unit):
    matrix, target = [], []
    for obs in contours:
        weight = obs.pixel_scale * obs.weights
        matrix.append(obs.matrix * weight[:, None])
        target.append(obs.offsets * weight)
    matrix, target = np.concatenate(matrix), np.concatenate(target)
    k = matrix.shape[1] // 4
    regularization = np.repeat([1.25, 1.9, 3.2, 1.5], k)
    curvature = np.kron(np.eye(4), np.diff(np.eye(k), n=2, axis=0))
    augmented = np.vstack([matrix, 1.5 * curvature / unit, np.diag(regularization) / unit])
    values = np.r_[target, np.zeros(len(augmented) - len(target))]
    weight = np.ones(len(values))
    limit = np.repeat([5.8, 3.5, 1.8, 2.3], k) * unit
    for _ in range(4):
        coef = lsq_linear(augmented * weight[:, None], values * weight, bounds=(-limit, limit)).x
        err = abs(matrix @ coef - target)
        weight[: len(target)] = np.sqrt(np.minimum(1, 1.6 / np.maximum(err, 0.01)))
    return np.split(coef, 4)


def _scores(v, candidate, faces, topology, axes, contours):
    scores = []
    for obs in contours:
        curve = _curve(candidate, faces, topology, obs.camera, axes, obs.rows, reference=v)
        if curve is None or curve[2].sum() < 0.90 * len(obs.rows):
            return []
        use = curve[2]
        before = abs(obs.offsets[use])
        after = abs(curve[0][use] @ obs.horizontal - obs.target[use])
        scores.append(
            {
                "slot": obs.slot,
                "supported_rows": int(use.sum()),
                "before_mean_px": float(before.mean()),
                "after_mean_px": float(after.mean()),
                "before_median_px": float(np.median(before)),
                "after_median_px": float(np.median(after)),
            }
        )
    return scores


def _crossing(v, moved, faces):
    active = np.linalg.norm(moved - v, axis=1) > 1e-6
    if not np.any(active):
        return False
    local = np.vstack((v[active], moved[active]))
    tri = moved[faces]
    box = ((tri.min(1) <= local.max(0)) & (tri.max(1) >= local.min(0))).all(1)
    triangles = faces[box]
    new = set(intersections(moved, triangles))
    return bool(new and new.difference(intersections(v, triangles)))


def _profile_error(v, candidate, faces, shots, *, include_lobule=False):
    """A directly observed profile takes precedence when oblique boundaries disagree."""
    from geometry.surface import edges
    from reconstruction.fast.profile import _outer_curve, supported_rows

    for ob, cam, *_ in shots:
        profile = ob.metrics.get("profile", {}) if profile_direction(ob) else {}
        if "outline" not in profile:
            continue
        outline = np.asarray(profile["outline"]) * ob.rgb.shape[1::-1]
        outline = outline[np.argsort(outline[:, 1])]
        xy, depth = cam.project(v)
        moved_xy, moved_depth = cam.project(candidate)
        direction = profile_direction(ob)
        topology = edges(faces)
        # Score the short turn under the tip separately. A long, aligned
        # bridge would otherwise hide a visibly shortened lower dome.
        bands = [(168, 4), (4, 2)] if include_lobule else [(168, 4)]
        for top, bottom in bands:
            lo, hi = sorted(xy[[top, bottom], 1])
            rows = np.linspace(lo, hi, 31)
            rows = rows[supported_rows(outline, rows)]
            if len(rows) < 8:
                continue
            if top == 4 and np.count_nonzero((outline[:, 1] >= lo) & (outline[:, 1] <= hi)) < 3:
                continue
            _, before = _outer_curve(v, topology, xy, depth, rows, direction)
            _, after = _outer_curve(candidate, topology, moved_xy, moved_depth, rows, direction)
            target = np.interp(rows, outline[:, 1], outline[:, 0])
            if before is not None and (
                after is None or np.mean(abs(after - target)) > np.mean(abs(before - target)) + 0.25
            ):
                return True
    return False


def fit_oblique_dorsum(vertices, faces, shots):
    """Fit the resting dorsal roof only where both sides support a contour correction."""
    shots = list(shots)
    v = np.asarray(vertices, dtype=float)
    axes = frame(v)
    basis, lateral = _basis(v, axes)
    topology = _silhouette_faces(faces)
    contours = []
    for ob, cam, *_ in shots:
        c = _constraint(v, faces, topology, axes, basis, lateral, ob, cam)
        if c is not None:
            contours.append(c)
    info = {
        "method": "oblique_dorsal_contour",
        "views": [],
        "max_displacement_mm": 0.0,
        "status": "insufficient_oblique_evidence",
    }
    if len({c.side for c in contours}) < 2:
        return vertices, info
    unit = np.clip(np.linalg.norm(v[98] - v[327]) / 33, 0.6, 1.6)
    depth, width, asymmetry, inferior = _solve(contours, unit)
    transverse = (basis @ width) * lateral + (basis @ asymmetry) * abs(lateral)
    delta = (
        (basis @ depth)[:, None] * axes[2]
        + transverse[:, None] * axes[0]
        + (basis @ (inferior * _INFERIOR))[:, None] * axes[1]
    )
    for fraction in (1.0, 0.5, 0.25):
        moved = constrain_step(v, v + fraction * delta, faces)
        scores = _scores(v, moved, faces, topology, axes, contours)
        if not scores:
            continue
        # A path that follows the far cheek in one view must not override a
        # clear nasal contour on the opposite side. Require material improvement
        # across views and no material deterioration in any individual photograph.
        gains = np.array(
            [
                (s["before_mean_px"] - s["after_mean_px"]) * obs.pixel_scale
                for s, obs in zip(scores, contours)
            ]
        )
        if gains.min() < -0.20 or gains.mean() < 0.28:
            continue
        if _profile_error(v, moved, faces, shots) or _crossing(v, moved, faces):
            continue
        info.update(
            status="fitted",
            views=scores,
            max_displacement_mm=float(np.linalg.norm(moved - v, axis=1).max()),
        )
        return moved.astype(vertices.dtype), info
    info["status"] = "inconsistent_or_already_aligned"
    return vertices, info
