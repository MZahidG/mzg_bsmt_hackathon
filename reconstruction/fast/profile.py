"""Add measured optional profile contours to an already fitted multi-view head."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import Camera
from geometry.quality import collision_safe
from geometry.surface import constrain_step, edges
from preprocessing.vision import profile_direction


def supported_rows(outline, rows):
    sample_y = outline[:, 1]
    index = np.searchsorted(sample_y, rows).clip(0, len(sample_y) - 1)
    distance = np.minimum(abs(rows - sample_y[index]), abs(rows - sample_y[(index - 1).clip(0)]))
    tolerance = np.clip(1.6 * np.median(np.diff(sample_y)), 2.5, 8.0)
    return (rows >= sample_y[0]) & (rows <= sample_y[-1]) & (distance <= tolerance)


def _outer_curve(vertices, edge_ids, xy, depth, rows, direction):
    """Perspective-correct world points on the frontmost 2D profile boundary."""
    a, b = edge_ids.T
    dy = xy[b, 1] - xy[a, 1]
    safe = np.where(abs(dy) > 1e-6, dy, np.inf)
    result, image_x = [], []
    for y in rows:
        t = (y - xy[a, 1]) / safe
        active = np.flatnonzero((abs(dy) > 1e-6) & (t >= 0) & (t <= 1))
        if not len(active):
            return None, None
        xs = xy[a[active], 0] + t[active] * (xy[b[active], 0] - xy[a[active], 0])
        pick = np.argmax(direction * xs)
        j = active[pick]
        wa, wb = (1 - t[j]) / depth[a[j]], t[j] / depth[b[j]]
        result.append((wa * vertices[a[j]] + wb * vertices[b[j]]) / (wa + wb))
        image_x.append(xs[pick])
    return np.asarray(result), np.asarray(image_x)


def _camera(vertices, faces, obs):
    profile = obs.metrics["profile"]
    h, w = obs.rgb.shape[:2]
    dims = np.array([w, h])
    direction = profile_direction(obs)
    outline = np.asarray(profile["outline"], dtype=float) * dims
    if (
        outline.ndim != 2
        or outline.shape[1] != 2
        or len(outline) < 12
        or not np.isfinite(outline).all()
        or np.ptp(outline[:, 1]) < 12
    ):
        raise ValueError("Burun profili için yeterli görünür sınır yok.")
    outline = outline[np.argsort(outline[:, 1])]
    target = np.asarray([profile["eye"], profile["mouth"]]) * dims
    eye_pair, lip = ([33, 133], 61) if direction > 0 else ([263, 362], 291)
    model_anchors = np.asarray([vertices[eye_pair].mean(axis=0), vertices[lip]])
    frontal = np.diag([1.0, -1.0, -1.0])
    focal = getattr(obs, "focal_px", None) or 1.35 * max(h, w)
    center = dims / 2
    lens = (
        focal
        * np.linalg.norm(np.diff(model_anchors[:, 1:], axis=0))
        / max(np.linalg.norm(target[1] - target[0]), 1)
    )
    ref_height = max(60.0, np.ptp(outline[:, 1]))

    def model(p):
        yaw, pitch, roll, distance, dx, dy = p
        rot = (
            Rotation.from_euler("z", roll, degrees=True).as_matrix()
            @ frontal
            @ Rotation.from_euler("yx", [direction * yaw, pitch], degrees=True).as_matrix()
        )
        z = lens * distance
        # Camera translations are parametrised in image pixels around the eye.
        eye = rot @ model_anchors[0]
        translation = np.r_[(target[0] + [dx, dy] - center) * z / focal - eye[:2], z - eye[2]]
        return Camera(rot, translation, focal, center)

    edge_ids = edges(faces)
    # Non-nasal midline silhouette samples anchor translation, zoom and roll.
    anchor_y = [10, 151, 9, 0, 17, 18, 175, 152]

    def residual(p):
        cam = model(p)
        xy, depth = cam.project(vertices)
        # Exact extrema are nonsmooth where an edge changes. Trim the end rows
        # to keep the local objective defined during angle estimation.
        rows = np.clip(xy[anchor_y, 1], xy[:, 1].min() + 0.5, xy[:, 1].max() - 0.5)
        _, predicted = _outer_curve(vertices, edge_ids, xy, depth, rows, direction)
        if predicted is None:
            predicted = xy[anchor_y, 0]
        in_range = supported_rows(outline, rows)
        curves = (predicted - np.interp(rows, outline[:, 1], outline[:, 0])) * in_range
        eye_mouth = (cam.project(model_anchors)[0] - target).ravel()
        regularize = np.asarray([(p[0] - 88) / 8.0, p[1] / 6.0, p[2] / 7.0]) * (ref_height * 0.01)
        return np.r_[eye_mouth, 0.58 * curves, regularize]

    extent = ref_height * 0.15
    sol = least_squares(
        residual,
        [88.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        bounds=([58, -18, -18, 0.58, -extent, -extent], [100, 18, 18, 1.65, extent, extent]),
        loss="soft_l1",
        f_scale=max(2.0, ref_height * 0.012),
        max_nfev=55,
    )
    cam = model(sol.x)
    err = np.linalg.norm(cam.project(model_anchors)[0] - target, axis=1)
    if np.max(err) > ref_height * 0.13:
        raise ValueError("Profilin göz ve ağız noktaları yüz geometrisiyle hizalanamadı.")
    return (
        cam,
        outline,
        direction,
        {
            "profile_yaw_deg": float(direction * sol.x[0]),
            "profile_pitch_deg": float(sol.x[1]),
            "eye_mouth_reprojection_median_px": float(np.median(err)),
        },
    )


def _nasal_samples(vertices, faces, cam, outline, direction):
    xy, depth = cam.project(vertices)
    lo, hi = sorted(xy[[168, 2], 1])
    lo, hi = max(lo + 1, outline[0, 1]), min(hi - 1, outline[-1, 1])
    if hi - lo < 10:
        raise ValueError("Burun sırtı ve ucu profil sınırında kapsanmıyor.")
    rows = np.linspace(lo, hi, 40)
    rows = rows[supported_rows(outline, rows)]
    if len(rows) < 14:
        raise ValueError("Ölçülen burun sınırında çok fazla örnekleme boşluğu var.")
    points, x = _outer_curve(vertices, edges(faces), xy, depth, rows, direction)
    if points is None:
        raise ValueError("Profilde görünür burun yüzeyi oluşturulamadı.")
    pixels = np.interp(rows, outline[:, 1], outline[:, 0]) - x
    grad = (
        cam.project(points + [0.0, 0.0, 0.5])[0][:, 0] - cam.project(points - [0.0, 0.0, 0.5])[0][:, 0]
    )
    if np.median(abs(grad)) < 0.15:
        raise ValueError("Profilin derinlik yönü yeterince gözlenemiyor.")
    return rows, points, pixels, pixels / np.where(abs(grad) > 0.1, grad, np.inf)


def fit_profiles(vertices, faces, observations):
    """Each accepted side contributes a local sagittal depth constraint, with bounded support."""
    cams, accepted, stats, rejected = [], [], [], []
    weighted_shift = np.zeros(len(vertices))
    support = np.zeros(len(vertices))
    head_scale = np.clip(np.linalg.norm(vertices[33] - vertices[263]) / 89.0, 0.55, 1.7)
    for obs in observations:
        try:
            cam, outline, direction, metric = _camera(vertices, faces, obs)
            _, samples, px, dz = _nasal_samples(vertices, faces, cam, outline, direction)
        except (ValueError, np.linalg.LinAlgError) as exc:
            rejected.append({"slot": obs.slot, "reason": str(exc)})
            continue
        # Use the actual projected contour point, preserving left/right asymmetry.
        # Far-away cheeks and lips cannot influence the narrow support mask.
        diff = (vertices[:, None] - samples[None]) / (head_scale * np.array([13.0, 4.2, 11.0]))
        dist2 = (diff * diff).sum(2)
        kernel = np.exp(-0.5 * dist2) * (dist2 < 9)
        weights = kernel.max(1)
        # Sparse profile depth is less constrained than triangulated facial
        # measurements. Bound its update and reduce isolated extreme residuals.
        shifts = np.clip(dz, -6 * head_scale, 6 * head_scale)
        local = (kernel @ shifts) / np.maximum(kernel.sum(1), 1.0e-9)
        reliability = float(np.clip(obs.metrics["profile"].get("score", 1), 0, 1))
        support += weights * reliability
        weighted_shift += weights * reliability * local
        metric.update(
            slot=obs.slot,
            contour_samples=len(px),
            before_median_abs_contour_px=float(np.median(abs(px))),
        )
        cams.append(cam)
        accepted.append(obs)
        stats.append(metric)
    moved = vertices.copy()
    moved[:, 2] += 0.72 * weighted_shift / np.maximum(1.0, support)
    moved = collision_safe(vertices, constrain_step(vertices, moved, faces), faces)
    for cam, obs, metric in zip(cams, accepted, stats):
        d = profile_direction(obs)
        outline = np.asarray(obs.metrics["profile"]["outline"]) * obs.rgb.shape[1::-1]
        outline = outline[np.argsort(outline[:, 1])]
        _, _, px, _ = _nasal_samples(moved, faces, cam, outline, d)
        metric["after_median_abs_contour_px"] = float(np.median(abs(px)))
    info = {
        "accepted": stats,
        "excluded": rejected,
        "max_profile_displacement_mm": float(np.linalg.norm(moved - vertices, axis=1).max()),
    }
    return moved, accepted, cams, info
