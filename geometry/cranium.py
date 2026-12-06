"""Fit a smooth, bounded scalp surface to measured multi-camera head outlines."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from .surface import SCALP_UV_CENTER, SCALP_UV_RADII


def _controls():
    # Smooth, overlapping patches over the posterior UV disk. Its unit circle
    # is the measured face boundary; its centre is the posterior pole.
    points = [np.zeros((1, 2))]
    for radius, n in ((0.42, 8), (0.78, 16)):
        angles = np.arange(n) * 2 * np.pi / n
        points.append(radius * np.stack([np.cos(angles), np.sin(angles)], axis=1))
    return np.vstack(points)


_CONTROLS = _controls()
_ANGLES = np.deg2rad(np.arange(-200, 21, 4))
_RAYS = np.column_stack([np.cos(_ANGLES), np.sin(_ANGLES)])


def _field(vertices, uv, face_count, ring_size, camera_axes):
    scalp = vertices[face_count:]
    locations = (uv[face_count:] - SCALP_UV_CENTER) / SCALP_UV_RADII
    weights = np.exp(-0.5 * (cdist(locations, _CONTROLS) / 0.28) ** 2)
    weights /= np.maximum(weights.sum(1, keepdims=True), 1e-12)
    free = np.clip((1 - np.linalg.norm(locations, axis=1)) / 0.29, 0, 1)
    free = free * free * (3 - 2 * free)
    weights *= free[:, None]
    weights[:ring_size] = 0
    bbox = (scalp.min(0) + scalp.max(0)) / 2
    radii = np.maximum(np.ptp(scalp, axis=0) / 2, 1)
    direction = (scalp - bbox) / radii
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-8)
    # The centre of the unphotographed rear surface must not expand merely
    # because a frontal hair outline is wider. Only normals that can form a
    # silhouette in a measured camera can transfer that view's constraint.
    angle_support = np.max(direction @ camera_axes.T, axis=1)
    supported = np.clip((angle_support + 0.04) / 0.35, 0, 1)
    weights *= (supported * supported * (3 - 2 * supported))[:, None]
    axis_strength = np.mean(1 - camera_axes**2, axis=0)
    direction *= np.clip(1.75 * axis_strength - 0.45, 0, 1)
    return direction, weights


@dataclass
class ScalpOutline:
    coefficients: np.ndarray
    camera_axes: np.ndarray


def apply_outline(vertices, uv, face_count, ring_size, fit):
    if fit is None:
        return vertices
    direction, weights = _field(vertices, uv, face_count, ring_size, fit.camera_axes)
    result = vertices.copy()
    result[face_count:] += direction * (weights @ fit.coefficients)[:, None]
    return result


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _ray_hits(origin, directions, segment_points):
    """Outermost positive intersection per ray, even on a non-convex outline."""
    a = segment_points[:, 0] - origin
    delta = segment_points[:, 1] - segment_points[:, 0]
    det = _cross(directions[:, None], delta)
    invert = np.divide(1, det, out=np.zeros_like(det), where=np.abs(det) > 1e-8)
    radial = _cross(a, delta) * invert
    frac = _cross(a, directions[:, None]) * invert
    valid = (radial > 0) & (frac >= 0) & (frac <= 1)
    radial[~valid] = -np.inf
    idx = np.argmax(radial, axis=1)
    rows = np.arange(len(idx))
    return radial[rows, idx], idx, frac[rows, idx]


def _measured_rays(camera, mask, vertices):
    contours, _ = cv2.findContours(
        (mask["labels"] > 0).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)[:, 0, :].astype(float)
    if len(contour) < 4:
        return None
    pixels = contour / mask["ratio"] + mask["offset"]
    # Centre at eye height: the lower jaw/neck border can be obscured by clothing.
    origin = camera.project(vertices[[33, 263, 168]].mean(0, keepdims=True))[0][0]
    radius, _, _ = _ray_hits(origin, _RAYS, np.stack([pixels, np.roll(pixels, -1, axis=0)], axis=1))
    hit = (origin + np.where(np.isfinite(radius), radius, 0)[:, None] * _RAYS - mask["offset"]) * mask[
        "ratio"
    ]
    valid = np.isfinite(radius) & np.all(
        (hit > 3) & (hit < np.asarray(mask["labels"].shape[::-1]) - 4), axis=1
    )
    if valid.sum() < 9:
        return None
    return origin, _RAYS[valid], radius[valid]


def fit_outline(vertices, faces, uv, face_count, ring_size, cameras, masks):
    """Robust contour registration. Only the scalp can move; the face is fully anchored."""
    captures = []
    for cam, mask in zip(cameras, masks):
        rays = _measured_rays(cam, mask, vertices) if mask is not None else None
        if rays is not None:
            captures.append((cam, *rays))
    coeffs = np.zeros(len(_CONTROLS))
    if len(captures) < 2:
        return None, {"outline_views": len(captures), "outline_method": "insufficient_views"}
    optical = np.stack([cam.rotation[2] for cam, *_ in captures])
    direction, weights = _field(vertices, uv, face_count, ring_size, -optical)
    direction = np.vstack([np.zeros((face_count, 3)), direction])
    weights = np.vstack([np.zeros((face_count, len(coeffs))), weights])
    edge = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    edge, idx = np.unique(edge, axis=0, return_inverse=True)
    idx = idx.reshape(-1, 3)
    # Prefer gradual variation between neighboring surface controls. Sparse
    # coverage naturally retains the coarser multi-view head estimate.
    neighbors = cdist(_CONTROLS, _CONTROLS)
    a, b = np.where(np.triu((neighbors < 0.46) & (neighbors > 0), 1))
    eye = np.eye(len(coeffs))
    reg = np.vstack([0.57 * eye, 0.65 * (eye[a] - eye[b])])
    angles = np.arccos(np.clip(optical @ optical.T, -1, 1))
    redundancy = np.sqrt(np.exp(-0.5 * (angles / np.deg2rad(18)) ** 2).sum(1))
    baseline = []
    for k in range(5):
        J, e, measurements = [], [], []
        proposed = vertices + direction * (weights @ coeffs)[:, None]
        for i, (cam, origin, rays, target) in enumerate(captures):
            xy, z = cam.project(proposed)
            tri = xy[faces]
            facing = _cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) > 0
            # The exterior may be nonconvex at the temples. Intersect actual
            # silhouette edges instead of forcing the head into a convex hull.
            visible = idx[facing].ravel()
            outline = edge[np.bincount(visible, minlength=len(edge)) == 1]
            if not len(outline):
                continue
            predicted, which, alpha = _ray_hits(origin, rays, xy[outline])
            ids = outline[which]
            segment = xy[ids[:, 1]] - xy[ids[:, 0]]
            segment /= np.maximum(np.linalg.norm(segment, axis=1, keepdims=True), 1e-8)
            denom = _cross(rays, segment)
            use = (
                np.isfinite(predicted) & (np.abs(denom) > 0.38) & (ids >= face_count + ring_size).any(1)
            )
            if not use.any():
                continue
            ids, alpha = ids[use], alpha[use]
            dxy = np.einsum("vij,vj->vi", cam.jacobian(proposed), direction) * (cam.focal / z[:, None])
            # Intersect the same ray with the displaced boundary edge. Tangential
            # image motion has no effect on its silhouette distance.
            sens = _cross(dxy[ids], segment[use, None, :]) / denom[use, None]
            sens *= np.column_stack([1 - alpha, alpha])
            model_per_px = np.mean(z[ids], axis=1) / cam.focal
            jac = np.einsum("si,sik->sk", sens, weights[ids]) * model_per_px[:, None]
            residual = (target[use] - predicted[use]) * model_per_px
            measurements.extend(abs(residual))
            robust = np.sqrt(np.minimum(1.0, 5.0 / np.maximum(abs(residual), 0.01))) / redundancy[i]
            J.extend(jac * robust[:, None])
            e.extend(residual * robust)
        if not J:
            return None, {"outline_views": len(captures), "outline_method": "no_visible_contour"}
        if k == 0:
            baseline = measurements
        if k == 4:
            break
        system = np.vstack([J, reg])
        delta = np.linalg.lstsq(system, np.r_[e, -reg @ coeffs], rcond=1e-6)[0]
        limit = np.clip(0.13 * np.ptp(vertices[:face_count, 0]), 8, 25)
        coeffs = np.clip(coeffs + 0.9 * delta, -limit, limit)
    return ScalpOutline(coeffs, -optical), {
        "outline_method": "multi_view_radial_silhouette",
        "outline_views": len(captures),
        "outline_samples": len(measurements),
        "outline_residual_before_model_mm": float(np.median(baseline)),
        "outline_residual_after_model_mm": float(np.median(measurements)),
        "outline_max_displacement_model_mm": float(
            np.max(np.linalg.norm(direction, axis=1) * abs(weights @ coeffs))
        ),
    }


def refine_shell(vertices, faces, uv, face_count, ring_size):
    """Interpolate the fitted meridians without moving the measured face or scalp knots."""
    rings = vertices[face_count:-1].reshape(-1, ring_size, 3)
    pole = np.broadcast_to(vertices[-1], (1, ring_size, 3))
    points = np.concatenate([rings, pole])
    delta = np.diff(points, axis=0)
    lengths = np.maximum(np.linalg.norm(delta, axis=2, keepdims=True), 1e-8)
    unit = delta / lengths
    tangent = unit[:-1] + unit[1:]
    tangent /= np.maximum(np.linalg.norm(tangent, axis=2, keepdims=True), 1e-8)
    tangent = np.concatenate([unit[:1], tangent, unit[-1:]])
    correction = lengths * (tangent[:-1] - tangent[1:]) / 8
    correction *= np.minimum(
        1, 0.08 * lengths / np.maximum(np.linalg.norm(correction, axis=2, keepdims=True), 1e-8)
    )
    midpoint = (points[1:] + points[:-1]) * 0.5 + correction
    refined = np.stack([rings, midpoint], axis=1).reshape(-1, 3)
    charts = uv[face_count:-1].reshape(-1, ring_size, 2)
    uv_steps = np.concatenate([charts[1:], np.broadcast_to(uv[-1], (1, ring_size, 2))])
    uv_mid = np.stack([charts, (uv_steps + charts) * 0.5], axis=1).reshape(-1, 2)
    n = len(rings) * 2
    a = face_count + np.arange(n * ring_size).reshape(n, ring_size)
    b = np.roll(a, -1, axis=1)
    first = np.stack([b[:-1], a[:-1], a[1:]], axis=-1).reshape(-1, 3)
    second = np.stack([b[:-1], a[1:], b[1:]], axis=-1).reshape(-1, 3)
    fan = np.stack([b[-1], a[-1], np.full(ring_size, face_count + len(refined))], axis=1)
    facial_faces = faces[faces[:, 0] < face_count]
    return (
        np.vstack([vertices[:face_count], refined, vertices[-1]]),
        np.vstack([facial_faces, first, second, fan]),
        np.vstack([uv[:face_count], uv_mid, uv[-1]]),
    )
