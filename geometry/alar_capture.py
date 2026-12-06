"""Fit a capped nostril's material rim to the near-side aperture in calibrated stills."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from anatomy import frame
from geometry.dorsal_capture import _curve, _silhouette_faces
from geometry.nostrils import chart, ring_samples, smoothstep
from geometry.quality import intersections
from preprocessing.vision import side_view

# Directional support compares contours without assuming correspondence from pixel phase.
_ANGLES = np.arange(32) * (2 * np.pi / 32)
_DIRECTIONS = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))


def _difference(surface, cam, support):
    return (cam.project(surface)[0] @ _DIRECTIONS.T).max(0) - support


def _dark_contour(rgb, projected):
    """Trace a local dark-to-skin transition, rejecting joined alar or lip shadows."""
    center = projected.mean(axis=0)
    span = float(np.ptp(projected, axis=0).max())
    if span < 5:
        return None
    margin = np.ceil(1.85 * span)
    lo = np.maximum(0, np.rint(center) - margin).astype(int)
    hi = np.minimum(rgb.shape[1::-1], np.rint(center) + margin + 1).astype(int)
    if np.any(hi - lo < 2 * span):
        return None
    crop = cv2.cvtColor(rgb[lo[1] : hi[1], lo[0] : hi[0]], cv2.COLOR_RGB2GRAY)
    # Sample subpixel boundaries, bounding cost even for close-range full-resolution stills.
    scale = min(3.0, 120 / span)
    values = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    yy, xx = np.indices(values.shape)
    pixel = (np.stack((xx, yy), axis=-1) + 0.5) / scale - 0.5 + lo
    delta = (pixel - center) / span
    seed = (delta[..., 0] / 0.56) ** 2 + (delta[..., 1] / 0.43) ** 2 < 1
    surround = ((delta**2).sum(axis=2) < 1) & ~seed
    if not np.any(seed) or not np.any(surround):
        return None
    dark, skin = np.percentile(values[seed], 4), np.percentile(values[surround], 65)
    if skin - dark < max(14, 0.17 * skin):
        return None
    alternatives = []
    for frac in np.linspace(0.11, 0.36, 9):
        best = None
        mask = (values < dark + frac * (skin - dark)).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for border in contours:
            area = cv2.contourArea(border)
            if len(border) < 5 or area < 4 * scale**2:
                continue
            contour = (border[:, 0] + 0.5) / scale - 0.5 + lo
            middle = (np.array(cv2.fitEllipse(border)[0]) + 0.5) / scale - 0.5 + lo
            offset = np.linalg.norm(middle - center) / span
            if offset >= 0.72:
                continue
            _, axes = np.linalg.eigh(np.cov(contour.T))
            width, length = np.ptp(contour @ axes, axis=0)
            if not (
                0.55 < length / span < 2.05
                and 0.14 < width / span < 0.95
                and 0.12 < width / length < 0.87
            ):
                continue
            fill = area / (scale**2 * width * length)
            convexity = area / cv2.contourArea(cv2.convexHull(border))
            # A foreshortened crescent gains or loses several pixels after a
            # change in exposure. Fade the evidence from incomplete boundaries
            # rather than turning an entire camera constraint on at one cutoff.
            shape = smoothstep((fill - 0.28) / 0.27) * smoothstep((convexity - 0.41) / 0.35)
            score = shape * np.exp(-0.60 * offset - 0.25 * abs(np.log(length / span)))
            if score > 0.01 and (best is None or score > best[0]):
                best = score, contour
        if best is not None:
            alternatives.append(best)
    if len(alternatives) < 2:
        return None
    # The same aperture should persist across neighboring dark-to-skin levels.
    # Combine extreme points along matching screen directions: the resulting
    # contour supports are weighted means and do not jump to one threshold.
    weights = np.asarray([score for score, _ in alternatives])
    points = np.array([contour[np.argmax(contour @ _DIRECTIONS.T, axis=0)] for _, contour in alternatives])
    support = np.einsum("kni,ni->kn", points, _DIRECTIONS)
    consensus = np.median(support, axis=0)
    deviation = np.mean(abs(support - consensus), axis=1) / span
    weights *= np.exp(-(deviation / 0.13) ** 2)
    confidence = float(weights.sum() / 9)
    if confidence < 0.04:
        return None
    return confidence, np.average(points, axis=0, weights=weights)


def _safe_fit(vertices, faces, delta):
    """Backtrack the entire smooth field together if the rim folds or touches skin."""
    active = np.flatnonzero(np.linalg.norm(delta, axis=1) > 1e-8)
    if not len(active):
        return vertices.copy(), 0.0
    neighborhood = np.vstack((vertices[active], vertices[active] + delta[active]))
    tri = vertices[faces]
    roi = (tri.max(1) >= neighborhood.min(0)).all(1) & (tri.min(1) <= neighborhood.max(0)).all(1)
    faces = faces[roi]
    tri = vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    areas = np.einsum("ij,ij->i", normals, normals)
    for factor in (1.0, 0.8, 0.6, 0.4, 0.2):
        candidate = vertices + factor * delta
        tri = candidate[faces]
        moved = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        if np.any(np.einsum("ij,ij->i", moved, normals) < 0.15 * areas):
            continue
        if not intersections(candidate, faces):
            return candidate, factor
    return vertices.copy(), 0.0


def _rim_views(shots, side, opening, rim):
    observations = []
    for obs, cam in shots:
        if obs.slot not in ("front", side + "45", "bottom"):
            continue
        view = -cam.rotation.T @ cam.translation - rim.mean(axis=0)
        outward = opening.get("modeling_axis")
        if outward is not None and np.dot(view, outward) < 0.10 * np.linalg.norm(view):
            continue
        projected = cam.project(rim)[0]
        native = getattr(obs, "texture_rgb", None)
        transform = getattr(obs, "texture_transform", None)
        color = obs.rgb
        use_native = native is not None and transform is not None
        if use_native:
            native_projection = projected * transform[:2] + transform[2:]
            border = np.ptp(native_projection, axis=0).max()
            use_native = np.all(native_projection.min(0) >= border) and np.all(
                native_projection.max(0) + border < native.shape[1::-1]
            )
            if use_native:
                color, projected = native, native_projection
        alternative = _dark_contour(color, projected)
        if alternative is None:
            continue
        confidence, contour = alternative
        if use_native:
            contour = (contour - transform[2:]) / transform[:2]
        support = (contour @ _DIRECTIONS.T).max(0)
        # Work in model mm so a higher-resolution capture does not win solely by pixel count.
        scale = cam.focal / np.median(cam.project(rim)[1])
        observations.append((obs.slot, cam, support, scale, confidence))
    return observations


def _dome_normals(vertices, faces, shots, mm):
    """Screen-normal constraints on the oblique fold where it sweeps into the tip."""
    topology = _silhouette_faces(faces)
    axes = frame(vertices)
    rows = np.linspace(0.55, 1.27, 60)
    constraints = []
    for obs, cam in shots:
        if not side_view(obs):
            continue
        curve = _curve(vertices, faces, topology, cam, axes, rows)
        if curve is None:
            continue
        xy, world, valid, _, _, (a, b, _) = curve
        if valid.sum() < 4:
            continue
        xy, world = xy[valid], world[valid]
        tangent = np.gradient(xy, axis=0)
        across = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        normal = np.einsum("ij,ijk->ik", across, cam.jacobian(world))
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        ids, group = np.unique(np.r_[a[valid], b[valid]], return_inverse=True)
        normals = np.zeros((len(ids), 3))
        np.add.at(normals, group, np.vstack((normal, normal)))
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        dist, idx = cKDTree(vertices[ids]).query(vertices, k=min(3, len(ids)))
        # Interpolate directions near the contour. A nearest-vertex normal can step
        # where the silhouette turns around the apex, even on a smooth surface.
        coefficient = 1 / (0.05 * mm + dist) ** 2
        direction = np.einsum("ij,ijk->ik", coefficient, normals[idx])
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
        blend = 1 - smoothstep(dist[:, 0] / (6.5 * mm))
        constraints.append((blend, direction))
    return constraints


def _wall_coordinates(current, rim, side, footprints):
    radius = footprints[side]
    mid = rim.mean(axis=0)
    _, _, axes = np.linalg.svd(rim - mid, full_matrices=False)
    frame = (current - mid) @ axes.T
    dimensions = np.maximum(np.ptp((rim - mid) @ axes.T, axis=0) / 2, [1.0, 1.0, 3.0])
    local = frame[:, :2] / dimensions[:2]
    outside = np.maximum(abs(frame) - dimensions, 0)
    fade = 1 - smoothstep(np.linalg.norm(outside, axis=1) / max(11.0, 2.6 * dimensions[0]))
    fade *= 1 - smoothstep((radius - 3.0) / 4.2)
    for other, distance in footprints.items():
        if other != side:
            fade *= smoothstep((distance - 1.4) / 1.3)
    # Bounded linear coordinates in the 3D opening plane also transport the wall
    # below the lip without shearing it according to its chart parameterization.
    controls = np.clip(local, -1, 1) + 0.35 * np.tanh((local - np.clip(local, -1, 1)) / 0.35)
    return np.column_stack((np.ones(len(radius)), controls)) * fade[:, None]


def _rim_transform(rim, control, observations, mm):
    half = len(_DIRECTIONS) // 2
    targets = []
    for slot, cam, support, scale, confidence in observations:
        # A shallow oblique photograph has fewer pixels across the short diameter.
        # Keep that observable dimension distinct from the center and the long axis.
        spans = support[:half] + support[half:]
        thin = np.argsort(spans)[:3]
        weight = confidence * {"front": 1.0, "bottom": 3.5}.get(slot, 1.75) / scale
        targets.append((cam, support, thin, weight))

    def residual(params):
        shift = params.reshape(3, 3)
        moved = rim + control @ shift
        errors = []
        for cam, support, thin, weight in targets:
            delta = _difference(moved, cam, support)
            errors.extend([weight * delta, 2.2 * weight * (delta[thin] + delta[thin + half])])
        # Unobservable motion along a single camera's optical axis is regularized.
        errors.append((shift * np.array([0.95, 1.45, 1.45])[:, None]).ravel())
        return np.concatenate(errors)

    fit = least_squares(
        residual, np.zeros(9), bounds=(-5 * mm, 5 * mm), loss="soft_l1", f_scale=1.2, max_nfev=45
    )
    return fit.x.reshape(3, 3)


def fit_observed_rims(vertices, faces, uv, nostrils, shots):
    """Fit center, apparent opening and tilt in multiple stills without changing topology."""
    shots = [shot[:2] for shot in shots if getattr(shot[0], "source", "photo") == "photo"]
    current = vertices.astype(float, copy=True)
    if not shots or not nostrils or len(vertices) < 468:
        return current, {}
    diagnostics = {}
    xy = chart(uv)
    mm = np.clip(np.linalg.norm(vertices[98] - vertices[327]) / 30, 0.65, 1.55)
    dome_normals = _dome_normals(vertices, faces, shots, mm)
    footprints = {}
    for side in ("right", "left"):
        opening = nostrils.get(side, {})
        if not all(k in opening for k in ("center_uv", "radii_reference_texels", "footprint_axes")):
            continue
        center = chart(np.array([opening["center_uv"]]))[0]
        normalized = (xy - center) @ opening["footprint_axes"] / opening["radii_reference_texels"]
        footprints[side] = np.linalg.norm(normalized, axis=1)
    for side, radius in footprints.items():
        opening = nostrils[side]
        try:
            ids, bary = ring_samples(uv, faces, opening)
        except ValueError:
            continue
        rim = np.einsum("ij,ijk->ik", bary, current[ids])
        control = _wall_coordinates(current, rim, side, footprints)
        rim_control = np.einsum("ij,ijk->ik", bary, control[ids])
        observations = _rim_views(shots, side, opening, rim)
        if not observations:
            continue

        shift = _rim_transform(rim, rim_control, observations, mm)
        delta = control @ shift
        # The aperture controls its own inner rim. Across the outer wing, movement
        # tangent to the measured oblique silhouette is still free.
        outer = smoothstep((radius - 0.82) / 0.9)
        for blend, normal in dome_normals:
            along = np.einsum("ij,ij->i", delta, normal)
            delta -= (blend * outer * along)[:, None] * normal
        delta *= min(1, 6.7 * mm / max(np.linalg.norm(delta, axis=1).max(), 1e-8))
        # A directly observed basal contour remains a constraint even if another
        # camera disagrees. Back off when fitting a nearby view would spoil it.
        rim_delta = np.einsum("ij,ijk->ik", bary, delta[ids])
        baseline = [
            np.mean(abs(_difference(rim, cam, support))) for _, cam, support, _, _ in observations
        ]
        for evidence_fraction in (1.0, 0.75, 0.5, 0.25, 0.0):
            ok = all(
                np.mean(abs(_difference(rim + evidence_fraction * rim_delta, cam, support)))
                <= previous + 0.25 + 0.45 * mm * scale * (1 - min(confidence, 1.0)) ** 2
                for (_, cam, support, scale, confidence), previous in zip(observations, baseline)
            )
            if ok:
                break
        updated, factor = _safe_fit(current, faces, evidence_fraction * delta)
        after = np.einsum("ij,ijk->ik", bary, updated[ids])
        metrics = {}
        for slot, cam, support, scale, score in observations:
            # These are distances along 32 fixed image directions, in input pixels.
            metrics[slot] = {
                "before_px": round(float(np.mean(abs(_difference(rim, cam, support)))), 3),
                "after_px": round(float(np.mean(abs(_difference(after, cam, support)))), 3),
            }
        diagnostics[side] = {
            "safety_fraction": factor,
            "evidence_fraction": evidence_fraction,
            "views": metrics,
        }
        current = updated
    return current, diagnostics
