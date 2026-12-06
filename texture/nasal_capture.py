"""Reproject the photographed nasal surface after correcting its resting geometry."""

import cv2
import numpy as np

from geometry.nostrils import CHART, smoothstep
from geometry.surface import shading_normals
from .atlas import raster_fragments
from .basal import _observe, side_view_support
from .views import VIEW_SLOTS


def project_nose(atlas, vertices, faces, uv, shots, skin_cleanup, nostrils, rim_fit):
    """Bake observed skin and return per-camera visibility for the aligned view."""
    h, w = atlas.shape[:2]
    pixels = uv * [w, -h] + [-0.5, h - 0.5]
    # This contour surrounds both wings, the lower dorsum, root and the sill.
    hull = cv2.convexHull(np.rint(pixels[[193, 417, 358, 327, 326, 2, 97, 98, 129]]).astype(np.int32))
    x, y, width, height = cv2.boundingRect(hull)
    region = np.s_[y:y + height, x:x + width]
    inside = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(inside, hull - [x, y], 1)
    edge = cv2.distanceTransform(np.pad(inside, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    feather = smoothstep(edge / max(2, width * 0.10))
    triangles = np.zeros((height, width, 3), np.int32)
    bary = np.zeros((height, width, 3), np.float32)
    coords = pixels[faces] - [x, y]
    nearby = (coords.max(1) >= 0).all(1) & (coords.min(1) < [width, height]).all(1)
    for i in np.flatnonzero(nearby):
        fragment = raster_fragments(coords[i], inside.shape)
        if fragment is not None:
            box, q, r, hit = fragment
            triangles[box][hit] = faces[i]
            bary[box][hit] = np.column_stack((1 - q[hit] - r[hit], q[hit], r[hit]))
    valid = bary.sum(2) > 0.99
    xyz = np.einsum("hwi,hwij->hwj", bary, vertices[triangles])
    # Uncovered corners must not enlarge the small depth-buffer window to the
    # world origin. Their vote is zero.
    xyz[~valid] = vertices[4]
    normal = np.einsum("hwi,hwij->hwj", bary, shading_normals(vertices, faces, uv)[triangles])
    normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-8)
    feather *= valid
    yy, xx = np.mgrid[y:y + height, x:x + width]
    chart = (np.stack((xx, yy), axis=-1) + 0.5) * [CHART / w, CHART / h]
    radii = {}
    for side, opening in (nostrils or {}).items():
        if not all(key in opening for key in ("center_uv", "footprint_axes", "radii_reference_texels")):
            continue
        center = np.asarray(opening["center_uv"]) * [CHART, -CHART] + [0, CHART]
        local = (chart - center) @ opening["footprint_axes"] / opening["radii_reference_texels"]
        radii[side] = np.linalg.norm(local, axis=2)
    masks = {}
    weighted = np.zeros_like(xyz)
    total = np.zeros(inside.shape)
    best = np.zeros(inside.shape)
    for obs, cam, *_ in shots:
        if obs.source != "photo" or obs.slot not in VIEW_SLOTS:
            continue
        sample = _observe(obs, cam, vertices, faces, xyz, normal, skin_cleanup, exact=True)
        if sample is None:
            continue
        rgb, incidence, pixel_mm, visible = sample
        side_view = side_view_support(vertices, cam, obs, pixel_mm)
        for side, radius in radii.items():
            if obs.slot not in rim_fit.get(side, {}).get("views", {}):
                # Observing a whole ellipse and directly seeing skin on one wall
                # are distinct. Keep visible near-side colour even when the
                # remaining rim is hidden and its fitted oval was rejected.
                wall = side_view.get(side, 0.0)
                support = np.maximum(smoothstep((radius - 0.82) / 0.26), wall)
                visible *= support
                incidence *= support
                if wall > 0:
                    # A grazing rim occupies more than one texel under GPU
                    # filtering. Extend measured coverage at its own camera
                    # across this small footprint; the portable atlas keeps
                    # the depth-tested support of the underlying surface.
                    pad = int(np.ceil(1.5 * w / CHART))
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1,) * 2)
                    fringe = wall * smoothstep((1.50 - radius) / 0.24)
                    visible += fringe * (cv2.dilate(visible, kernel) - visible)
        vote = incidence ** 8 / max(0.1, pixel_mm) ** 2
        weighted += vote[..., None] * rgb
        total += vote
        best = np.maximum(best, incidence)
        masks[obs.slot] = np.zeros((h, w), np.uint8)
        masks[obs.slot][region] = np.rint(255 * visible * feather)
    blend = feather * smoothstep((best - 0.16) / 0.45)
    observed = weighted / np.maximum(total[..., None], 1e-12)
    old = atlas[region]
    old[:] = np.rint(old + blend[..., None] * (observed - old)).clip(0, 255).astype(np.uint8)
    return masks
