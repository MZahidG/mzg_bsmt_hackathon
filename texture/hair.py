"""Smooth deformations constrained by multi-view head outlines, and photograph-based hair completion."""

import cv2
import numpy as np
from scipy.optimize import least_squares


def silhouette_support(mask, directions):
    # Convex supports at the upper and lateral head (no assumptions about the neck).
    head = (mask["labels"] > 0).astype("uint8")
    contours, _ = cv2.findContours(head, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))[:, 0, :]
    projections = hull @ directions.T
    contact = hull[projections.argmax(0)]
    # A clipped capture has no measurable silhouette at its image border.
    valid = ((contact > 2) & (contact < np.asarray(head.shape[::-1]) - 3)).all(1)
    xy = contact / mask["ratio"] + mask["offset"]
    return np.einsum("ij,ij->i", xy, directions), valid


def scalp_basis(vertices, face_count, ring_size):
    """Bounded outward displacement modes. The facial stitching ring stays fixed."""
    border = vertices[face_count : face_count + ring_size]
    extent = np.maximum(np.ptp(border, axis=0), 1.0)
    middle = (border.max(0) + border.min(0)) / 2
    x = (vertices[:, 0] - middle[0]) / (0.5 * extent[0])
    y = (vertices[:, 1] - middle[1]) / (0.5 * extent[1])
    z = (middle[2] - vertices[:, 2]) / max(np.ptp(vertices[:, 2]), 1.0)
    zone = np.r_[np.zeros(face_count), np.repeat(np.arange(14) / 14, ring_size), 1.0]
    free = np.minimum(1.0, zone * 4.0)
    upper = np.clip((y + 0.42) / 1.3, 0, 1)
    side = np.clip(abs(x), 0, 1)
    amplitudes = np.stack(
        [
            free * upper * (1 - 0.3 * side),  # crown (broad: hair lifts the whole vault)
            free * upper * np.clip(-x, 0, 1),  # left hair volume
            free * upper * np.clip(x, 0, 1),  # right hair volume
            free * side * np.exp(-0.5 * ((y - 0.06) / 0.49) ** 2),  # volume around the ears
            free * np.clip(z, 0, 1),  # posterior depth
            free * upper * np.clip(z + 0.15, 0, 1),  # occipital/crown slope
        ],
        axis=1,
    )
    rays = np.column_stack([x, np.maximum(y + 0.08, -0.35), -np.clip((z + 0.04) * 1.7, 0, 1.3)])
    rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1.0e-6)
    return rays[:, None, :] * amplitudes[:, :, None]


def fit_volume(vertices, face_count, ring, cameras, masks):
    """Fit six bounded volume modes to multiple photograph silhouettes in millimetres."""
    angles = np.deg2rad(np.linspace(10, 170, 21))
    directions = np.stack([np.cos(angles), -np.sin(angles)], axis=1)
    seen = []
    for cam, mask in zip(cameras, masks):
        if mask is None:
            continue
        support = silhouette_support(mask, directions)
        if support is None or support[1].sum() < 6:
            continue
        xy, depth = cam.project(vertices)
        seen.append((cam, support[0][support[1]], directions[support[1]], np.median(depth) / cam.focal))
    if len(seen) < 2:
        return np.zeros(6), {}
    modes = scalp_basis(vertices, face_count, ring)

    def residual(coeffs):
        proposed = vertices + np.einsum("nmc,m->nc", modes, coeffs)
        errors = []
        for cam, target, dirs, mm_per_pixel in seen:
            pixels = cam.project(proposed)[0]
            errors.append(((pixels @ dirs.T).max(0) - target) * mm_per_pixel)
        return np.r_[np.concatenate(errors), 0.9 * coeffs, 0.4 * (coeffs[1] - coeffs[2])]

    baseline = residual(np.zeros(6))[:-7]
    fit = least_squares(
        residual,
        np.zeros(6),
        bounds=([-16, -18, -18, -10, -13, -16], [23, 32, 32, 19, 18, 20]),
        loss="soft_l1",
        f_scale=3.5,
        max_nfev=22,
    )
    after = residual(fit.x)[:-7]
    return fit.x, {
        "volume_silhouette_views": len(seen),
        "volume_support_directions": len(after),
        "median_support_residual_before_model_mm": float(np.median(abs(baseline))),
        "median_support_residual_after_model_mm": float(np.median(abs(after))),
        "volume_coefficients_model_mm": fit.x.round(3).tolist(),
    }


def hair_exemplar(observations, masks, sources):
    """Retrieve one entirely hair-labelled square of the subject for unresolved regions."""
    best = None
    for obs, mask, source in zip(observations, masks, sources):
        if mask is None:
            continue
        hair = (mask["labels"] == 1).astype("uint8")
        if not hair.any():
            continue
        # Pad with background; a cropped image border must never look like a large patch of hair.
        distance = cv2.distanceTransform(np.pad(hair, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        _, radius, _, center = cv2.minMaxLoc(distance)
        if radius < 6:
            continue
        px = (np.asarray(center) / mask["ratio"] + mask["offset"]).round().astype(int)
        r = max(2, int(radius * 0.60 / mask["ratio"]))
        x, y = px
        if min(x, y) < r or x + r >= obs.rgb.shape[1] or y + r >= obs.rgb.shape[0]:
            continue
        patch = obs.rgb[y - r : y + r + 1, x - r : x + r + 1]
        # Select coherent structure, discount smooth saturated highlights and tiny patches.
        grey = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
        std = np.std(grey - cv2.GaussianBlur(grey, (0, 0), max(r * 0.19, 1.2)))
        score = np.sqrt(r) * np.clip(std, 1, 18) * source["quality"]
        if best is None or score > best[0]:
            best = (score, patch * source["gain"], obs.slot)
    if best is None:
        return None, None
    data = cv2.resize(best[1].astype(np.float32), (96, 96), interpolation=cv2.INTER_AREA)
    # Remove the lighting ramp before reusing a patch on the back of the head.
    detail = data - cv2.GaussianBlur(data, (0, 0), 10)
    return np.clip(detail, -48.0, 48.0), best[2]


def synthesize_tile(patch, size=512, window=64, step=24, seed=7):
    """Tileable, non-repeating hair detail built from random pieces of the exemplar.

    Mirroring one small patch makes a kaleidoscope on the back of the head. Here
    windows cut at random places of the (zero-mean) patch are scattered with jitter
    over a wrap-around canvas and blended with a smooth window; dividing by the root
    of the summed squared weights keeps the detail contrast of the photo.
    """
    rng = np.random.default_rng(seed)
    data = np.asarray(patch, np.float32)
    n = data.shape[0]
    window = min(window, n)
    ramp = np.sin(np.linspace(0, np.pi, window)) ** 2
    w2d = np.outer(ramp, ramp).astype(np.float32)
    out = np.zeros((size, size, data.shape[2]), np.float32)
    weight2 = np.zeros((size, size), np.float32)
    idx = np.arange(window)
    for gy in range(0, size, step):
        for gx in range(0, size, step):
            y0, x0 = rng.integers(0, n - window + 1, 2)
            piece = data[y0 : y0 + window, x0 : x0 + window]
            if rng.random() < 0.5:
                piece = piece[:, ::-1]  # left/right only: hair keeps falling downwards
            oy, ox = (gy + rng.integers(-step // 2, step // 2 + 1)) % size, (gx + rng.integers(-step // 2, step // 2 + 1)) % size
            rows, cols = (oy + idx) % size, (ox + idx) % size
            out[np.ix_(rows, cols)] += piece * w2d[..., None]
            weight2[np.ix_(rows, cols)] += w2d**2
    out /= np.sqrt(np.maximum(weight2, 1e-6))[..., None]
    # Scattered pieces read busier than one coherent photo patch: soften them a little.
    return 0.7 * (out - out.mean(axis=(0, 1)))


def sample_exemplar(patch, xyz, vn, scale):
    """Object-space triplanar sampling keeps the hair detail continuous around the UV pole."""
    if patch is None:
        return np.zeros_like(xyz)
    patch = synthesize_tile(patch)

    def mirror(x):  # the synthesized tile wraps around seamlessly
        return (x % patch.shape[0]).astype(np.float32)

    axes = ((2, 1), (0, 2), (0, 1))
    weight = np.maximum(abs(vn) ** 3, 1.0e-8)
    weight /= weight.sum(1, keepdims=True)
    colors = np.zeros_like(xyz)
    # cv2.remap cannot address an output dimension above 32767.
    for start in range(0, len(xyz), 16000):
        end = min(start + 16000, len(xyz))
        points = xyz[start:end] / max(scale, 0.01) * 2.2
        for i, (a, b) in enumerate(axes):
            x = mirror(points[:, a] + 0.22 * points[:, b] + i * 37)
            y = mirror(-points[:, b] + i * 19)
            sample = cv2.remap(patch, x[:, None], y[:, None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[:, 0]
            colors[start:end] += sample * weight[start:end, i, None]
    return colors
