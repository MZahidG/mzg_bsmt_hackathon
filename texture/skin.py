"""Selective attenuation of isolated red colour in a copy of a facial texture source."""

import cv2
import numpy as np


# Dense MediaPipe landmarks. A margin around each hull protects lip colour, eyelids,
# eyebrows, and alar rims even when the long-axis view foreshortens one side.
_PROTECTED = (
    (33, 133, 160, 144, 153, 46, 70, 63, 105, 66, 107, 55),
    (263, 362, 387, 373, 380, 276, 300, 293, 334, 296, 336, 285),
    (61, 185, 40, 37, 0, 267, 270, 409, 291, 375, 405, 314, 17, 84, 181, 146),
    (49, 64, 98, 97, 2, 326, 327, 294, 279, 289, 59, 94, 19),
)


def _skin_region(shape, xy, height):
    face = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(face, cv2.convexHull(xy), 1)
    protected = np.zeros_like(face)
    for group in _PROTECTED:
        cv2.fillConvexPoly(protected, cv2.convexHull(xy[list(group)]), 1)
    pad = max(1, round(height * 0.012))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
    return face & (1 - cv2.dilate(protected, kernel))


def reduce_red_spots(rgb, landmarks):
    """Return RGB and aggregate edit counts; the supplied capture is always preserved.

    The landmark coordinates are normalized to this image. The filter requires dense
    correspondences and edits only compact red outliers relative to their own nearby
    skin. This is a photographic colour treatment, with no inference of skin conditions.
    """
    stats = {"patches": 0, "changed_pixels": 0, "eligible_pixels": 0}
    points = np.asarray(landmarks)
    if points.ndim != 2 or points.shape[0] < 468 or points.shape[1] < 2:
        return rgb, stats
    h, w = rgb.shape[:2]
    points = points[:468, :2] * [w, h]
    if not np.isfinite(points).all():
        return rgb, stats
    xy = np.rint(points).astype(np.int32)
    lo = np.maximum(0, xy.min(axis=0) - 1)
    hi = np.minimum([w, h], xy.max(axis=0) + 2)
    if min(hi - lo) < 32:
        return rgb, stats
    box = np.s_[lo[1] : hi[1], lo[0] : hi[0]]
    crop = rgb[box]
    height = min(float(np.ptp(points[:, 1])), h)
    eligible = _skin_region(crop.shape[:2], (xy - lo).astype(np.int32), height)
    stats["eligible_pixels"] = int(eligible.sum())
    if not stats["eligible_pixels"]:
        return rgb, stats

    # Compute local colour on two source-relative scales. Normalized convolution
    # excludes the background and protected details from the neighbourhood estimate.
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    fine_radius = max(0.65, height * 0.0025)
    base_radius = max(2.4, height * 0.021)
    local = cv2.GaussianBlur(lab, (0, 0), fine_radius)
    support = cv2.GaussianBlur(eligible.astype(np.float32), (0, 0), base_radius)
    base = cv2.GaussianBlur(lab * eligible[:, :, None], (0, 0), base_radius)
    base /= np.maximum(support[:, :, None], 0.001)
    delta = local - base
    redness = delta[:, :, 1]
    # Requiring stronger red than yellow contrast leaves ordinary brown speckles;
    # a minimum peak and compact support reject diffuse warm lighting and blush.
    hot = (redness > 3.1) & (redness > np.maximum(0, delta[:, :, 2]) * 0.9 + 1.5)
    n, components, bounds, _ = cv2.connectedComponentsWithStats((hot & eligible).astype(np.uint8))
    selected = np.zeros(crop.shape[:2], np.uint8)
    for index in range(1, n):
        x, y, width, span, area = bounds[index]
        if (
            area < max(3, height**2 * 0.000022)
            or max(width, span) > max(4, height * 0.057)
            or max(width, span) > 3 * min(width, span)
            or area < width * span * 0.3
        ):
            continue
        part = np.s_[y : y + span, x : x + width]
        members = components[part] == index
        if redness[part][members].max() < 6.0:
            continue
        selected[part][members] = 1
        stats["patches"] += 1
    if not stats["patches"]:
        return rgb, stats

    pad = max(1, round(height * 0.0028))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
    strength = cv2.GaussianBlur(cv2.dilate(selected, kernel).astype(np.float32), (0, 0), fine_radius)
    strength *= eligible * np.clip((redness - 0.7) / 2.6, 0, 1)
    # Correct the small-scale colour excess. Only partially lift a darker spot.
    # High-frequency lightness residuals (pores and fine source texture) remain.
    correction = np.stack(
        [
            np.clip(delta[:, :, 0], -48, 0) * 0.52,
            np.clip(redness, 0, 40) * 0.92,
            np.clip(delta[:, :, 2], -12, 12) * 0.45,
        ],
        axis=-1,
    )
    adjusted = np.rint(np.clip(lab - strength[:, :, None] * correction, 0, 255)).astype(np.uint8)
    edited = (strength > 0.02) & np.any(adjusted != lab, axis=2)
    result = rgb.copy()
    result[box][edited] = cv2.cvtColor(adjusted, cv2.COLOR_LAB2RGB)[edited]
    stats["changed_pixels"] = int(np.count_nonzero(np.any(result[box] != crop, axis=2)))
    return result, stats
