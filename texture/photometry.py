"""Match camera exposure, white balance and broad illumination using the same facial skin patches."""

from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import cv2
import numpy as np

from geometry.surface import normals, template


PHOTOMETRY_VERSION = 1
_SRGB = np.arange(256) / 255
_LINEAR = np.where(_SRGB <= 0.04045, _SRGB / 12.92, ((_SRGB + 0.055) / 1.055) ** 2.4)
_RADIANCE = np.linspace(0, 1, 16385)
_ENCODE = np.rint(255 * np.where(_RADIANCE <= 0.0031308, 12.92 * _RADIANCE,
                                  1.055 * _RADIANCE ** (1 / 2.4) - 0.055)).astype(np.uint8)
_LUMA = np.array([0.2126, 0.7152, 0.0722])


@lru_cache(maxsize=1)
def _patch_faces():
    """Canonical material locations on cheeks, forehead, lower chin and the nasal bridge."""
    base, faces, _ = template()
    x, y, _ = base[faces].mean(axis=1).T
    cheek = (abs(x) > 22) & (abs(x) < 62) & (y > -32) & (y < 10)
    forehead = (abs(x) < 50) & (y > 55) & (y < 77)
    chin = (abs(x) < 31) & (y > -78) & (y < -62)
    bridge = (abs(x) < 9) & (y > 6) & (y < 36)
    skin = faces[cheek | forehead | chin | bridge]
    # Neighboring triangles share the same light measurement. Subsample the
    # dense chart, leaving independent material patches available for checks.
    return skin[np.arange(len(skin)) % 3 != 1]


@dataclass
class Samples:
    log_rgb: np.ndarray
    weight: np.ndarray
    channel_usable: np.ndarray
    coordinates: np.ndarray
    center: np.ndarray
    scale: float


def _sample(ob, cam, vertices, vn):
    tri = _patch_faces()
    points = vertices[tri].mean(axis=1)
    patch_normals = vn[tri].mean(axis=1)
    patch_normals /= np.maximum(np.linalg.norm(patch_normals, axis=1, keepdims=True), 1e-9)
    visible = cam.visibility(points, patch_normals)
    projected = cam.project(vertices)[0]
    xy = projected
    if len(ob.landmarks) >= len(vertices):
        xy = np.asarray(ob.landmarks)[:len(vertices), :2] * ob.rgb.shape[1::-1]
    position = xy[tri].mean(axis=1)
    center = (projected[10] + projected[152]) / 2
    scale = max(np.linalg.norm(projected[10] - projected[152]) / 2, 4.)
    # Local medians withstand isolated highlights, beard stubble and small
    # registration errors while keeping shade gradients much broader than a pore.
    offsets = np.linspace(-1, 1, 5)
    grid = np.stack(np.meshgrid(offsets, offsets), -1).reshape(-1, 2)
    radius = np.clip(0.021 * scale, 0.9, 9.)
    map_xy = np.float32(position[:, None] + grid * radius)
    rgb = cv2.remap(ob.rgb, map_xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    colors = np.median(rgb, axis=1).astype(int)
    interior = ((position >= radius) & (position < ob.rgb.shape[1::-1] - np.array([radius, radius]))).all(1)
    # A phone can saturate only one channel. The two remaining channels still
    # constrain shadow and exposure, without treating clipped colour as a match.
    channel_usable = (colors > 4) & (colors < 249)
    valid = interior & (channel_usable.sum(axis=1) >= 2)
    weight = valid * np.clip((visible - 0.27) / 0.47, 0., 1.)
    coordinates = np.clip((position - center) / scale, -1.2, 1.2)
    return Samples(np.log2(np.maximum(_LINEAR[colors], 0.0006)), weight, channel_usable,
                   coordinates, center, scale)


def _pair(left, right):
    weight = np.sqrt(left.weight * right.weight)
    use = weight > 0.20
    if np.count_nonzero(use) < 9:
        return None
    return use, weight[use], (right.log_rgb - left.log_rgb)[use]


def _design(sample, use):
    pos = sample.coordinates[use]
    intercept = np.broadcast_to(np.eye(3), (len(pos), 3, 3))
    slopes = np.broadcast_to(pos[:, None, :], (len(pos), 3, 2))
    return np.concatenate((intercept, slopes), axis=2)


def _fit(samples, pairs, free, fixed):
    """Robust shared log-radiance fit with one photographic gauge and a very smooth neutral field."""
    blocks = {idx: slice(5 * col, 5 * col + 5) for col, idx in enumerate(free)}
    matrices, targets, weights = [], [], []
    for i, j in pairs:
        pair = _pair(samples[i], samples[j])
        if pair is None:
            continue
        use, w, target = pair
        design = np.zeros((len(w), 3, 5 * len(free)))
        for idx, sign in ((i, 1), (j, -1)):
            patch = _design(samples[idx], use)
            if idx in blocks:
                design[:, :, blocks[idx]] = sign * patch
            else:
                target -= sign * (patch @ fixed[idx])
        matrices.append(design.reshape(-1, design.shape[-1]))
        targets.append(target.ravel())
        usable = samples[i].channel_usable[use] & samples[j].channel_usable[use]
        weights.append((w[:, None] * usable).ravel())
    if not matrices:
        return {}
    A, b, support = np.vstack(matrices), np.concatenate(targets), np.concatenate(weights)
    penalty = np.tile([0.4, 0.4, 0.4, 2.6, 2.6], len(free))
    w = support
    for _ in range(5):
        coeff = np.linalg.solve(A.T @ (w[:, None] * A) + np.diag(penalty), A.T @ (w * b))
        residual = np.abs((A @ coeff - b).reshape(-1, 3)).mean(axis=1)
        w = support * np.repeat(np.minimum(1., 0.13 / np.maximum(residual, 1e-6)), 3)
    result = {}
    for idx in free:
        value = coeff[blocks[idx]].copy()
        # Correct camera colour globally. Only neutral illumination may vary
        # across the image, so this model cannot erase a local red or brown mark.
        exposure = value[:3] @ _LUMA
        value[:3] = np.clip(exposure, -1.65, 1.65) + np.clip(value[:3] - exposure, -0.58, 0.58)
        value[3:] *= min(1., 0.95 / max(np.linalg.norm(value[3:]), 1e-8))
        if np.max(np.abs(value)) < 0.025:
            value.fill(0.)
        result[idx] = value
    return result


def _correct(rgb, model, center, scale, transform=None):
    if not np.any(model):
        return rgb
    # The native crop is a resampled window into the working image. Both use
    # the identical illumination at the same camera ray, including half pixels.
    zoom, offset = (np.ones(2), np.zeros(2)) if transform is None else (
        np.asarray(transform[:2]), np.asarray(transform[2:]))
    h, w = rgb.shape[:2]
    px = ((np.arange(w) - offset[0]) / zoom[0] - center[0]) / scale
    py = ((np.arange(h) - offset[1]) / zoom[1] - center[1]) / scale
    x_gain = np.clip(px, -1.2, 1.2).astype(np.float32) * np.float32(model[3])
    y_gain = np.clip(py, -1.2, 1.2).astype(np.float32) * np.float32(model[4])
    linear = _LINEAR.astype(np.float32)
    global_gain = np.exp2(model[:3]).astype(np.float32)
    out = np.empty_like(rgb)
    for first in range(0, h, 128):
        sl = slice(first, first + 128)
        field = np.clip(y_gain[sl, None] + x_gain[None, :], -0.9, 0.9)
        gain = np.exp2(field)[..., None] * global_gain
        values = np.minimum(linear[rgb[sl]] * gain, 1.)
        out[sl] = _ENCODE[np.rint(values * (len(_ENCODE) - 1)).astype(np.int32)]
    return out


def balance_captures(vertices, observations, cameras):
    """Return working copies radiometrically matched on overlapping visible skin."""
    observations = list(observations)
    core = [i for i, ob in enumerate(observations) if getattr(ob, "source", "photo") == "photo"
            and ob.slot in ("front", "left45", "right45")]
    report = {"version": PHOTOMETRY_VERSION, "method": "overlapping_skin_log_radiance",
              "reference": None, "views": []}
    if len(core) < 2:
        return observations, report
    v = np.asarray(vertices[:468], dtype=float)
    vn = normals(v, template()[1])
    samples = [_sample(ob, cam, v, vn) for ob, cam in zip(observations, cameras)]
    pairs = [(i, j) for i, j in combinations(core, 2) if _pair(samples[i], samples[j]) is not None]
    viable = sorted({idx for pair in pairs for idx in pair})
    if not viable:
        return observations, report
    # A common additive offset in log radiance is unobservable. Solve the
    # required stills symmetrically, then set the shared tone from their robust
    # centre. Choosing one "best" photograph makes the entire face jump when
    # a small exposure change swaps which camera is closest to the others.
    models = _fit(samples, pairs, viable, {})
    coefficients = np.array([models[i][:3] for i in viable])
    spacing = np.mean((coefficients[:, None] - coefficients[None]) ** 2, axis=2)
    # A pair agreeing within normal photographic noise supplies a stronger
    # colour reference than a lone outlier. With three different illuminants
    # the geometric mean gives each original an equal say, continuously.
    agreement = np.exp(-spacing / 0.15 ** 2)
    np.fill_diagonal(agreement, 0.)
    gauge = np.average(coefficients, axis=0, weights=1 + 5 * agreement.sum(axis=1))
    for i in viable:
        models[i][:3] -= gauge
    for i in range(len(observations)):
        if i not in core:
            models.update(_fit(samples, [(i, j) for j in viable], [i], models))
    report["reference"] = "shared_skin"
    report["reference_slots"] = [observations[i].slot for i in viable]
    aligned = []
    for i, ob in enumerate(observations):
        model = models.get(i)
        if model is None or samples[i].weight.sum() < 5:
            aligned.append(ob)
            continue
        working = copy(ob)
        sample = samples[i]
        working.rgb = _correct(ob.rgb, model, sample.center, sample.scale)
        if getattr(ob, "texture_rgb", None) is not None and getattr(ob, "texture_transform", None) is not None:
            working.texture_rgb = _correct(ob.texture_rgb, model, sample.center, sample.scale, ob.texture_transform)
        working.photometry_calibrated = True
        report["views"].append({"slot": ob.slot, "source": getattr(ob, "source", "photo"),
                                "timestamp_s": getattr(ob, "timestamp_s", None),
                                "rgb_gain_stops": model[:3].round(4).tolist(),
                                "image_gradient_stops": model[3:].round(4).tolist()})
        aligned.append(working)
    return aligned, report
