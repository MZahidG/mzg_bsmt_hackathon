"""Change the light already present in a photographic atlas as the skin turns."""

import numpy as np

from geometry.surface import shading_normals
from .atlas import raster_fragments

# Distributed skin samples on both cheeks, the forehead, nasal bridge and sidewalls.
# Avoid the eye, hair, vermilion and nostril interior, which have different reflectance.
SKIN = np.array(
    [
        9,
        67,
        69,
        104,
        108,
        151,
        297,
        299,
        333,
        337,
        8,
        6,
        197,
        195,
        5,
        4,
        122,
        351,
        196,
        419,
        174,
        399,
        3,
        248,
        51,
        281,
        101,
        330,
        117,
        346,
        118,
        347,
        123,
        352,
        147,
        376,
        187,
        411,
        205,
        425,
        50,
        280,
    ]
)


def _linear(srgb):
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def fit_light(v, f, uv, atlas):
    """Robust first-order fit of log luminance to resting skin normals."""
    h, w = atlas.shape[:2]
    coords = np.rint(uv[SKIN] * [w - 1, 1 - h] + [0, h - 1]).astype(int)
    half = max(1, round(w / 440))
    rgb = np.array(
        [
            np.median(
                atlas[max(0, y - half) : y + half + 1, max(0, x - half) : x + half + 1], axis=(0, 1)
            )
            for x, y in coords
        ]
    )
    lum = _linear(rgb / 255) @ [0.2126, 0.7152, 0.0722]
    valid = np.isfinite(lum) & (lum > 0.012) & (lum < 0.96)
    if valid.sum() < 12:
        return [0.0] * 3
    normals = shading_normals(v, f, uv)[SKIN][valid]
    design = np.column_stack([np.ones(len(normals)), normals])
    target = np.log(lum[valid])
    weight = np.ones(len(target))
    for _ in range(5):
        weighted = design.T * weight
        beta = np.linalg.solve(weighted @ design + np.diag([0, 0.35, 0.35, 0.35]), weighted @ target)
        residual = np.abs(target - design @ beta)
        cutoff = max(0.04, 1.6 * np.median(residual))
        weight = np.minimum(1, cutoff / np.maximum(residual, 1e-8))
    # Uncalibrated skin texture conflates reflectance and illumination. Limit its influence.
    direction = beta[1:]
    return (direction / max(1.0, np.linalg.norm(direction) / 0.85)).round(7).tolist()


def edited_texture(base, edited, faces, uv, source, light):
    """Bake only changed triangles' differential shading for portable exports."""
    out = source.copy()
    if light is None or np.array_equal(base, edited):
        return out
    rest = shading_normals(base, faces, uv)
    now = shading_normals(edited, faces, uv)
    gain = np.exp(np.clip((now - rest) @ light, -0.26, 0.26))
    changed = np.max(np.abs(gain[faces] - 1), axis=1) > 1e-6
    if not changed.any():
        return out
    h, w = source.shape[:2]
    pixels = uv * [w - 1, 1 - h] + [0, h - 1]
    multiplier = np.ones((h, w), np.float32)
    for tri in faces[changed]:
        frag = raster_fragments(pixels[tri], (h, w))
        if frag is None:
            continue
        box, q, r, mask = frag
        a, b, c = gain[tri]
        multiplier[box][mask] = a + q[mask] * (b - a) + r[mask] * (c - a)
    active = multiplier != 1
    linear = _linear(source[active] / 255) * multiplier[active, None]
    srgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    out[active] = np.rint(255 * np.clip(srgb, 0, 1)).astype(np.uint8)
    return out
