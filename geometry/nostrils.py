"""Fit the two alar openings from visible photo shadows and model a capped vestibule.

The photographs constrain the opening's footprint. The unseen interior depth is
a bounded geometric prior, kept separate in the result manifest.
"""

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from scipy.optimize import minimize

from .quality import intersections

from .surface import normals, template

# Chart units are texels in a reference 1024-pixel atlas; input/export resolution
# may vary. Each seed is on the inferior alar surface, well away from the lips.
SIDES = {"right": (79, 166), "left": (309, 392)}
OPENING_SCALE = 1.1
CHART = 1023.0


def chart(uv):
    return np.column_stack((uv[:, 0], 1 - uv[:, 1])) * CHART


def ring_samples(uv, faces, opening):
    """Barycentric locations of 72 material points around a fitted rim."""
    center = chart(np.array([opening["center_uv"]]))[0]
    theta = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    circle = np.column_stack((np.cos(theta), np.sin(theta)))
    ellipse = (circle * opening["radii_reference_texels"]) @ np.array(opening["footprint_axes"]).T + center
    triangles = chart(uv)[faces]
    low, high = triangles.min(1) - 1e-5, triangles.max(1) + 1e-5
    near = ((low <= ellipse.max(axis=0)) & (high >= ellipse.min(axis=0))).all(axis=1)
    triangles, faces, low, high = triangles[near], faces[near], low[near], high[near]

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    a, b = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    determinant = cross(a, b)
    valid = abs(determinant) > 1e-12
    points = ellipse[:, None, :]
    delta = points - triangles[valid, 0]
    q, r = cross(delta, b[valid]) / determinant[valid], cross(a[valid], delta) / determinant[valid]
    contains = ((low[valid] <= points) & (points <= high[valid])).all(axis=2)
    contains &= np.minimum(np.minimum(q, r), 1 - q - r) >= -1e-5
    if not contains.any(axis=1).all():
        raise ValueError("A rim sample falls outside the reconstructed facial chart.")
    i, j = np.arange(len(ellipse)), contains.argmax(axis=1)
    q, r = q[i, j], r[i, j]
    return faces[valid][j], np.column_stack((1 - q - r, q, r))


@dataclass
class Opening:
    center: np.ndarray
    axes: np.ndarray
    radii: np.ndarray
    views: list


@lru_cache(maxsize=2)
def sample_patch(side):
    """Barycentric coordinates in the original facial chart for a small nasal ROI."""
    from texture.atlas import raster_fragments

    _, faces, uv = template()
    tex = chart(uv)
    seed = tex[list(SIDES[side])].mean(axis=0)
    lower = np.floor(seed).astype(int) - 19
    height, width = 39, 39
    yy, xx = np.mgrid[:height, :width]
    coords = np.stack((xx + lower[0], yy + lower[1]), axis=-1)
    roi = (((coords - seed) / [17, 14]) ** 2).sum(axis=-1) < 1
    ids = np.zeros_like(xx)
    bary = np.zeros((height, width, 3))
    triangles = tex[faces] - lower
    for i in np.flatnonzero((triangles.max(1) >= 0).all(1) & (triangles.min(1) < width).all(1)):
        frag = raster_fragments(triangles[i], (height, width))
        if frag is None:
            continue
        box, q, r, inside = frag
        ids[box][inside] = i
        bary[box][inside] = np.stack([1 - q - r, q, r], axis=-1)[inside]
    return coords, faces[ids], bary, roi & (bary.sum(-1) > 0.99), seed


def photo_opening(source, patch):
    coords, triangles, bary, roi, seed = patch
    xy = np.einsum("hwij,hwi->hwj", source["xy"][triangles], bary).astype(np.float32)
    scale = source["scale"]
    depth = 1 / np.sum(bary / np.maximum(source["depth"][triangles], 1), axis=-1).clip(1e-5)
    facing = (source["visible"][triangles] * bary).sum(axis=-1)
    h, w = source["rgb"].shape[:2]
    buffer = source["zbuf"]
    ix, iy = np.rint(xy * scale).astype(int).transpose(2, 0, 1)
    visible = (
        roi
        & (facing > 0.12)
        & (depth <= buffer[iy.clip(0, buffer.shape[0] - 1), ix.clip(0, buffer.shape[1] - 1)] + 2)
    )
    visible &= (xy[..., 0] > 1) & (xy[..., 0] < w - 2) & (xy[..., 1] > 1) & (xy[..., 1] < h - 2)
    if visible.sum() < 0.6 * roi.sum():
        return None
    gray = cv2.cvtColor(cv2.remap(source["rgb"], xy, None, cv2.INTER_LINEAR), cv2.COLOR_RGB2GRAY).astype(
        float
    )
    lo, hi = np.percentile(gray[visible], [18, 68])
    if hi - lo < max(14.0, 0.14 * hi):
        return None
    strength = np.maximum(0, lo + 0.27 * (hi - lo) - gray) * visible
    count, labels, areas, _ = cv2.connectedComponentsWithStats((strength > 0).astype(np.uint8), 8)
    best = None
    for label in range(1, count):
        if not 12 <= areas[label, cv2.CC_STAT_AREA] <= 0.5 * roi.sum():
            continue
        weight = strength * (labels == label)
        mass = weight.sum()
        center = np.sum(coords * weight[..., None], axis=(0, 1)) / mass
        proximity = np.linalg.norm((center - seed) / [17, 14])
        if proximity > 0.8:
            continue
        diff = coords - center
        covariance = np.einsum("hwi,hwj,hw->ij", diff, diff, weight) / mass
        eigen = np.linalg.eigvalsh(covariance)
        if eigen[0] < 1 or eigen[1] > 100:
            continue
        score = mass * (1 - 0.55 * proximity)
        if best is None or score > best[0]:
            angle = float(np.median(facing[weight > 0]))
            best = score, center, covariance, angle * angle * (hi - lo) / max(30, hi)
    return None if best is None else best[1:]


def fit_opening(side, sources, slots):
    patch = sample_patch(side)
    seed = patch[-1]
    # Alar axis runs diagonally towards the columella in the unwrapped UV chart.
    angle = np.deg2rad(-29 if side == "right" else 29)
    axis = np.array([np.cos(angle), np.sin(angle)])
    prior = np.eye(2) * (4.9**2) + np.outer(axis, axis) * (9.0**2 - 4.9**2)
    evidence = []
    for source, slot in zip(sources, slots):
        m = photo_opening(source, patch)
        if m is not None:
            evidence.append((slot, *m))
    if evidence:
        centers = np.array([e[1] for e in evidence])
        weights = np.array([e[3] for e in evidence])
        med = np.median(centers, axis=0)
        weights /= 1 + (np.linalg.norm(centers - med, axis=1) / 5) ** 2
        center = 0.88 * np.average(centers, axis=0, weights=weights) + 0.12 * seed
        cov = 0.8 * 4.7 * np.average([e[2] for e in evidence], axis=0, weights=weights) + 0.2 * prior
    else:
        center, cov = seed, prior
    eigen, axes = np.linalg.eigh(cov)
    # Photos only show the dark core of a nostril; the anatomical opening around it is
    # a little larger; the bound keeps the alar dome silhouette unchanged.
    radii = np.clip(OPENING_SCALE * np.sqrt(eigen), [3.8, 7.2], [12.0, 21.0])
    return Opening(center, axes, radii, [e[0] for e in evidence])


def split_near_openings(vertices, faces, uv, levels=None):
    """Conforming midpoint refinement; unmarked edges are identical on both sides."""
    seeds = np.array([sample_patch(side)[-1] for side in SIDES])
    for _ in range(5):
        t = chart(uv)
        local = np.linalg.norm(t[:, None] - seeds[None], axis=2).min(axis=1) < 29
        use = local[faces].any(axis=1)
        candidates = faces[use]
        sides = np.sort(candidates[:, [[0, 1], [1, 2], [2, 0]]], axis=2)
        midpoints = t[sides].mean(axis=2)
        close = np.linalg.norm(midpoints[:, :, None] - seeds, axis=3).min(axis=2) < 25
        split = close & (np.linalg.norm(t[sides[:, :, 1]] - t[sides[:, :, 0]], axis=2) > 2.6)
        if not split.any():
            break
        edges = np.unique(sides[split], axis=0)
        if levels is not None:
            levels.append(edges.astype(np.int32))
        lookup = {tuple(e): len(vertices) + j for j, e in enumerate(edges)}
        vertices = np.vstack((vertices, vertices[edges].mean(axis=1)))
        uv = np.vstack((uv, uv[edges].mean(axis=1)))
        updated = []
        for tri, tri_edges in zip(candidates, sides):
            mid = [lookup.get(tuple(edge)) for edge in tri_edges]
            bits = [i for i, k in enumerate(mid) if k is not None]
            if not bits:
                updated.append(tri)
            elif len(bits) == 3:
                a, b, c = tri
                ab, bc, ca = mid
                updated.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
            elif len(bits) == 1:
                i = bits[0]
                a, b, c = np.roll(tri, -i)
                m = mid[i]
                updated.extend(((a, m, c), (m, b, c)))
            else:
                i = next(i for i in range(3) if mid[i] is None)
                a, b, c = np.roll(tri, -i)
                bc, ca = mid[(i + 1) % 3], mid[(i + 2) % 3]
                updated.extend(((c, ca, bc), (a, b, ca), (b, bc, ca)))
        faces = np.vstack((faces[~use], np.asarray(updated, dtype=np.int32)))
    return vertices, faces, uv


def radius(coords, opening):
    return np.linalg.norm((coords - opening.center) @ opening.axes / opening.radii, axis=-1)


def smoothstep(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def safe_axis(rest, faces, movement, outward):
    """Closest inward direction that keeps adjacent triangles oriented and apart."""
    active = np.abs(movement) > 1e-6
    affected = faces[active[faces].any(axis=1)]
    a, b, c = rest[affected].transpose(1, 0, 2)
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    da = movement[affected[:, 1]] - movement[affected[:, 0]]
    db = movement[affected[:, 2]] - movement[affected[:, 0]]
    # Relative signed area after translation by m_i * direction is exactly
    # 1 + gradient @ direction. Solve the convex 3D least-change problem.
    gradient = (np.cross(ac, n) * da[:, None] + np.cross(n, ab) * db[:, None]) / np.maximum(
        (n * n).sum(1)[:, None], 1e-15
    )
    direction = outward.copy()
    if np.min(gradient @ direction) < -0.88:
        constraint = {"type": "ineq", "fun": lambda d: 0.88 + gradient @ d, "jac": lambda d: gradient}
        result = minimize(
            lambda d: 0.5 * np.sum((d - outward) ** 2),
            np.zeros(3),
            jac=lambda d: d - outward,
            constraints=constraint,
            method="SLSQP",
            options={"ftol": 1e-8, "maxiter": 50},
        )
        direction = (
            result.x if result.success else direction * 0.88 / max(0.88, -np.min(gradient @ direction))
        )
    candidate = rest + movement[:, None] * direction
    moved = np.vstack((rest[active], candidate[active]))
    tri = candidate[faces]
    subset = (tri.min(1) <= moved.max(0)).all(1) & (tri.max(1) >= moved.min(0)).all(1)
    local = faces[subset]
    for _ in range(5):
        if not intersections(candidate, local):
            return direction
        direction *= 0.5
        candidate = rest + movement[:, None] * direction
    return np.zeros(3)


def shape_vestibules(vertices, faces, uv, atlas, sources, slots, levels=None):
    openings = {s: fit_opening(s, sources, slots) for s in SIDES}
    vertices, faces, uv = split_near_openings(vertices, faces, uv, levels)
    rest = vertices.copy()
    vn = normals(rest, faces)
    coords = chart(uv)
    details = {}
    confidence_cap = np.ones(len(vertices))
    unit_scale = np.clip(np.linalg.norm(rest[98] - rest[327]) / 28.0, 0.65, 1.5)
    medial_point, tip_point = coords[2], coords[1]
    for side, opening in openings.items():
        r = radius(coords, opening)
        # Real nostrils are teardrop-shaped: they narrow towards the tip. Their thick
        # rim is the ala on the lateral side; medially the columella drops straight in.
        offset = coords - opening.center
        heading = offset / np.maximum(np.linalg.norm(offset, axis=1, keepdims=True), 1e-9)
        to_tip = tip_point - opening.center
        to_tip /= max(np.linalg.norm(to_tip), 1e-9)
        medial = medial_point - opening.center
        medial -= (medial @ to_tip) * to_tip
        medial /= max(np.linalg.norm(medial), 1e-9)
        r = r * (1 + 0.16 * np.clip(heading @ to_tip, 0, 1) ** 2)
        alar = smoothstep((0.35 - heading @ medial) / 0.9)
        core = r < 0.76
        outward = vn[core].mean(axis=0)
        outward /= max(np.linalg.norm(outward), 1e-9)
        # Smooth, blind-ended lumen with a rounded soft-tissue lip. A fixed axis
        # keeps neighboring wall samples from converging onto each other.
        lip = 0.42 * unit_scale * alar * np.exp(-(((r - 1.12) / 0.24) ** 2))
        recess = 4.0 * unit_scale * (1 - smoothstep((r - 0.22) / 0.80))
        movement = (lip - recess) * (1 - smoothstep((r - 1.31) / 0.23))
        direction = safe_axis(vertices, faces, movement, outward)
        vertices += movement[:, None] * direction
        applied = float(np.linalg.norm(direction))
        confidence_cap = np.minimum(confidence_cap, 0.18 + 0.82 * smoothstep((r - 0.45) / 0.65))
        # Baked ambient occlusion in the covered interior retains the person's
        # photograph texture, including chroma. The external skin is untouched.
        h, w = atlas.shape[:2]
        half = 1.55 * opening.radii.max()
        lo = np.maximum(np.floor((opening.center - half) * [w - 1, h - 1] / CHART).astype(int), 0)
        hi = np.minimum(
            np.ceil((opening.center + half) * [w - 1, h - 1] / CHART).astype(int) + 1, [w, h]
        )
        y, x = np.mgrid[lo[1] : hi[1], lo[0] : hi[0]]
        rad = radius(np.stack((x / (w - 1) * CHART, y / (h - 1) * CHART), axis=-1), opening)
        tile = atlas[lo[1] : hi[1], lo[0] : hi[0]]
        # Well-exposed photographic cavities already contain their own occlusion.
        # Compare with this person's adjacent rim before adding any interior shade.
        luminance = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
        inner = luminance[rad < 0.55]
        rim = luminance[(rad > 1.05) & (rad < 1.38)]
        shade = 0.0
        if len(inner) and len(rim):
            ratio = np.median(inner) / max(np.median(rim), 1.0)
            shade = float(0.18 * smoothstep((ratio - 0.53) / 0.40))
        ao = 1 - shade * (1 - smoothstep((rad - 0.17) / 0.88))
        tile[:] = np.rint(tile * ao[..., None]).astype(np.uint8)
        details[side] = {
            "opening_source": "photographic_shadow" if opening.views else "anatomical_prior",
            "interior_shading_fraction": shade,
            "views": opening.views,
            "center_uv": (opening.center / [CHART, -CHART] + [0, 1]).tolist(),
            "radii_reference_texels": opening.radii.tolist(),
            "depth_source": "bounded_anatomical_prior",
            "recess_from_base_model_mm": float(-movement.min() * applied),
            "rim_from_base_model_mm": float(lip.max() * applied),
            "cavity_vertices": int(np.sum(r < 1.0)),
            "modeling_axis": (direction / max(applied, 1e-9)).tolist(),
            "footprint_axes": opening.axes.tolist(),
        }
    return vertices, faces, uv, confidence_cap, details
