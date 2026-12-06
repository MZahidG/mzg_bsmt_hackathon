"""Local strain of the photographed nostril footprints and their recessed walls."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from geometry.nostrils import chart, ring_samples


# Additional longitudinal and transverse strain per model mm. The broader nasal
# rig supplies translation/rotation. Here the free rim can stretch relative to
# its sill while the cavity keeps its own orientation, size and asymmetry.
_STRAIN = {
    "projection": (0.032, -0.016),
    "hump": (0.026, -0.009),
    "length": (0.012, -0.004),
    "flare": (0, 0.036),
    "base_width": (0, 0.018),
    "tip_width": (0, 0.009),
}


def _rim_axes(centered, forward):
    _, spread, axes = np.linalg.svd(centered, full_matrices=False)
    long, short, normal = axes
    if long @ forward < 0:
        long = -long
    # A nearly circular opening has no stable major axis. Gradually prefer the
    # anterior direction in the opening plane as the two neutral spans coincide.
    anterior = forward - (forward @ normal) * normal
    norm = np.linalg.norm(anterior)
    ratio = spread[0] / max(spread[1], 1e-9)
    if norm > 1e-6 and ratio < 1.4:
        t = np.clip((ratio - 1) / 0.4, 0, 1)
        w = t * t * (3 - 2 * t)
        long = w * long + (1 - w) * anterior / norm
        long /= np.linalg.norm(long)
        short = np.cross(normal, long)
    return axes, long, short


def aperture_modes(v, faces, uv, nostrils, face_count, forward):
    """Unit axial strains, defined continuously through wall, floor and outer skin."""
    modes = np.zeros((2, len(v), 3))
    footprint_radius = np.full(len(v), np.inf)
    facial = faces[faces.max(axis=1) < face_count]
    coords = chart(uv[:face_count])
    for opening in nostrils.values():
        if not all(k in opening for k in ("center_uv", "footprint_axes", "radii_reference_texels")):
            continue
        center = chart(np.array([opening["center_uv"]]))[0]
        local = (coords - center) @ opening["footprint_axes"] / opening["radii_reference_texels"]
        try:
            ids, bary = ring_samples(uv, facial, opening)
        except ValueError:
            continue
        rim = np.einsum("ij,ijk->ik", bary, v[ids])
        middle = rim.mean(axis=0)
        axes, long, short = _rim_axes(rim - middle, forward)
        # Bias the axial origin toward the posterior sill, which already travels
        # with the surrounding base. Most extra extension goes to the free pole.
        # Opposite signs of the short coordinate preserve each side of the rim.
        rim_coords = (rim - middle) @ axes.T
        axial = (rim - middle) @ long
        foot, span = axial.min(), np.ptp(axial)
        if span < 1e-5:
            continue
        r = np.linalg.norm(local, axis=1)
        np.minimum(footprint_radius[:face_count], r, out=footprint_radius[:face_count])
        active = np.flatnonzero(r < 4.5)
        rel = v[active] - middle
        # Transfer across the outer wing in model mm. UV triangles can be highly
        # skewed here, so a texel-distance taper alone can crease the cheek.
        lower, upper = rim_coords.min(0), rim_coords.max(0)
        depth = opening.get("recess_from_base_model_mm", 0.4 * span)
        lower[2] -= depth
        upper[2] += depth
        coords3d = rel @ axes.T
        clearance = np.maximum(np.maximum(lower - coords3d, coords3d - upper), 0)
        outer = np.clip(np.linalg.norm(clearance, axis=1) / (0.85 * span), 0, 1)
        chart_fade = np.clip((r[active] - 2) / 2.5, 0, 1)
        weight = (1 - outer**2 * (3 - 2 * outer)) * (1 - chart_fade**2 * (3 - 2 * chart_fade))
        # Bound extrapolation beyond the poles without a jump in first derivative.
        u = rel @ long - foot
        inside = np.clip(u, 0, span)
        u = inside + 0.3 * span * np.tanh((u - inside) / (0.3 * span)) - 0.15 * span
        # Cap the extra pole-to-pole travel on unusually elongated captures:
        # a projection unit contributes at most 0.032 * 13 model mm of strain.
        modes[0, active] += (weight * u * min(1, 13.0 / span))[:, None] * long
        modes[1, active] += (weight * (rel @ short))[:, None] * short
    return modes, footprint_radius


def transport_wall_fields(vertices, footprint_radius, pinned, scale, tools, brushes=None):
    """Give nearby points on the folded wall a common, locally affine displacement field."""
    active = np.flatnonzero(footprint_radius < 4.5)
    if not len(active):
        return
    # Material coordinates restrict the fit to the two alae. Spatial distances
    # couple opposing wall/rim triangles even when they have different UV parents.
    source = np.flatnonzero(footprint_radius < 6)
    bandwidth = 1.25 * scale
    tree = cKDTree(vertices[source])
    neighbors = tree.query_ball_point(vertices[active], 3.4 * bandwidth)
    column_ids, coefficients = [], []
    for vertex, group in zip(active, neighbors):
        ids = source[group]
        offsets = (vertices[ids] - vertices[vertex]) / bandwidth
        design = np.column_stack((np.ones(len(ids)), offsets))
        gaussian = np.exp(-0.5 * np.sum(offsets**2, axis=1))
        weighted = design.T * gaussian
        # The intercept reproduces translations and first-order stretch, including
        # in a flat patch where the through-surface gradient is undetermined.
        intercept = np.linalg.pinv(weighted @ design, rcond=1e-7)[0] @ weighted
        column_ids.append(ids)
        coefficients.append(intercept)
    row_indices = np.repeat(np.arange(len(active)), [len(ids) for ids in column_ids])
    transport = csr_matrix(
        (np.concatenate(coefficients), (row_indices, np.concatenate(column_ids))),
        shape=(len(active), len(vertices)),
    )
    transition = np.clip((4.5 - footprint_radius[active]) / 2.2, 0, 1)
    transition = transition**2 * (3 - 2 * transition)
    anchor_clearance = cKDTree(vertices[sorted(pinned)]).query(vertices[active])[0]
    for tool in tools:
        clearance = anchor_clearance
        strokes = (brushes or {}).get(tool.get("id"), [])
        if strokes:
            brush_centers = vertices[[stroke["vertex"] for stroke in strokes]]
            clearance = np.minimum(clearance, cKDTree(brush_centers).query(vertices[active])[0])
        free = np.clip(clearance / bandwidth, 0, 1)
        blend = transition * free**2 * (3 - 2 * free)
        for key in ("basis", "weights", "side_weights", "drop_basis"):
            if key not in tool:
                continue
            values = np.array(tool[key])
            weight = blend[:, None] if values.ndim == 2 else blend
            adjusted = values[active] + weight * (transport @ values - values[active])
            if values.ndim == 1:
                adjusted = np.clip(adjusted, 0, 1)
            values[active] = adjusted
            tool[key] = values.round(7).tolist()


def aperture_response(modes, key, gain):
    if modes is None or key not in _STRAIN:
        return None
    longitudinal, transverse = _STRAIN[key]
    return gain * (longitudinal * modes[0] + transverse * modes[1])
