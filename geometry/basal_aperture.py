"""Restore the supported basal extent of foreshortened, capped nasal openings."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from anatomy import frame, unit
from geometry.alar_capture import _difference, _rim_views, _safe_fit
from geometry.dorsal_capture import _silhouette_faces
from geometry.nostrils import chart, ring_samples, smoothstep
from geometry.quality import intersections
from geometry.surface import laplacian, template
from geometry.tip_capture import _fold, _projected_spokes, _region
from preprocessing.vision import side_view


def _rim(v, loc):
    ids, weights = loc
    return np.einsum("ij,ijk->ik", weights, v[ids])


def _axes(rim, outward, forward):
    _, _, directions = np.linalg.svd(rim - rim.mean(0), full_matrices=False)
    long = directions[0] * np.copysign(1.0, directions[0] @ forward)
    normal = directions[2] * np.copysign(1.0, directions[2] @ outward)
    return np.array([long, np.cross(normal, long), normal])


def _basal_dims(rim, plane):
    p = (rim - rim.mean(0)) @ plane
    _, _, dirs = np.linalg.svd(p, full_matrices=False)
    return np.ptp(p @ dirs.T, axis=0)


def _curve_vestibule(v, faces, uv, opening, axes, free):
    """Roll the alar lip into a tapering, posteriorly curving blind passage."""
    coords = (chart(uv) - chart(np.array([opening["center_uv"]]))[0]) @ opening["footprint_axes"]
    coords /= opening["radii_reference_texels"]
    radius = np.linalg.norm(coords, axis=1)
    local = (radius < 1.40) & (free > 0)
    if not local.any():
        return v, 0.0
    rim = _rim(v, ring_samples(uv, faces, opening))
    _, up, forward, _ = axes
    long, short, normal = _axes(rim, unit(-0.935 * up + 0.355 * forward), forward)
    length, width = np.ptp(rim @ np.stack((long, short)).T, axis=0)
    if min(length, width) < 0.1:
        return v, 0.0
    origin = rim.mean(0)
    # Follow the captured non-planar rim at every angle. Its outer/lateral edge
    # curls over more than the floor where the opening meets the nostril sill.
    r = radius[local]
    theta = np.arctan2(coords[local, 1], coords[local, 0]) % (2 * np.pi)
    sample = theta * len(rim) / (2 * np.pi)
    i = np.floor(sample).astype(int) % len(rim)
    lip = rim[i] + (sample % 1)[:, None] * (rim[(i + 1) % len(rim)] - rim[i])
    spoke = lip - origin
    height = spoke @ normal
    spoke -= height[:, None] * normal
    outward = axes[0] * (1 if opening["side"] == "left" else -1)
    lateral = np.clip(spoke @ outward / (0.5 * width), -1, 1)
    roll = 0.030 + 0.012 * lateral
    # A broad entrance, steep near wall and a narrower deep zone. The back
    # turns away from the entrance instead of presenting a flat disk to view.
    span = np.clip(0.62 * length, 0.95 * width, 1.52 * width)
    depth = PchipInterpolator(
        [0, 0.20, 0.43, 0.62, 0.78, 0.90, 1.01, 1.12, 1.40],
        [1, 0.995, 0.91, 0.74, 0.49, 0.23, 0.025, 0, 0],
    )(r)
    channel = r + 0.19 * np.sin(np.pi * np.minimum(r, 1)) ** 2
    turn = -long * min(0.28 * length, 0.58 * width)
    offset = height * np.minimum(r, 1) - span * depth
    goal = origin + channel[:, None] * spoke + depth[:, None] ** 1.6 * turn + offset[:, None] * normal
    # Preserve the photographed skin tangent all the way around the entrance.
    # Bending its outer annulus onto the passage would show its triangulated
    # silhouette from grazing views, particularly along a nearly vertical wall.
    transition = 1 - smoothstep((r - 0.45) / 0.55)
    delta = np.zeros_like(v)
    delta[local] = (goal - v[local]) * (transition * free[local])[:, None]
    rolled_lip = roll * width * np.exp(-((r - 1.04) / 0.23) ** 2)
    feather = 1 - smoothstep((r - 1.12) / 0.28)
    delta[local] += (rolled_lip * feather * free[local])[:, None] * normal
    mobility = np.zeros(len(v))
    mobility[local] = feather * free[local]
    delta = _preserve_signed_area(v, faces, delta, mobility)
    updated, fraction = _safe_fit(v, faces, delta)
    if fraction < 0.8:
        # A tight fold of photographed alar skin can touch just one sector
        # of the new lip. Pin that contact and taper its neighbors in material
        # space, so the opposite wall and the back of the passage can still bend.
        local_faces = faces[(radius[faces] < 2.2).any(1)]
        contacts = intersections(v + delta, local_faces)
        if contacts:
            blocked = np.unique(local_faces[np.asarray(contacts)].ravel())
            blocked = blocked[np.linalg.norm(delta[blocked], axis=1) > 1e-6]
            if len(blocked):
                distance = cKDTree(coords[blocked]).query(coords)[0]
                weight = smoothstep(distance / 0.48)
                relaxed = _preserve_signed_area(v, faces, weight[:, None] * delta, mobility * weight)
                candidate, safe = _safe_fit(v, faces, relaxed)
                if safe > fraction:
                    return candidate, safe
    return updated, fraction


def _protected_surface(v, f, axes, shots):
    """Pin the contour seen in each calibrated oblique, and the outer wing."""
    width = np.linalg.norm(v[98] - v[327])
    topology = _silhouette_faces(f)
    local = _region(v, axes, width)
    fixed = [4, 1, 2, 94, 98, 327, 48, 278, 45, 275]
    for ob, cam in shots:
        if not side_view(ob):
            continue
        origin, depth, spoke_angles, rays = _projected_spokes(v, cam, axes, width)
        curve = _fold(v, f, topology, local, cam, origin, rays)
        if curve is None or curve[1].sum() < 10:
            continue
        radii, valid, i, j, _ = curve
        fixed.extend(i[valid])
        fixed.extend(j[valid])
        # Silhouette generators change as the wall rotates. Nearby vertices
        # behind the current fold may become a new, protruding outline.
        pixels, _ = cam.project(v)
        xy = pixels - origin
        first = rays[0]
        perpendicular = np.array([-first[1], first[0]])
        perpendicular *= np.sign(rays[1] @ perpendicular)
        angle = np.arctan2(xy @ perpendicular, xy @ first)
        angles = spoke_angles - spoke_angles[0]
        clearance = (
            (np.interp(angle, angles[valid], radii[valid]) - np.linalg.norm(xy, axis=1)) * depth / cam.focal
        )
        on_arc = np.interp(angle, angles, valid, left=0, right=0) > 0.5
        fixed.extend(np.flatnonzero(on_arc & local & (abs(clearance) < 0.028 * width)))

    distance, _ = cKDTree(v[np.unique(fixed)]).query(v)
    return smoothstep(distance / (0.12 * width))


def _preserve_signed_area(v, faces, delta, mobility):
    """Project compressed triangles onto a positive signed-area constraint."""
    active = mobility > 0
    tri = faces[active[faces].any(1)]
    base = v[tri]
    normal = np.cross(base[:, 1] - base[:, 0], base[:, 2] - base[:, 0])
    area = np.linalg.norm(normal, axis=1)
    normal /= np.maximum(area[:, None], 1e-12)
    p = v + delta
    for _ in range(30):
        a, b, c = p[tri].transpose(1, 0, 2)
        area_now = np.einsum("ij,ij->i", np.cross(b - a, c - a), normal)
        deficit = 0.25 * area - area_now
        use = deficit > 1e-8
        if not np.any(use):
            break
        ids = tri[use]
        gb = np.cross((c - a)[use], normal[use])
        gc = np.cross(normal[use], (b - a)[use])
        gradients = np.stack((-gb - gc, gb, gc), axis=1)
        weight = mobility[ids]
        denominator = np.sum(weight * (gradients**2).sum(2), axis=1)
        multiplier = deficit[use] / np.maximum(denominator, 1e-12)
        corrections = (weight * multiplier[:, None])[:, :, None] * gradients
        vertex = ids.ravel()
        total = np.zeros_like(p)
        np.add.at(total, vertex, corrections.reshape(-1, 3))
        count = np.bincount(vertex, minlength=len(p))
        p += total / np.maximum(count[:, None], 1)
    return p - v


def _aperture_map(v, f, uv, opening, axes, scale, reference, shots, free, lap):
    x, up, forward, _ = axes
    basal = unit(-0.935 * up + 0.355 * forward)
    plane = np.column_stack((x, unit(np.cross(basal, x))))
    loc = ring_samples(uv, f, opening)
    rim = _rim(v, loc)
    old = _axes(rim, basal, forward)
    size = np.ptp(rim @ old.T, axis=0)
    # Reuse the person's measured UV footprint on the undeformed face chart.
    # The original approach direction was recorded before any shadow fitting.
    tv, tf, tuv = reference
    ref = _rim(tv, ring_samples(tuv, tf, opening))
    tx, ty, tz, _ = frame(tv)
    reference_basis = _axes(ref, -0.935 * ty + 0.355 * tz, tz)
    ref_size = np.ptp(ref @ reference_basis.T, axis=0) * scale
    local_frame = np.array([tx, ty, tz]).T @ np.array([x, up, forward])
    prior_normal = unit(np.asarray(opening["modeling_axis"]) + 0.32 * reference_basis[2] @ local_frame)
    if prior_normal @ basal < 0.45:
        prior_normal = unit(reference_basis[2] @ local_frame)
    # Lower-level stills frequently see a dark crease where the inner wall turns
    # away. A crease constrains the visible edge but not the full cross-section.
    # Use measured dimensions where consistent, correcting only collapsed axes.
    # The wing and sill supply a second scale when the photographed UV
    # ellipse captures only a narrow interior shadow. Alar length is a weak
    # predictor of nostril length (Rosati et al., PMID 19633635); allow the
    # observed footprint to override it over a broad range.
    posterior, anterior, sill = (98, 239, 97) if opening["side"] == "right" else (327, 459, 326)
    wing = np.linalg.norm(v[anterior] - v[posterior])
    sill_span = np.linalg.norm(v[sill] - v[posterior])
    neutral_long = unit(old[0] - prior_normal * (old[0] @ prior_normal))
    neutral = np.array([neutral_long, np.cross(prior_normal, neutral_long), prior_normal])
    low = np.maximum(0.87 * ref_size[:2], [0.54 * wing, 0.49 * sill_span])
    high = np.maximum(1.25 * ref_size[:2], low)
    desired = np.clip(size[:2], low, high)
    target_transform = old.T @ np.diag([*(desired / size[:2]), 1.0]) @ neutral
    origin = rim.mean(0)
    before = _basal_dims(rim, plane)
    target_ring = (rim - origin) @ target_transform + origin
    target = _basal_dims(target_ring, plane)
    ratio = np.min(before / np.maximum(target, 1e-6))
    strength = float(smoothstep((0.91 - ratio) / 0.36))
    info = {
        "status": "supported_shape",
        "before_ratio": float(before[1] / before[0]),
        "after_ratio": float(before[1] / before[0]),
        "fraction": 0.0,
    }
    has_basal = any(ob.slot == "bottom" for ob, _ in shots)
    if has_basal and "bottom" in opening.get("views", []):
        info["status"] = "measured_bottom"
        return np.zeros_like(v), info
    if strength < 0.025:
        return np.zeros_like(v), info
    views = _rim_views(shots, opening["side"], opening, rim)
    if any(slot == "bottom" for slot, *_ in views):
        info["status"] = "measured_bottom"
        return np.zeros_like(v), info
    # Between the sill and anterior alar lobule lies the unoccluded vestibule.
    # The visible centre is often shifted laterally by foreshortening. Combine
    # the location of those structural endpoints with its calibrated projections.
    inner = 241 if opening["side"] == "right" else 461
    posterior_point = 0.70 * v[sill] + 0.30 * v[posterior]
    anterior_point = 0.50 * (v[anterior] + v[inner])
    target_shift = 0.55 * ((posterior_point + anterior_point) * 0.5 - origin)

    def center_cost(shift):
        errors = [shift - target_shift]
        for _, cam, observed, pixels_per_mm, confidence in views:
            # Center residual from opposing support directions prevents a narrow
            # visible slice from pulling the shape toward the darkest point.
            residual = _difference(target_ring + shift, cam, observed) / pixels_per_mm
            half = len(residual) // 2
            residual = 0.5 * (residual[:half] - residual[half:])
            errors.append(1.35 * np.sqrt(min(confidence / 0.65, 1.0)) * residual / np.sqrt(half / 2))
        return np.concatenate(errors)

    shift = least_squares(
        center_cost,
        np.zeros(3),
        bounds=(-2.1 * scale, 2.1 * scale),
        loss="soft_l1",
        f_scale=0.8 * scale,
        max_nfev=24,
    ).x
    delta = (((v - origin) @ (target_transform - np.eye(3))) + shift) * strength
    material = chart(uv) - chart(np.array([opening["center_uv"]]))[0]
    radius = np.linalg.norm(
        material @ opening["footprint_axes"] / opening["radii_reference_texels"], axis=1
    )
    floor = radius < 0.38
    if np.any(floor):
        center = v[floor].mean(0)
        depth = np.clip((origin - center) @ prior_normal, 0.22 * desired[0], 0.52 * desired[0])
        goal = origin + shift - depth * prior_normal
        correction = (goal - center) * strength - delta[floor].mean(0)
        delta += (1 - smoothstep((radius - 0.30) / 0.78))[:, None] * correction

    # Harmonic extension confines the deformation to the alar surface. The
    # outer wing, columella and measured tip silhouette are Dirichlet anchors.
    # A single deterministic local mesh solve avoids raising adjacent bridge skin.
    side = 1 if opening["side"] == "left" else -1
    width = np.linalg.norm(v[98] - v[327])
    lateral = (v - 0.5 * (v[1] + v[2])) @ x * side
    movable = (radius < 3.55) & (free > 0) & (lateral > 0.055 * width)
    constraints = (radius <= 1.12) & movable
    delta[constraints] *= free[constraints, None]
    delta[~constraints] = 0
    boundary = movable & ~constraints
    if np.any(boundary):
        delta[boundary] = spsolve(lap[boundary][:, boundary].tocsc(), -(lap[boundary] @ delta))
    delta = _preserve_signed_area(
        v, f, delta, movable.astype(float) * (0.45 + 0.55 * smoothstep(radius - 1))
    )
    # Preserve the dark opening's center and its observed silhouette in each
    # calibrated primary view. Limits are local physical image-plane distances.
    rd = _rim(delta, loc)
    for fraction in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0):
        if all(
            np.mean(abs(_difference(rim + fraction * rd, cam, observed)))
            <= np.mean(abs(_difference(rim, cam, observed)))
            + 0.52 * scale * pxmm / np.clip(np.sqrt(confidence / 0.65), 0.4, 1.0)
            for _, cam, observed, pxmm, confidence in views
        ):
            break
    updated, safety = _safe_fit(v, f, fraction * delta)
    after = _basal_dims(_rim(updated, loc), plane)
    info.update(
        status="stabilized" if fraction * safety > 0 else "protected_capture",
        after_ratio=float(after[1] / after[0]),
        fraction=float(fraction * safety * strength),
    )
    return updated - v, info


def fit_basal_apertures(vertices, faces, uv, nostrils, shots):
    """Constrain unobserved basal aperture shape without replacing a photographed rim."""
    current = np.asarray(vertices, dtype=float).copy()
    details = {}
    if not nostrils:
        return vertices, details
    reference = template()
    width = np.linalg.norm(current[98] - current[327])
    prior = reference[0]
    scale = np.sqrt(
        width
        / np.linalg.norm(prior[98] - prior[327])
        * np.linalg.norm(current[4] - current[2])
        / np.linalg.norm(prior[4] - prior[2])
    )
    axes = frame(current)
    shots = [s[:2] for s in shots if getattr(s[0], "source", "photo") == "photo"]
    free = _protected_surface(current, faces, axes, shots)
    lap = laplacian(current, faces).tocsr()
    for side in ("right", "left"):
        op = nostrils.get(side, {})
        if not all(
            k in op for k in ("center_uv", "footprint_axes", "radii_reference_texels", "modeling_axis")
        ):
            continue
        try:
            delta, details[side] = _aperture_map(
                current, faces, uv, {**op, "side": side}, axes, scale, reference, shots, free, lap
            )
        except ValueError:
            continue
        current += delta
    return current.astype(vertices.dtype), details


def fit_vestibular_walls(vertices, faces, uv, nostrils, shots):
    """Fit unobserved vestibules after the captured rim has been stabilized."""
    current = np.asarray(vertices, dtype=float).copy()
    details = {}
    if not nostrils:
        return vertices, details
    axes = frame(current)
    shots = [s[:2] for s in shots if getattr(s[0], "source", "photo") == "photo"]
    bottoms = [s for s in shots if s[0].slot == "bottom"]
    free = _protected_surface(current, faces, axes, shots)
    for side in ("right", "left"):
        op = nostrils.get(side, {})
        if not all(k in op for k in ("center_uv", "footprint_axes", "radii_reference_texels")):
            continue
        try:
            if bottoms and (
                "bottom" in op.get("views", [])
                or _rim_views(bottoms, side, op, _rim(current, ring_samples(uv, faces, op)))
            ):
                details[side] = {"status": "measured_bottom", "fraction": 0.0}
                continue
            current, fraction = _curve_vestibule(current, faces, uv, {**op, "side": side}, axes, free)
        except ValueError:
            continue
        details[side] = {"status": "modeled" if fraction else "protected_capture", "fraction": fraction}
    return current.astype(vertices.dtype), details


def _entry_capture_limit(rim, rim_delta, normal, views):
    """Give a clear view into the entrance precedence over the inferred width."""
    fraction = 1.0
    for _, cam, contour, px_per_mm, confidence in views:
        ray = unit(-cam.rotation.T @ cam.translation - rim.mean(0))
        support = smoothstep((ray @ normal - 0.60) / 0.30) * confidence
        if support < 0.05:
            continue
        before = np.mean(np.abs(_difference(rim, cam, contour)))
        after = np.mean(np.abs(_difference(rim + rim_delta, cam, contour)))
        if after > before:
            fraction = min(fraction, max(0.65, 0.28 * px_per_mm) / (support * (after - before)))
    return fraction


def _round_entry_lip(vertices, faces, uv, opening, free, samples):
    """Fair the inner-to-outer alar turn; pin the floor and the wing beyond the lip."""
    chart_xy = chart(uv) - chart(np.asarray([opening["center_uv"]]))[0]
    radius = np.linalg.norm(chart_xy @ opening["footprint_axes"] / opening["radii_reference_texels"], axis=1)
    weight = smoothstep((radius - 0.40) / 0.38) * (1 - smoothstep((radius - 1.26) / 0.51)) * free
    lap = laplacian(vertices, faces).tocsr()
    out = vertices.copy()
    for _ in range(9):
        delta = lap @ out
        out -= 0.64 * weight[:, None] * delta
    # Mean-curvature flow rounds a lip but also retracts it into the
    # vestibule. Restore its mean height above the pinned floor.
    before = _rim(vertices, samples)
    normal = np.linalg.svd(before - before.mean(0), full_matrices=False)[2][-1]
    height = (before - _rim(out, samples)).mean(0) @ normal
    mass = _rim(np.broadcast_to(weight[:, None], vertices.shape), samples)[:, 0].mean()
    if mass > 0.1:
        out += weight[:, None] * normal * (height / mass)
    update = _preserve_signed_area(vertices, faces, out - vertices, weight)
    return _safe_fit(vertices, faces, update)[0]


def fit_aperture_entries(vertices, faces, uv, nostrils, shots):
    """Recover a full alar entrance when level views show only the inner shadow."""
    if not nostrils:
        return vertices, {}
    current = np.asarray(vertices, dtype=float).copy()
    axes = frame(current)
    x, up, forward, _ = axes
    basal = unit(-0.935 * up + 0.355 * forward)
    shots = [s[:2] for s in shots if getattr(s[0], "source", "photo") == "photo"]
    bottoms = [s for s in shots if s[0].slot == "bottom"]
    free = _protected_surface(current, faces, axes, shots)
    report = {}
    for side in ("right", "left"):
        op = nostrils.get(side, {})
        if not all(k in op for k in ("center_uv", "footprint_axes", "radii_reference_texels")):
            continue
        try:
            samples = ring_samples(uv, faces, op)
            ring = _rim(current, samples)
        except ValueError:
            continue
        views = _rim_views(shots, side, op, ring)
        if bottoms and ("bottom" in op.get("views", []) or any(row[0] == "bottom" for row in views)):
            report[side] = {"status": "measured_bottom"}
            continue
        long, short, normal = _axes(ring, basal, forward)
        plane = np.column_stack((long, short))
        origin = ring.mean(0)
        dims = np.ptp((ring - origin) @ plane, axis=0)
        if dims.min() < 0.15:
            continue
        posterior, anterior, sill = (98, 239, 97) if side == "right" else (327, 459, 326)
        wing = np.linalg.norm(current[anterior] - current[posterior])
        floor_span = np.linalg.norm(current[sill] - current[posterior])
        # Reserve skin for the outer lobule and the sill. Estimate each
        # entrance from its own supporting half of the nose.
        target = np.array([0.68 * wing, 0.66 * floor_span])
        scale = np.clip(target / dims, 1.0, [1.55, 1.68]) - 1
        coordinates = (current - origin) @ plane
        axial = coordinates[:, 0] / (0.5 * dims[0])
        lateral = coordinates[:, 1] / (0.5 * dims[1])
        # The anterior end is supported by the tip dome. The posterior sill
        # has more room for transverse opening; retain any captured asymmetry.
        taper = 1 - 0.22 * np.tanh(1.5 * axial)
        shift = scale[0] * coordinates[:, :1] * long
        shift += (scale[1] * coordinates[:, 1] * taper)[:, None] * short
        # Transport adjacent folds together in physical space. A displacement
        # based on UV distance alone can drive the near wall through the wing.
        extent = np.sqrt(axial**2 + lateral**2 + (((current - origin) @ normal) / dims[1])**2)
        feather = 1 - smoothstep((extent - 1.15) / 1.95)
        side_axis = x * (1 if side == "left" else -1)
        across = (current - 0.5 * (current[1] + current[2])) @ side_axis
        side_weight = smoothstep(across / (0.22 * np.linalg.norm(current[98] - current[327])))
        mobility = feather * side_weight * free
        delta = _preserve_signed_area(current, faces, shift * mobility[:, None], mobility)
        capture_limit = _entry_capture_limit(ring, _rim(delta, samples), normal, views)
        candidate, safety = _safe_fit(current, faces, capture_limit * delta)
        # Leave part of the fitted clearance for subsequent flare, projection
        # and columella edits acting on the same narrow fold.
        edit_reserve = 0.2
        current += (1 - edit_reserve) * (candidate - current)
        current = _round_entry_lip(current, faces, uv, op, free, samples)
        after = np.ptp(_rim(current, samples) @ plane, axis=0)
        report[side] = {"status": "expanded" if safety else "supported_shape",
                        "size_before": dims.tolist(), "size_after": after.tolist(),
                        "fraction": float((1 - edit_reserve) * safety * capture_limit)}
    return current.astype(vertices.dtype), report
