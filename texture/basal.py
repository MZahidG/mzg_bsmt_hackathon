"""Reconstruct basal skin and shade unobserved nasal vestibules in surface coordinates."""

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from anatomy import frame
from geometry.nostrils import CHART, SIDES, fit_opening, smoothstep
from geometry.surface import shading_normals

from .atlas import raster_fragments
from .views import _photo
from preprocessing.vision import side_view


def side_view_support(vertices, cam, obs, pixel_mm):
    """Weight a near-side photograph resolving the vestibular wall in its own view."""
    if getattr(obs, "source", "photo") != "photo" or not side_view(obs):
        return {}
    x, up, forward, _ = frame(vertices)
    ray = -cam.rotation.T @ cam.translation - vertices[2]
    ray /= max(1e-9, np.linalg.norm(ray))
    transverse = ray @ x
    quality = (smoothstep((abs(transverse) - 0.24) / 0.27)
               * smoothstep((ray @ forward + 0.10) / 0.36)
               * (1 - smoothstep((ray @ up - 0.12) / 0.28))
               * smoothstep((1 / max(pixel_mm, 0.05) - 0.55) / 0.85))
    return {"left" if transverse > 0 else "right": quality}


def _patch(faces, uv, width, height, nostrils):
    pixels = uv * [width, -height] + [-0.5, height - 0.5]
    center = pixels[94]
    half_x = max(2.0, abs(pixels[327, 0] - pixels[98, 0]) * 0.30)
    upper, lower = pixels[1, 1], pixels[2, 1]
    span = max(2.0, lower - upper)
    lo = np.array([center[0] - 1.4 * half_x, upper - 0.28 * span])
    hi = np.array([center[0] + 1.4 * half_x, lower + 0.28 * span])
    openings = {}
    for name in SIDES:
        side = (nostrils or {}).get(name)
        if side is not None and all(
            key in side for key in ("center_uv", "footprint_axes", "radii_reference_texels")
        ):
            seed = np.asarray(side["center_uv"]) * [CHART, -CHART] + [0, CHART]
            axes, radii = side["footprint_axes"], side["radii_reference_texels"]
        else:
            # Old fixed-topology projects can lack a fitted opening manifest.
            opening = fit_opening(name, [], [])
            seed, axes, radii = opening.center, opening.axes, opening.radii
        openings[name] = (seed, axes, radii)
        # Include the skin outside the shadow cast by the lip of each opening.
        extent = 1.8 * np.linalg.norm(np.asarray(axes) * radii, axis=1)
        scale = np.array([width, height]) / CHART
        lo = np.minimum(lo, (seed - extent) * scale - 0.5)
        hi = np.maximum(hi, (seed + extent) * scale + 0.5)
    lo = np.maximum(0, np.floor(lo)).astype(int)
    hi = np.minimum([width, height], np.ceil(hi)).astype(int)
    h, w = (hi - lo)[::-1]
    y, x = np.mgrid[:h, :w]
    x, y = x + lo[0], y + lo[1]
    # Pigment on the bridge and nasal sill may be interpolated. The measured
    # margin and dark vestibules on either side are independent anatomical regions.
    lateral = abs(x - center[0]) / half_x
    zone = smoothstep((1.05 - lateral) / 0.38)
    zone *= smoothstep((y - upper + 0.05 * span) / (0.21 * span))
    zone *= smoothstep((lower + 0.085 * span - y) / (0.16 * span))
    ref = np.stack(((x + 0.5) * CHART / width, (y + 0.5) * CHART / height), axis=-1)
    opening_coords = {}
    for name, (seed, axes, radii) in openings.items():
        coords = (ref - seed) @ axes / radii
        radius = np.linalg.norm(coords, axis=-1)
        zone *= smoothstep((radius - 1.12) / 0.38)
        opening_coords[name] = coords
    tri = np.zeros((h, w, 3), np.int32)
    bary = np.zeros((h, w, 3), np.float32)
    local = pixels[faces] - lo
    for i in np.flatnonzero((local.max(1) >= 0).all(1) & (local.min(1) < [w, h]).all(1)):
        frag = raster_fragments(local[i], (h, w))
        if frag is not None:
            box, q, r, inside = frag
            tri[box][inside] = faces[i]
            bary[box][inside] = np.column_stack((1 - q[inside] - r[inside], q[inside], r[inside]))
    zone *= bary.sum(2) > 0.99
    return np.s_[lo[1] : hi[1], lo[0] : hi[0]], tri, bary, zone, opening_coords


def _observe(obs, cam, vertices, faces, xyz, normal, skin_cleanup, *, exact=False):
    """Sample at native calibrated resolution and depth-test against the entire head."""
    xy, depth = cam.project(vertices)
    flat_xy, z = cam.project(xyz.reshape(-1, 3))
    projection = flat_xy.reshape(xyz.shape[:2] + (2,)).astype(np.float32)
    # The nasal ROI is small. Rasterize all possibly occluding triangles directly
    # in this source window to avoid the global, downsampled z-buffer's stair steps.
    h, w = obs.rgb.shape[:2]
    lo = np.maximum(0, np.floor(flat_xy.min(0)) - 2).astype(int)
    hi = np.minimum([w, h], np.ceil(flat_xy.max(0)) + 3).astype(int)
    if (hi <= lo).any():
        return None
    p = xy[faces] - lo
    size = hi - lo
    nearest = np.full(tuple(size[::-1]), np.inf, np.float32)
    for i in np.flatnonzero((p.max(1) >= 0).all(1) & (p.min(1) < size).all(1)):
        frag = raster_fragments(p[i], nearest.shape)
        if frag is not None:
            box, q, r, inside = frag
            a, b, c = depth[faces[i]]
            np.minimum(
                nearest[box], 1.0 / ((1 - q - r) / a + q / b + r / c), out=nearest[box], where=inside
            )
    ix, iy = np.rint(projection - lo).astype(int).transpose(2, 0, 1)
    nearest_z = nearest[iy.clip(0, size[1] - 1), ix.clip(0, size[0] - 1)]
    cosine = cam.visibility(xyz.reshape(-1, 3), normal.reshape(-1, 3)).reshape(xyz.shape[:2])
    # A one-pixel depth uncertainty grows with foreshortening. Reject samples
    # which actually land on the front wall of another part of the nose.
    pixel_mm = np.median(depth[:468]) / cam.focal
    dz = z.reshape(cosine.shape)
    allowed = np.clip(1.5 * pixel_mm / np.maximum(cosine, 0.15), 0.55, 2.4)
    depth_support = smoothstep((nearest_z - dz + allowed) / allowed)
    depth_support[~np.isfinite(nearest_z)] = 0
    visibility = np.clip(cosine, 0, 1) * depth_support
    inside = (projection >= 1).all(2) & (projection < np.array([w, h]) - 2).all(2)
    rgb, native, transform = _photo(obs, skin_cleanup)
    color = cv2.remap(rgb, projection, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if native is not None and transform is not None:
        mapped = projection * np.float32(transform[:2]) + np.float32(transform[2:])
        use = (mapped >= 1).all(2) & (mapped < np.array(native.shape[1::-1]) - 2).all(2)
        sharp = cv2.remap(native, mapped, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        color[use] = sharp[use]
        pixel_mm /= float(np.sqrt(np.prod(transform[:2])))
    result = color.astype(np.float32), visibility * inside, pixel_mm
    if exact:
        # A gently grazing but frontmost wall is still recorded at its own
        # measured camera. cos(theta) remains relevant for a free-orbit atlas.
        return (*result, smoothstep((cosine + 0.01) / 0.07) * depth_support * inside)
    return result


def _screened_fill(base, target, strength, active, scale):
    """Solve the discrete screened Laplace equation with photographed Dirichlet boundaries."""
    h, w = active.shape
    ids = np.full((h, w), -1, np.int32)
    y, x = np.nonzero(active)
    ids[y, x] = np.arange(len(x))
    anchor = strength[y, x] / (scale * scale)
    diagonal = np.arange(len(x))
    rows, cols, values = [diagonal], [diagonal], [4 + anchor]
    right = target[y, x] * anchor[:, None]
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        neighbors = ids[y + dy, x + dx]
        unknown = neighbors >= 0
        rows.append(diagonal[unknown])
        cols.append(neighbors[unknown])
        values.append(-np.ones(unknown.sum()))
        right[~unknown] += base[y[~unknown] + dy, x[~unknown] + dx]
    operator = sparse.coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(len(x), len(x))
    ).tocsc()
    result = base.copy()
    result[y, x] = spsolve(operator, right)
    return result


def _restore_floor(patch, radius, support, bottom_support, scale):
    """Extend an observed inner-wall shadow into a brighter, unphotographed floor."""
    floor = (radius < 0.80) & (support < 0.25)
    ring = (radius > 0.67) & (radius < 1.20) & (support > 0.28)
    # A true inferior capture resolves this opening, or the wall has too few
    # samples to constrain its colour. Preserve the existing photographed bake.
    if not floor.any() or ring.sum() < 10 or np.any((radius < 1.12) & (bottom_support > 0.6)):
        return 0
    luma = np.array([0.299, 0.587, 0.114])
    source = patch.astype(np.float64)
    brightness = source @ luma
    low, high = np.percentile(brightness[ring], (3, 16))
    shadow = np.median(source[ring & (brightness >= low) & (brightness <= high)], axis=0)
    shade = float(shadow @ luma)
    if np.median(brightness[floor]) < shade + max(7.0, 0.16 * shade):
        return 0
    # Keep a little of the person's large-scale variation. The drawn boundary
    # comes from the registered mesh and the locally photographed rim.
    local = cv2.GaussianBlur(source, (0, 0), 1.8 * scale)
    target = shadow * (0.91 + 0.12 * smoothstep(radius))[..., None]
    target += 0.16 * (local - np.median(local[floor], axis=0))
    unknown = (radius < 1.04) & (support < 0.48)
    unknown[[0, -1]] = False
    unknown[:, [0, -1]] = False
    if not unknown.any():
        return 0
    solved = _screened_fill(
        source, target.clip(0, 255), 0.42 * smoothstep((0.50 - support) / 0.35), unknown, scale
    )
    mix = smoothstep((brightness - solved @ luma - 0.5) / 5) * unknown
    corrected = np.rint(source + mix[..., None] * (solved - source)).clip(0, 255).astype(np.uint8)
    count = int(np.any(patch != corrected, axis=2).sum())
    patch[:] = corrected
    return count


def _line_vestibule(patch, coords, xyz, normals, valid, evidence, axis, mask):
    """Shade only the recessed wall, using light entering through its own 3D rim."""
    radius = np.linalg.norm(coords, axis=-1)
    wall = (radius < 1.04) & valid
    rim = (radius > 1.03) & (radius < 1.28) & valid
    if rim.sum() < 8 or not wall.any():
        return 0

    # Interpolate the aperture plane at each texel from this person's mesh.
    # Its two fitted axes are in millimetres and allow a tilted, elongated opening.
    design = np.column_stack((np.ones(rim.sum()), coords[rim]))
    plane = np.linalg.lstsq(design, xyz[rim], rcond=None)[0]
    center, axes = plane[0], plane[1:]
    outer = center + coords[wall] @ axes
    # A capture fit may rotate the opening relative to the axis originally
    # used to carve it. Measure the optical depth against its current mouth.
    surface_axis = np.cross(axes[0], axes[1])
    surface_axis /= max(np.linalg.norm(surface_axis), 1e-10)
    surface_axis *= np.sign(surface_axis @ axis)
    depth = np.maximum(0, (outer - xyz[wall]) @ surface_axis)
    span = np.linalg.svd(axes, compute_uv=False)[-1]
    if span < 0.05 or np.percentile(depth, 80) < 0.15:
        return 0

    # Diffuse form factor of the aperture seen by each surface normal. Integrating
    # the spherical polygon gives different light on opposite slopes of the wall.
    angle = np.arange(32) * (2 * np.pi / 32)
    circle = np.column_stack((np.cos(angle), np.sin(angle)))
    ring = center + 1.07 * circle @ axes
    rays = ring[None] - xyz[wall, None]
    rays /= np.maximum(np.linalg.norm(rays, axis=2, keepdims=True), 1e-10)
    following = np.roll(rays, -1, axis=1)
    cross = np.cross(rays, following)
    sine = np.linalg.norm(cross, axis=2)
    arc = np.arctan2(sine, np.sum(rays * following, axis=2))
    vector_area = np.sum(cross * (arc / np.maximum(sine, 1e-10))[..., None], axis=1)
    winding = np.sign(np.cross(axes[0], axes[1]) @ axis)
    cosine_area = np.sum(vector_area * normals[wall], axis=1) * winding
    visibility = np.clip(cosine_area / (2 * np.pi), 0, 1)

    # The photograph of the lip itself already contains an occlusion shadow.
    # Estimate incident colour from adjacent alar skin before applying the
    # cavity's form factor, so the same shadow isn't baked into its floor twice.
    skin = (radius > 1.12) & (radius < 1.73) & valid
    if skin.sum() < 12:
        skin = rim
    rim_unit = coords[skin] / radius[skin, None]
    design = np.column_stack((np.ones(len(rim_unit)), rim_unit))
    colour = patch[skin].astype(float)
    luma = colour @ [0.2126, 0.7152, 0.0722]
    low, high = np.percentile(luma, (30, 85))
    # Reject highlights and downweight dark cast-shadow pixels. Thresholds
    # come from this particular alar surround, including on darker skin.
    margin = max(4., (high - low) * 0.45)
    weight = 0.06 + 0.94 * (
        smoothstep((luma - low + margin) / margin) * smoothstep((high + margin - luma) / margin)
    )
    pigment = np.linalg.lstsq(design * weight[:, None], colour * weight[:, None], rcond=None)[0]
    unit = coords[wall] / np.maximum(radius[wall, None], 0.2)
    shade = np.clip(pigment[0] + unit @ pigment[1:], 0, 255) / 255
    linear = np.where(shade <= 0.04045, shade / 12.92, ((shade + 0.055) / 1.055) ** 2.4)
    # Below the lip, successive wall reflections lose energy. The small bounced
    # component retains colour at the capped end of the reconstructed mesh.
    light = 0.024 + 0.976 * visibility * np.exp(-0.78 * depth / span)
    linear *= light[:, None]
    target = 255 * np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    mix = smoothstep((1.04 - radius[wall]) / 0.22) * (1 - evidence[wall])
    mask[wall] = np.rint(255 * mix).astype(np.uint8)
    original = patch[wall]
    corrected = np.rint(original + mix[:, None] * (target - original)).clip(0, 255).astype(np.uint8)
    patch[wall] = corrected
    return int(np.any(corrected != original, axis=1).sum())


def _refine_bridge(base, colors, support, confidence, density, bottom, zone, scale, inferior_support):
    quality = np.clip(np.asarray(density) / max(density), 0.1, 1) ** 2
    weight = support**4 * quality[:, None, None]
    if any(bottom):
        weight[bottom] *= 1 + 7 * smoothstep((support[bottom] - 0.38) / 0.32)
    photographed = np.sum(np.stack(colors) * weight[..., None], axis=0) / np.maximum(
        weight.sum(axis=0)[..., None], 1e-12
    )
    # A level side photograph looking past the columella can put the edge
    # of its near alar wing on a small visible piece of the inferior bridge.
    # A second view or an inferior view can confirm that edge. Where only
    # one grazing photograph contributes, keep its slowly varying pigment.
    significant = smoothstep((support - 0.16) / 0.43)
    corroborated = np.clip(significant.sum(0) - significant.max(0), 0, 1)
    corroborated = np.maximum(corroborated, smoothstep((inferior_support - 0.20) / 0.36))
    mass = weight.sum(0)
    coarse_mass = cv2.GaussianBlur(mass, (0, 0), 4.5 * scale)
    broad = cv2.GaussianBlur(photographed * mass[..., None], (0, 0), 4.5 * scale)
    broad /= np.maximum(coarse_mass[..., None], 1e-10)
    photographed = broad + corroborated[..., None] * (photographed - broad)
    trust = smoothstep((confidence - 0.22) / 0.47) * (0.26 + 0.74 * corroborated)
    active = zone > 0.015
    active[[0, -1]] = False
    active[:, [0, -1]] = False
    if not active.any():
        return base.astype(np.uint8)
    filled = _screened_fill(base, photographed, trust**2 * 0.55, active, scale)
    resolved = smoothstep((confidence - 0.37) / 0.40) * corroborated
    mixed = filled * (1 - resolved[..., None]) + photographed * resolved[..., None]
    return np.rint(np.clip(base + zone[..., None] * (mixed - base), 0, 255)).astype(np.uint8)


def refine_basal_texture(
    atlas,
    vertices,
    faces,
    uv,
    shots,
    nostrils,
    *,
    skin_cleanup=False,
    lining_only=False,
    lining_mask=None,
):
    """Update the atlas and optionally write lining opacity to a matching uint8 mask."""
    stats = {
        "changed_texels": 0,
        "bottom_photo_used": False,
        "supported_fraction": 0.0,
        "cavity_floor_texels": {},
        "vestibule_source": {},
        "lining_texels": 0,
    }
    if len(vertices) < 468:
        return stats
    h, w = atlas.shape[:2]
    box, tri, bary, zone, coords = _patch(faces, uv, w, h, nostrils)
    if not np.any(zone > 0.5):
        return stats
    base = atlas[box].astype(np.float64)
    n = shading_normals(vertices, faces, uv)
    xyz = np.einsum("hwi,hwij->hwj", bary, vertices[tri])
    normal = np.einsum("hwi,hwij->hwj", bary, n[tri])
    normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-8)
    colors, supports, density, bottom, inferior, side_views = [], [], [], [], [], []
    up = frame(vertices)[1]
    for obs, cam, *_ in shots:
        if obs.slot == "back" or len(obs.landmarks) < 468:
            continue
        sample = _observe(obs, cam, vertices, faces, xyz, normal, skin_cleanup)
        if sample is None:
            continue
        rgb, support, pixel_mm = sample
        # Learn a small local exposure correction from nearby skin already seen by
        # this camera. A fixed skin palette would alter different complexions.
        overlap = (support > 0.65) & (zone > 0.05) & (zone < 0.80)
        if obs.slot != "bottom" and overlap.sum() > 12:
            offset = np.median((base - rgb)[overlap], axis=0).clip(-20, 20)
            rgb += offset
        colors.append(rgb)
        supports.append(support)
        density.append(1 / max(pixel_mm, 0.05))
        side_views.append(side_view_support(vertices, cam, obs, pixel_mm))
        bottom.append(obs.slot == "bottom")
        direction = -cam.rotation.T @ cam.translation - vertices[2]
        sine = -np.dot(direction, up) / max(np.linalg.norm(direction), 1e-6)
        # A level photograph can see part of an alar lip while projecting skin
        # onto the wall behind it. Inferior angle is independent of the slot label.
        # At less than one native pixel per millimetre only a few samples span
        # the aperture, even if the source directly faces its floor.
        sampling = smoothstep((density[-1] - 0.6) / 0.9)
        inferior.append(sampling * smoothstep((sine - 0.17) / 0.20))
    result = atlas[box].copy()
    confidence = np.zeros(zone.shape)
    bottom_support = np.zeros(zone.shape)
    inferior_support = np.zeros(zone.shape)
    if colors:
        support = np.stack(supports)
        confidence = support.max(axis=0)
        inferior_support = (support * np.asarray(inferior)[:, None, None]).max(axis=0)
        if any(bottom):
            bottom_support = support[bottom].max(axis=0)
        if not lining_only:
            result = _refine_bridge(base, colors, support, confidence, density, bottom, zone,
                                    w / 1024, inferior_support)
    # Trust direct inferior observation of each surface. With a resolved bottom
    # capture, retain the entire opening, including its natural shadow boundary.
    evidence = smoothstep((inferior_support - 0.22) / 0.36)
    valid = bary.sum(2) > 0.99
    mask = np.zeros(zone.shape, np.uint8)
    for side, local in coords.items():
        radius = np.linalg.norm(local, axis=-1)
        cavity = (radius < 0.85) & valid
        manifest = (nostrils or {}).get(side, {})
        if cavity.any() and np.mean(evidence[cavity] > 0.80) > 0.30:
            source = "inferior_capture"
            changed = 0
        elif manifest.get("recess_from_base_model_mm", 0) > 0.15 and "modeling_axis" in manifest:
            changed = _line_vestibule(
                result, local, xyz, normal, valid, evidence, manifest["modeling_axis"], mask
            )
            source = "modeled_lining" if np.any(mask[cavity]) else "existing_atlas"
        else:
            changed = _restore_floor(result, radius, confidence, inferior_support, w / 1024)
            source = "interpolated_shadow" if changed else "existing_atlas"
        if source == "modeled_lining":
            # A side photograph often sees the outer wall even when it cannot
            # see or localize the complete oval. Paint that measured surface
            # over the prior, leaving occluded texels and inferior evidence intact.
            angles = np.array([view.get(side, 0.0) for view in side_views])
            if np.any(angles):
                observed = np.asarray(supports) * angles[:, None, None]
                visibility = observed.max(axis=0)
                weight = observed ** 6
                color = np.einsum("nhw,nhwc->hwc", weight, colors) / np.maximum(weight.sum(0)[..., None], 1e-9)
                # The line of sight stops abruptly where the nearer lip occludes
                # the inner wall. A binary cut there bakes a serrated skin-colour
                # band into the common atlas. Taper the shared material *inside*
                # measured coverage; the calibrated photo layer stays sharp.
                sigma = max(0.8, min(manifest["radii_reference_texels"]) * w / CHART * 0.19)
                covered = cv2.GaussianBlur((visibility > 0.10).astype(np.float32), (0, 0), sigma)
                feather = smoothstep((covered - 0.50) / 0.43)
                alpha = (smoothstep((visibility - 0.12) / 0.36) * feather
                         * smoothstep((1.23 - radius) / 0.20) * valid * (1 - evidence))
                result[:] = np.rint(result + alpha[..., None] * (color - result)).clip(0, 255)
                mask[:] = np.rint(mask * (1 - alpha))
        stats["cavity_floor_texels"][side] = changed
        stats["vestibule_source"][side] = source
    if lining_mask is not None:
        lining_mask[box] = mask
    stats["lining_texels"] = int(np.count_nonzero(mask))
    stats["changed_texels"] = int(np.any(result != atlas[box], axis=2).sum())
    stats["supported_fraction"] = round(float(np.mean(confidence[zone > 0.5] > 0.60)), 4)
    if any(bottom):
        stats["bottom_photo_used"] = bool(np.any((bottom_support > 0.6) & (zone > 0.5)))
    atlas[box] = result
    return stats
