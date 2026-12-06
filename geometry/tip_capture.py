"""Fit the neutral tip and infratip lobule to photographic contour arcs."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial import cKDTree

from anatomy import frame
from geometry.dorsal_capture import _crossing, _profile_error, _silhouette_faces
from geometry.nostrils import ring_samples, smoothstep
from preprocessing.vision import profile_direction, side_view


@dataclass
class Arc:
    observation: object
    camera: object
    side: int
    yaw: float
    origin: np.ndarray
    rays: np.ndarray
    measured: np.ndarray
    radius: np.ndarray
    use: np.ndarray
    reliability: np.ndarray
    mm_per_pixel: float


def _fold(v, f, topology, local, cam, origin, rays):
    """Intersect spokes with visible-fold edges on the forward nasal surface."""
    edge, index, count = topology
    triangle = v[f]
    normal = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    center = -cam.rotation.T @ cam.translation
    front = np.einsum("ij,ij->i", normal, center - triangle[:, 0]) > 0
    vote = np.bincount(index, weights=np.repeat(front, 3), minlength=len(edge))
    usable = (vote > 0) & (vote < count) & local[edge].all(1)
    if not usable.any():
        return None
    i, j = edge[usable].T
    xy, depth = cam.project(v)
    tangent = xy[j] - xy[i]
    # Use signed distances to each ray to find the two bracketing vertices.
    normal = np.column_stack((-rays[:, 1], rays[:, 0]))
    a = (xy[i] - origin) @ normal.T
    b = tangent @ normal.T
    t = -a / np.where(abs(b) > 1e-8, b, np.inf)
    radius = (xy[i] - origin) @ rays.T + t * (tangent @ rays.T)
    ok = (t >= 0) & (t <= 1) & (radius > 0) & (abs(b) > 1e-8)
    valid = ok.any(0)
    selected = np.argmax(np.where(ok, radius, -np.inf), axis=0)
    k = np.arange(len(rays))
    ii, jj, t = i[selected], j[selected], t[selected, k]
    t = np.where(valid, t, 0)
    wa, wb = (1 - t) / depth[ii], t / depth[jj]
    blend = wb / np.maximum(wa + wb, 1e-12)
    return radius[selected, k], valid, ii, jj, blend


def _search(image, points, rays, pixels_per_mm):
    """Follow a smooth skin-to-surround edge through the turn underneath the apex."""
    sigma = np.clip(0.36 * pixels_per_mm, 0.65, 3.5)
    step = np.clip(0.15 * pixels_per_mm, 0.28, 0.9)
    radius = max(6, 7.5 * pixels_per_mm)
    shifts = np.arange(-radius, radius + step / 2, step)
    coords = points[:, None] + shifts[None, :, None] * rays[:, None]
    pad = int(np.ceil(6 * sigma))
    lo = np.maximum(0, np.floor(coords.min((0, 1))).astype(int) - pad)
    hi = np.minimum(image.shape[1::-1], np.ceil(coords.max((0, 1))).astype(int) + pad + 1)
    if np.any(hi <= lo):
        return None
    raw = cv2.cvtColor(image[lo[1] : hi[1], lo[0] : hi[0]], cv2.COLOR_RGB2LAB)
    lab = cv2.GaussianBlur(raw.astype(np.float32), (0, 0), sigma)
    indices = (coords - lo).astype(np.float32)

    def sample(distance):
        return cv2.remap(
            lab,
            np.float32(indices + distance * sigma * rays[:, None]),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    inside, outside = sample(-1.4), sample(1.4)
    contrast = np.linalg.norm((inside - outside) * [0.56, 1.40, 1.14], axis=2)
    wider = np.linalg.norm((sample(-3.0) - sample(3.0)) * [0.56, 1.40, 1.14], axis=2)
    signal = np.minimum(contrast, wider)
    reward = np.minimum(signal, 45) / 7
    cost = -reward + 0.62 * (shifts / radius) ** 2
    transition = 0.62 * (np.subtract.outer(shifts, shifts) / max(0.65, 0.5 * pixels_per_mm)) ** 2
    parents = np.zeros_like(cost, dtype=int)
    total = cost[0]
    for k in range(1, len(cost)):
        options = total[:, None] + transition
        parents[k] = options.argmin(0)
        total = cost[k] + options[parents[k], np.arange(len(shifts))]
    path = np.zeros(len(rays), int)
    path[-1] = total.argmin()
    for k in range(len(path) - 1, 0, -1):
        path[k - 1] = parents[k, path[k]]
    offsets = shifts[path]
    strength = signal[np.arange(len(path)), path]
    actual = points + offsets[:, None] * rays
    in_frame = ((actual >= 2 * sigma) & (actual < np.array(image.shape[1::-1]) - 2 * sigma)).all(1)
    valid = in_frame & (abs(offsets) < radius - step) & (strength > 5.0)
    return offsets, strength, valid


def _region(v, axes, span):
    delta = (v - v[4]) @ np.array(axes[:3]).T / span
    return (abs(delta[:, 0]) < 0.54) & (delta[:, 2] > -0.56) & (delta[:, 1] > -0.54) & (delta[:, 1] < 0.86)


def _projected_spokes(v, cam, axes, span):
    _, up, forward, _ = axes
    # The fixed image-space origin stays behind the apex throughout the fit.
    center = 0.48 * v[4] + 0.52 * v[1] - 0.25 * span * forward
    screen, depth = cam.project(np.stack((center, center + up, center + forward)))
    down = screen[0] - screen[1]
    down /= np.linalg.norm(down)
    lateral = np.array([down[1], -down[0]])
    lateral *= np.sign((screen[2] - screen[0]) @ lateral)
    angles = np.deg2rad(np.linspace(-52, 112, 57))
    rays = np.cos(angles)[:, None] * lateral + np.sin(angles)[:, None] * down
    return screen[0], depth[0], angles, rays


def _profile_like(ob):
    """A 90 degree slot, or a free-angle photo turned to the side."""
    return ob.slot in ("left90", "right90") or (str(ob.slot).startswith("extra") and side_view(ob))


def _observe(v, faces, topology, local, axes, span, ob, cam):
    profile = profile_direction(ob) is not None
    if getattr(ob, "source", "photo") != "photo" or (len(ob.landmarks) < 468 and not profile):
        return None
    x, up, forward, _ = axes
    toward = -cam.rotation.T @ cam.translation - v[4]
    yaw = np.rad2deg(np.arctan2(toward @ x, toward @ forward))
    if not 31 < abs(yaw) < 106 or abs(toward @ up) > 0.43 * np.linalg.norm(toward):
        return None
    origin, depth, angles, rays = _projected_spokes(v, cam, axes, span)
    curve = _fold(v, faces, topology, local, cam, origin, rays)
    if curve is None:
        return None
    radii, valid = curve[:2]
    if valid.sum() < len(rays) // 2:
        return None
    inferred = np.interp(angles, angles[valid], radii[valid])
    points = origin + inferred[:, None] * rays
    mm_per_pixel = float(depth / cam.focal)
    if span / mm_per_pixel < 19:
        return None
    image = ob.rgb
    native = getattr(ob, "texture_rgb", None)
    transform = getattr(ob, "texture_transform", None)
    ray_scale = np.ones(len(rays))
    directions = rays
    if native is not None and transform is not None:
        scaled = points * transform[:2] + transform[2:]
        border = 9 * max(transform[:2]) / mm_per_pixel
        if (scaled.min(0) > border).all() and (scaled.max(0) + border < native.shape[1::-1]).all():
            image, points = native, scaled
            directions = rays * transform[:2]
            ray_scale = np.linalg.norm(directions, axis=1)
            directions /= ray_scale[:, None]
    found = _search(image, points, directions, ray_scale.mean() / mm_per_pixel)
    if found is None:
        return None
    offsets, strength, matched = found
    use = matched & valid
    measured = radii + offsets / ray_scale
    arc_xy = np.column_stack((np.cos(angles), np.sin(angles))) * measured[:, None]
    tangent = np.gradient(arc_xy, axis=0)
    toward_base = -tangent[:, 0] / np.maximum(np.linalg.norm(tangent, axis=1), 1e-8)
    # A cheek edge runs down past the nose. A bright patch of cheek followed by
    # an unrelated shadow below the nostril can mimic a short, pinched dome
    # if a search is allowed to jump between them. Require one photographed
    # component that starts on the foredome and visibly turns back toward the
    # base. Do not extrapolate across a longer occlusion at the columella.
    hits = np.flatnonzero(use)
    for component in np.split(hits, np.flatnonzero(np.diff(hits) > 3) + 1):
        upper = component[angles[component] < 0.10]
        lower = component[angles[component] > np.deg2rad(43)]
        if (
            len(component) < 24
            or len(upper) < 7
            or len(lower) < 5
            or np.median(toward_base[lower[-8:]]) < 0.53
        ):
            continue
        use = np.isin(np.arange(len(angles)), component)
        return Arc(
            ob,
            cam,
            int(np.sign(yaw)),
            float(yaw),
            origin,
            rays,
            measured,
            radii,
            use,
            np.minimum(strength / 18, 1),
            mm_per_pixel,
        )
    return None


def _modes(v, axes, span):
    """Smooth, compact 3D modes for the upper dome and lower lobule."""
    x, up, forward, _ = axes
    local = (v - v[4]) @ np.array(axes[:3]).T / span
    # The infratip and columella can drop or rise independently of the tip's
    # anterior projection. Adjacent controls overlap throughout the dome.
    delta = (v[:, None] - v[[5, 4, 1, 19, 94]]) @ np.array(axes[:3]).T / span
    kernel = np.exp(-0.5 * ((delta / [0.30, 0.20, 0.25]) ** 2).sum(2))
    support = (
        (1 - smoothstep((abs(local[:, 0]) - 0.23) / 0.30))
        * (1 - smoothstep((-local[:, 2] - 0.31) / 0.43))
        * (1 - smoothstep((local[:, 1] - 0.32) / 0.48))
        * (1 - smoothstep((-local[:, 1] - 0.35) / 0.24))
    )
    kernel *= support[:, None]
    side = np.tanh(local[:, :1] / 0.13)
    fields = [kernel[:, :, None] * direction for direction in (forward, up)]
    fields += [kernel[:, :, None] * side[:, :, None] * direction for direction in (forward, up, x)]
    return np.concatenate(fields, axis=1)


def _fit_step(v, faces, topology, local, modes, arcs, unit):
    matrices, targets = [], []
    for arc in arcs:
        curve = _fold(v, faces, topology, local, arc.camera, arc.origin, arc.rays)
        if curve is None:
            continue
        radii, valid, i, j, blend = curve
        world = v[i] * (1 - blend[:, None]) + v[j] * blend[:, None]
        _, depth = arc.camera.project(world)
        edge = arc.camera.project(v[j])[0] - arc.camera.project(v[i])[0]
        normal = np.column_stack((edge[:, 1], -edge[:, 0]))
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
        alignment = np.einsum("ij,ij->i", normal, arc.rays)
        use = valid & arc.use & (abs(alignment) > 0.27)
        gradient = np.einsum("ni,nij->nj", normal, arc.camera.jacobian(world))
        gradient *= (arc.camera.focal / depth)[:, None]
        at_edge = modes[i] * (1 - blend[:, None, None]) + modes[j] * blend[:, None, None]
        design = np.einsum("nij,nj->ni", at_edge, gradient)
        weight = arc.mm_per_pixel * np.sqrt(arc.reliability / max(use.sum(), 1) * 40)
        matrices.append((design * weight[:, None])[use])
        targets.append(((arc.measured - radii) * alignment * weight)[use])
    if not matrices or not any(map(len, matrices)):
        return np.zeros_like(v)
    matrix, target = np.vstack(matrices), np.concatenate(targets)
    # A single side can constrain the sagittal profile, but cannot resolve
    # horizontal asymmetry or transverse width from the same projection.
    single = len({arc.side for arc in arcs}) < 2
    ridge = np.repeat([1.0, 0.85, 3.4, 2.3, 2.8], 5)
    if single:
        ridge[10:] = 1e4
    curvature = np.kron(np.eye(5), np.diff(np.eye(5), n=2, axis=0))
    augmented = np.vstack((matrix, np.diag(ridge), 0.65 * curvature))
    values = np.r_[target, np.zeros(len(augmented) - len(target))]
    weights = np.ones(len(values))
    limit = np.repeat([2.8, 2.8, 1.5, 1.5, 1.5], 5) * unit
    for _ in range(3):
        coef = lsq_linear(augmented * weights[:, None], values * weights, bounds=(-limit, limit)).x
        residual = abs(matrix @ coef - target)
        weights[: len(target)] = np.sqrt(np.minimum(1, 1.05 * unit / np.maximum(residual, 1e-9)))
    return np.einsum("nki,k->ni", modes, coef)


def _scores(v, faces, topology, local, arcs):
    scores = []
    for arc in arcs:
        curve = _fold(v, faces, topology, local, arc.camera, arc.origin, arc.rays)
        if curve is None:
            return []
        radii, valid = curve[:2]
        use = valid & arc.use
        if use.sum() < 0.90 * arc.use.sum():
            return []
        before = abs(arc.measured - arc.radius)
        after = abs(arc.measured - radii)
        lower = use & (np.arange(len(use)) > len(use) // 2)
        upper = use & ~lower
        if not np.any(lower) or not np.any(upper):
            return []
        scores.append(
            {
                "slot": arc.observation.slot,
                "supported_samples": int(use.sum()),
                "before_mean_px": float(before[use].mean()),
                "after_mean_px": float(after[use].mean()),
                "upper_before_px": float(before[upper].mean()),
                "upper_after_px": float(after[upper].mean()),
                "lower_before_px": float(before[lower].mean()),
                "lower_after_px": float(after[lower].mean()),
            }
        )
    return scores


def _aperture_support(v, faces, uv, nostrils, span):
    """Keep the material boundary of fitted neutral openings in place."""
    if uv is None or not nostrils:
        return np.ones(len(v))
    fixed = []
    for side in ("left", "right"):
        opening = nostrils.get(side, {})
        if not all(k in opening for k in ("center_uv", "radii_reference_texels", "footprint_axes")):
            continue
        try:
            indices, _ = ring_samples(uv, faces, opening)
        except ValueError:
            continue
        fixed.extend(np.unique(indices))
    if not fixed:
        return np.ones(len(v))
    distance, _ = cKDTree(v[fixed]).query(v)
    return smoothstep(distance / (0.16 * span))


def _admissible_scores(v, candidate, faces, topology, local, arcs, shots, unit, normals, previous):
    """None marks a geometric step limit; an empty score rejects conflicting photo evidence."""
    if np.linalg.norm(candidate - v, axis=1).max() > 6 * unit:
        return None
    scores = _scores(candidate, faces, topology, local, arcs)
    if not scores:
        return None
    gain = np.array(
        [(s["before_mean_px"] - s["after_mean_px"]) * a.mm_per_pixel for a, s in zip(arcs, scores)]
    )
    if gain.mean() < 0.12 * unit or gain.min() < -0.04 * unit:
        return []
    if any(
        (s[p + "_after_px"] - s[p + "_before_px"]) * a.mm_per_pixel > 0.23 * unit
        for s, a in zip(scores, arcs)
        for p in ("upper", "lower")
    ):
        return []
    if previous:
        improvement = np.mean(
            [
                (old["after_mean_px"] - new["after_mean_px"]) * arc.mm_per_pixel
                for arc, old, new in zip(arcs, previous, scores)
            ]
        )
        if improvement <= 0.006 * unit:
            return []
    tri = candidate[faces]
    changed = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    if np.any((normals * changed).sum(1) < 0.17 * (normals**2).sum(1)):
        return None
    if _profile_error(v, candidate, faces, shots, include_lobule=True) or _crossing(v, candidate, faces):
        return None
    return scores


def fit_tip_contours(vertices, faces, shots, *, uv=None, nostrils=None):
    """Reconcile the observed outer tip arcs in the original camera planes."""
    v = np.asarray(vertices, dtype=float)
    axes = frame(v)
    span = np.linalg.norm(v[98] - v[327])
    unit = span / 33
    shots = list(shots)
    local = _region(v, axes, span)
    topology = _silhouette_faces(faces)
    arcs = [
        arc
        for ob, cam, *_ in shots
        if (arc := _observe(v, faces, topology, local, axes, span, ob, cam)) is not None
    ]
    info = {
        "method": "photographic_lobule_arc",
        "views": [],
        "max_displacement_mm": 0.0,
        "status": "insufficient_tip_evidence",
    }
    if not arcs:
        return vertices, info
    if len({arc.side for arc in arcs}) < 2:
        # Only a near-profile, with most of the inferior arc visible, constrains
        # projection and height from one side without guessing transverse shape.
        arcs = [
            a
            for a in arcs
            if _profile_like(a.observation) and abs(a.yaw) >= 62 and a.use.mean() >= 0.72
        ]
        if not arcs:
            return vertices, info
    modes = _modes(v, axes, span) * _aperture_support(v, faces, uv, nostrils, span)[:, None, None]
    moved = v.copy()
    accepted = []
    old = v[faces]
    normals = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
    for _ in range(4):
        step = _fit_step(moved, faces, topology, local, modes, arcs, unit)
        if np.linalg.norm(step, axis=1).max() < 0.02 * unit:
            break
        # Silhouette vertices switch as the surface bends. A full linearized
        # correction can lose a visible arc or fold its triangles even when
        # a shorter move respects the same photographic and geometric bounds.
        for fraction in (1.0, 0.75, 0.5, 0.25, 0.125):
            candidate = moved + fraction * step
            scores = _admissible_scores(
                v, candidate, faces, topology, local, arcs, shots, unit, normals, accepted
            )
            if scores is not None:
                break
        if not scores:
            break
        moved, accepted = candidate, scores
    if accepted:
        info.update(
            status="fitted",
            views=accepted,
            max_displacement_mm=float(np.linalg.norm(moved - v, axis=1).max()),
        )
        return moved.astype(vertices.dtype), info
    info["status"] = "inconsistent_or_already_aligned"
    return vertices, info
