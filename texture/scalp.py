"""Use only visible head pixels to texture the silhouette-constrained cranial prior."""

from functools import lru_cache
from pathlib import Path
from threading import RLock

import cv2
import numpy as np
from scipy.optimize import minimize_scalar

from geometry.surface import SCALP_UV_CENTER, SCALP_UV_RADII, normals
from .hair import hair_exemplar, sample_exemplar
from .atlas import raster_fragments, source_depth_buffer

_LOCK = RLock()
WEIGHT = Path(__file__).resolve().parents[1] / "weights" / "selfie_multiclass_256x256.tflite"


@lru_cache(maxsize=1)
def segmenter():
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    return vision.ImageSegmenter.create_from_options(
        vision.ImageSegmenterOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(WEIGHT), delegate=python.BaseOptions.Delegate.CPU
            ),
            running_mode=vision.RunningMode.IMAGE,
            output_category_mask=True,
            output_confidence_masks=False,
        )
    )


def classify_head(rgb):
    import mediapipe as mp

    with _LOCK:
        result = segmenter().segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        return result.category_mask.numpy_view().copy()


def segment_heads(observations):
    masks = []
    for obs in observations:
        h, w = obs.rgb.shape[:2]
        if len(obs.landmarks) >= 468:
            xy = obs.landmarks[:468, :2] * [w, h]
            lo, hi = xy.min(0), xy.max(0)
            nose = xy[1]
        else:
            profile = obs.metrics["profile"]
            bounds = np.asarray(profile["bounds"]) * [w, h, w, h]
            lo, hi = bounds[:2], bounds[:2] + bounds[2:]
            nose = np.asarray(profile["noseTip"]) * [w, h]
        span = hi - lo
        # A profile's face box covers only the face: the skull extends far behind it.
        side = 1.6 if len(obs.landmarks) < 468 else 0.55
        x0, y0 = np.maximum(0, np.floor(lo - span * [side, 0.9])).astype(int)
        x1, y1 = np.minimum([w, h], np.ceil(hi + span * [side, 0.5])).astype(int)
        ratio = min(1, 576 / max(x1 - x0, y1 - y0))
        crop = cv2.resize(obs.rgb[y0:y1, x0:x1], None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        labels = classify_head(crop)
        skin_hair = np.isin(labels, [1, 3]).astype("uint8")
        n, component, stats, _ = cv2.connectedComponentsWithStats(skin_hair)
        if n <= 1:
            masks.append(None)
            continue
        nose_xy = np.rint((nose - [x0, y0]) * ratio).astype(int)
        nose_i = component[nose_xy[1].clip(0, len(labels) - 1), nose_xy[0].clip(0, labels.shape[1] - 1)]
        component_id = nose_i if nose_i else np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
        keep = component == component_id
        if keep.sum() < np.prod(span * ratio) * 0.35:
            masks.append(None)
            continue
        masks.append({"labels": np.where(keep, labels, 0), "offset": np.array([x0, y0]), "ratio": ratio,
                      "raw": labels})
    return masks


def crown_fit(vertices, face_count, ring_size, cameras, masks):
    targets = []
    for cam, mask in zip(cameras, masks):
        if mask is None:
            continue
        xy, _ = cam.project(vertices)
        midx = (xy[10, 0] - mask["offset"][0]) * mask["ratio"]
        width = np.ptp(xy[:face_count, 0]) * mask["ratio"]
        x0 = max(0, int(midx - width * 0.16))
        x1 = min(mask["labels"].shape[1], int(midx + width * 0.16))
        band = mask["labels"][:, x0:x1] > 0
        if x1 <= x0 or band.any(axis=0).sum() < 6:
            continue
        top_px = int(np.median(band[:, band.any(axis=0)].argmax(axis=0)))
        height = top_px / mask["ratio"] + mask["offset"][1]
        if height < mask["offset"][1] + 4 or height > xy[10, 1]:
            continue
        raw = mask.get("raw")
        if raw is not None:
            # A scarf, hat or hood over the head: its top is not the skull's.
            above = raw[max(0, top_px - int(0.12 * width)) : top_px + 2, x0:x1]
            if above.size and np.isin(above, (4, 5)).mean() > 0.25:
                continue
        targets.append((cam, height))
    if not targets:
        return 0.0, 0
    coeff = crown_profile(vertices, face_count, ring_size)

    def residual(delta):
        v = vertices.copy()
        v[:, 1] += delta * coeff
        err = [cam.project(v)[0][:, 1].min() - y for cam, y in targets]
        return np.mean(np.sqrt(np.asarray(err) ** 2 + 9)) + 0.01 * abs(delta)

    # The prior skull is already adult-sized; a crown much lower than it is a
    # segmentation miss (thin or dark hair against the background), not anatomy.
    result = minimize_scalar(residual, method="bounded", bounds=(-8.0, 55.0))
    return float(result.x), len(targets)


def crown_profile(vertices, face_count, ring_size):
    border = vertices[face_count : face_count + ring_size]
    midy = (border[:, 1].min() + border[:, 1].max()) / 2
    positive_y = np.clip(2 * (border[:, 1] - midy) / np.ptp(border[:, 1]), 0, 1)
    ring_weights = [positive_y**1.5 * np.sin(np.pi * k / 14) for k in range(14)]
    return np.concatenate([np.zeros(face_count), *ring_weights, [0.0]])


def project_cranium(
    atlas, full, faces, uv, facial_faces, observations, cameras, masks, sources, support_atlas=None
):
    """Bake the posterior UV island using depth tests plus semantic eligibility."""
    full_vn = normals(full, faces)
    size = atlas.shape[0]
    cx, cy = SCALP_UV_CENTER
    rx, ry = SCALP_UV_RADII
    origin = np.floor([size * (cx - rx) - 3, size * (1 - cy - ry) - 3]).astype(int)
    end = np.minimum(size, np.ceil([size * (cx + rx) + 4, size * (1 - cy + ry) + 4])).astype(int)
    width, height = end - origin
    ids = np.full((height, width), -1, np.int32)
    b = np.zeros((height, width, 3), np.float32)
    uv_px = np.stack([uv[:, 0], 1 - uv[:, 1]], axis=1) * (size - 1) - origin
    back_faces = faces[facial_faces:]
    for i, idx in enumerate(back_faces):
        frag = raster_fragments(uv_px[idx].astype(np.float32), ids.shape)
        if frag is None:
            continue
        box, q, r, valid = frag
        ids[box][valid] = i
        b[box][valid] = np.stack([1 - q - r, q, r], axis=-1)[valid]
    valid = ids >= 0
    triangle = back_faces[ids[valid]]
    weights = b[valid]
    xyz = np.einsum("ni,nij->nj", weights, full[triangle])
    vn = np.einsum("ni,nij->nj", weights, full_vn[triangle])
    contributions = np.zeros(len(sources))
    merged = np.zeros((len(xyz), 3))
    total = np.zeros(len(xyz))
    support_strength = np.zeros(len(xyz))
    how_many = np.zeros(len(xyz), np.uint8)
    hair_weight = np.zeros(len(xyz))
    hair_color = np.zeros_like(merged)
    # Prefer one camera for fine strands; averaging slightly misregistered curls blurs them.
    sharp_weight = np.zeros(len(xyz))
    sharp_strands = np.zeros_like(merged)
    head_scale = np.linalg.norm(full[33] - full[263]) / 89.0
    # Compare source pixels per unit of head surface, not the full frame dimensions.
    density = np.array([cam.focal / np.median(cam.project(full[:468])[1]) for cam in cameras])
    relative_density = np.clip(density / np.max(density), 0.1, 1.0)
    for i, (obs, cam, mask, source) in enumerate(zip(observations, cameras, masks, sources)):
        if mask is None:
            continue
        all_xy, depths = cam.project(full)
        zbuf, scale = source_depth_buffer(all_xy, depths, faces, obs.rgb.shape)
        px, z = cam.project(xyz)
        near = cam.visibility(xyz, vn)
        dx, dy = np.rint((px - mask["offset"]) * mask["ratio"]).astype(int).T
        mh, mw = mask["labels"].shape
        inside = (dx >= 0) & (dx < mw) & (dy >= 0) & (dy < mh)
        cat = mask["labels"][dy.clip(0, mh - 1), dx.clip(0, mw - 1)]
        zx, zy = np.rint(px * scale).astype(int).T
        saved_z = zbuf[zy.clip(0, zbuf.shape[0] - 1), zx.clip(0, zbuf.shape[1] - 1)]
        w = (
            inside
            * np.isin(cat, [1, 3])
            * (z < saved_z + 2)
            * np.clip(near - 0.06, 0, 0.94) ** 3
            * source["quality"]
        )
        # At a hair outline, one source sample can straddle hair and background.
        # Taper those votes towards views where the same surface lies inside the head.
        head = np.isin(mask["labels"], [1, 3]).astype(np.uint8)
        interior = cv2.distanceTransform(np.pad(head, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        edge_distance = interior[dy.clip(0, mh - 1), dx.clip(0, mw - 1)]
        w *= np.clip(edge_distance / 3, 0, 1) ** 2
        if len(obs.landmarks) >= 468:
            # The dense facial patch is independently warped to these observed features.
            # Reject duplicate eyes, eyebrows and cheeks projected behind its lateral seam.
            face = np.zeros((mh, mw), np.uint8)
            outline = (obs.landmarks[:468, :2] * obs.rgb.shape[1::-1] - mask["offset"]) * mask["ratio"]
            cv2.fillConvexPoly(face, cv2.convexHull(np.rint(outline).astype(np.int32)), 1)
            inner = cv2.distanceTransform(face, cv2.DIST_L2, 3)
            distance_inside = inner[dy.clip(0, mh - 1), dx.clip(0, mw - 1)]
            transition = np.clip(1 - distance_inside / max(4.0, np.ptp(outline[:, 0]) * 0.035), 0, 1)
            w *= np.where(cat == 3, transition, 1.0)
        map_xy = np.full((height, width, 2), -1, dtype=np.float32)
        map_xy[valid] = px
        colors = cv2.remap(obs.rgb, map_xy, None, cv2.INTER_CUBIC)[valid] * source["gain"]
        smooth = cv2.GaussianBlur(obs.rgb, (0, 0), max(1.5, 0.0025 * max(obs.rgb.shape[:2])))
        low = cv2.remap(smooth, map_xy, None, cv2.INTER_LINEAR)[valid] * source["gain"]
        support_strength += w * (0.55 if obs.slot == "back" else 1.0)
        how_many += w > 0.035
        w *= relative_density[i] ** 2
        hw = w * (cat == 1)
        hair_weight += hw
        hair_color += low * hw[:, None]
        detail_weight = (hw * relative_density[i]) ** 4
        sharp_weight += detail_weight
        sharp_strands += (colors - low) * detail_weight[:, None]
        merged += colors * w[:, None]
        total += w
        contributions[i] = w.sum()
    observed = total > 0.001
    if not observed.any():
        return {
            "cranial_uv_observed_fraction": 0.0,
            "cranial_area_observed_fraction": 0.0,
            "source_weights": contributions.tolist(),
            "unobserved_texture_completion": "boundary_skin",
        }
    baked = merged / np.maximum(total[:, None], 1.0e-8)
    hair_fraction = hair_weight / np.maximum(total, 1.0e-8)
    hair_mix = np.clip((hair_fraction - 0.4) / 0.35, 0, 1)[:, None]
    hair_rgb_detail = hair_color / np.maximum(hair_weight[:, None], 1.0e-9) + sharp_strands / np.maximum(
        sharp_weight[:, None], 1.0e-20
    )
    baked = (1 - hair_mix) * baked + hair_mix * hair_rgb_detail
    tile = atlas[origin[1] : end[1], origin[0] : end[0]]
    mixed = tile[valid].astype(float)
    # A diffuse continuation on unseen posterior areas uses this subject's
    # observed hair colour. Its occupancy is an extrapolation, never a capture.
    hair = (total > 0.03) & (hair_weight > 0.7 * total) & (xyz[:, 1] > full[1, 1])
    completion = "boundary_skin"
    exemplar_source = None
    if hair.sum() > max(24, len(xyz) // 350):
        hair_rgb = np.median(baked[hair], axis=0)
        hair_floor = np.quantile(xyz[hair, 1], 0.12)
        height = max(np.ptp(full[:, 1]), 1.0)
        backness = np.clip((full[1, 2] - xyz[:, 2]) / max(np.ptp(full[:, 2]), 1.0), 0, 1)
        # Extending its observed side hairline down toward the nape gives a continuous
        # cap. This part is deliberately a zero-confidence inferred occupancy.
        floor = hair_floor - height * 0.55 * backness**1.5
        shade = np.clip((xyz[:, 1] - floor) / (height * 0.08) + 0.5, 0, 1)
        shade *= shade * (3 - 2 * shade)
        patch, exemplar_source = hair_exemplar(observations, masks, sources)
        detail = sample_exemplar(patch, xyz, vn, head_scale)
        mixed = mixed * (1 - shade[:, None]) + (hair_rgb + detail) * shade[:, None]
        completion = (
            "subject_hair_exemplar" if patch is not None else "observed_hair_colour_and_boundary_skin"
        )
    # Fade weak grazing-angle evidence into the marked, low-confidence prior.
    alpha = np.clip(total / 0.04, 0, 1)[:, None]
    mixed = (1 - alpha) * mixed + alpha * baked
    tile[valid] = mixed.clip(0, 255).astype(np.uint8)
    # Propagate 3 texels at the UV chart's edge for hardware bilinear/mipmap filtering.
    gutter, nearest = cv2.distanceTransformWithLabels(
        (~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    lookup = np.zeros((nearest.max() + 1, 3), np.uint8)
    lookup[nearest[valid]] = tile[valid]
    expand = (~valid) & (gutter <= 3)
    tile[expand] = lookup[nearest[expand]]
    if support_atlas is not None:
        confidence = np.minimum(
            0.42,
            0.24 * (1 - np.exp(-3.0 * support_strength))
            + 0.09 * np.maximum(how_many.astype(float) - 1, 0),
        )
        confidence[~observed] = 0.0
        support_atlas[origin[1] : end[1], origin[0] : end[0]][valid] = confidence
    tri = full[back_faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) * 0.5
    counts = np.bincount(ids[valid], minlength=len(back_faces))
    represented_area = area[ids[valid]] / np.maximum(counts[ids[valid]], 1.0)
    return {
        "cranial_area_observed_fraction": float(
            represented_area[observed].sum() / max(area.sum(), 1.0e-9)
        ),
        "cranial_chart_texels": int(valid.sum()),
        "observed_hair_texels": int(hair.sum()),
        "hair_exemplar_source": exemplar_source,
        "cranial_uv_observed_fraction": float(observed.mean()),
        "source_weights": (contributions / max(contributions.sum(), 1.0e-9)).tolist(),
        "unobserved_texture_completion": completion,
    }


def match_chart_border(atlas, face_uv, scalp_uv):
    """Feather a colour offset into the cranial edge of the final, paired UV rings."""
    height, width = atlas.shape[:2]
    scale = max(height, width) / 2048
    radius = max(4.0, 13 * scale)
    charts = np.stack([face_uv, scalp_uv])
    rings = (charts * [1.0, -1.0] + [0, 1]) * [width - 1, height - 1]
    face, scalp = np.concatenate([rings, rings[:, :1]], axis=1)
    lengths = np.linalg.norm(np.diff(scalp, axis=0), axis=1)
    arcs = np.r_[0.0, np.cumsum(lengths)]
    # Correspond at equal positions on each edge even where the facial chart
    # allocates many more texels than the scalp chart (e.g. behind the ear).
    count = max(4, int(np.ceil(arcs[-1])))
    step = arcs[-1] / count
    if step < 1e-6:
        return
    sample = np.arange(count) * step
    lines = []
    for ring in (face, scalp):
        coords = np.stack([np.interp(sample, arcs, col) for col in ring.T], axis=-1)
        lines.append(cv2.remap(atlas, coords.astype(np.float32)[:, None, :], None, cv2.INTER_LINEAR))
    face_rgb, scalp_rgb = np.squeeze(np.asarray(lines, dtype=np.float32), axis=2)
    # Smooth only the estimated offset along the chart edge. The underlying
    # images are retained, including high-frequency strand and skin texture.
    sigma = max(1, 3.0 * scale)
    delta = face_rgb - scalp_rgb
    averaged = np.zeros_like(delta)
    weight_sum = np.zeros((count, 1), dtype=np.float32)
    for shift in range(-int(np.ceil(2 * sigma)), int(np.ceil(2 * sigma)) + 1):
        color_distance = np.abs(scalp_rgb - np.roll(scalp_rgb, shift, axis=0)).mean(1)
        weight = np.exp(-0.5 * (shift / sigma) ** 2 - 0.5 * (color_distance / 20) ** 2)[:, None]
        averaged += np.roll(delta, shift, axis=0) * weight
        weight_sum += weight
    offset = averaged / weight_sum
    # A genuine change from skin to hair can cross this chart edge. Keep
    # strong relative luminance boundaries and cap the remaining light shift.
    luminance = np.array([0.2126, 0.7152, 0.0722])
    contrast = np.abs(delta @ luminance) / (16 + (face_rgb + scalp_rgb) @ luminance)
    offset *= np.clip((0.31 - contrast) / 0.15, 0, 1)[:, None]
    offset *= np.minimum(1, 55 / np.maximum(np.abs(offset).max(axis=1), 1))[:, None]

    lo = np.maximum(0, np.floor(scalp.min(0) - radius - 1).astype(int))
    hi = np.minimum([width, height], np.ceil(scalp.max(0) + radius + 2).astype(int))
    tile = atlas[lo[1] : hi[1], lo[0] : hi[0]]
    scalp = scalp - lo
    distance2 = np.full(tile.shape[:2], np.inf, np.float32)
    phase = np.zeros_like(distance2)
    for i, (start, end) in enumerate(zip(scalp[:-1], scalp[1:])):
        if lengths[i] < 1e-6:
            continue
        x0, y0 = np.maximum(0, np.floor(np.minimum(start, end) - radius).astype(int))
        x1, y1 = np.minimum(hi - lo, np.ceil(np.maximum(start, end) + radius + 1).astype(int))
        yy, xx = np.ogrid[y0:y1, x0:x1]
        vec = end - start
        t = np.clip(((xx - start[0]) * vec[0] + (yy - start[1]) * vec[1]) / lengths[i] ** 2, 0, 1)
        squared = (xx - start[0] - t * vec[0]) ** 2 + (yy - start[1] - t * vec[1]) ** 2
        box = np.s_[y0:y1, x0:x1]
        nearer = squared < distance2[box]
        distance2[box][nearer] = squared[nearer]
        phase[box][nearer] = (arcs[i] + t[nearer] * lengths[i]) / step
    inside = np.zeros(tile.shape[:2], np.uint8)
    cv2.fillPoly(inside, [np.rint(scalp).astype(np.int32)], 1)
    # Carry the same correction into the three-texel sampling gutter.
    band = (distance2 < radius**2) & ((inside != 0) | (distance2 < 9.0))
    phase = phase[band]
    left = np.floor(phase).astype(int) % count
    t = (phase % 1)[:, None]
    correction = offset[left] * (1 - t) + offset[(left + 1) % count] * t
    along = np.clip(1 - np.sqrt(distance2[band]) / radius, 0, 1)
    feather = along**2 * (3 - 2 * along)
    # Avoid propagating an edge offset across a visible hairline a few texels inland.
    base_colour = cv2.GaussianBlur(tile, (0, 0), max(0.7, scale))[band].astype(np.float32)
    edge_colour = scalp_rgb[left] * (1 - t) + scalp_rgb[(left + 1) % count] * t
    separation = np.abs(base_colour - edge_colour).mean(1)
    feather *= np.clip((55 - separation) / 28, 0, 1)
    tile[band] = np.rint(np.clip(tile[band] + feather[:, None] * correction, 0, 255)).astype(np.uint8)
