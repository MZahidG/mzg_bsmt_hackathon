"""View-dependent texture mapping on the final, editable rest mesh."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from geometry.surface import shading_normals
from .atlas import raster_fragments, source_depth_buffer
from .skin import reduce_red_spots

PHOTO_TEXTURE_VERSION = 7
VIEW_SLOTS = ("front", "right45", "left45", "bottom")


def protect_lining(directory, views, mask):
    """Use the common atlas where a source projected a blurred or hidden inner wall."""
    if not views or not np.any(mask):
        return
    for name in [view["slot"] for view in views] + ["coverage"]:
        path = Path(directory) / f"view-{name}.png"
        with Image.open(path) as image:
            pixels = np.array(image)
        keep = 1 - cv2.resize(mask, pixels.shape[1::-1], interpolation=cv2.INTER_AREA) / 255.0
        if name == "coverage":
            pixels[..., :3] = np.rint(pixels[..., :3] * keep[..., None])
        if pixels.shape[2] == 4:
            # Confidence lives in the upper half of alpha in both file formats.
            alpha = pixels[..., 3]
            valid = alpha >= 128
            alpha[valid] = 128 + np.rint((alpha[valid] - 128) * keep[valid]).astype(np.uint8)
        # A migration can share the input inode with an immutable older revision.
        updated = path.with_suffix(".lining.png")
        Image.fromarray(pixels).save(updated, compress_level=2)
        updated.replace(path)


def _surface_map(faces, uv, size):
    """Rasterize the two UV charts once, retaining only their visible-to-the-atlas triangles."""
    tex = (uv * [1, -1] + [0, 1]) * size - 0.5
    ids = np.full((size, size), -1, np.int32)
    weights = np.zeros((size, size, 2), np.float32)
    for i, tri in enumerate(faces):
        frag = raster_fragments(tex[tri], ids.shape)
        if frag is None:
            continue
        box, q, r, inside = frag
        ids[box][inside] = i
        weights[box][inside] = np.column_stack((q[inside], r[inside]))
    return ids, weights


def _head_support(obs, mask):
    """In source pixel coordinates, fade near hair, background and capture boundaries."""
    if mask is None:
        hull = np.zeros(obs.rgb.shape[:2], np.uint8)
        xy = obs.landmarks[:468, :2] * obs.rgb.shape[1::-1]
        cv2.fillConvexPoly(hull, cv2.convexHull(xy.astype(np.int32)), 1)
        mask = {"labels": hull, "ratio": 1.0, "offset": np.zeros(2)}
    head = np.isin(mask["labels"], (1, 3)).astype(np.uint8)
    distance = cv2.distanceTransform(np.pad(head, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    return np.clip((distance - 1.0) / 3.0, 0, 1), mask["ratio"], mask["offset"]


def _photo(obs, cleanup):
    rgb = obs.rgb
    alternate = getattr(obs, "texture_rgb", None)
    transform = getattr(obs, "texture_transform", None)
    if cleanup:
        rgb, _ = reduce_red_spots(rgb, obs.landmarks)
        if alternate is not None and transform is not None:
            points = obs.landmarks[:, :2] * rgb.shape[1::-1] * transform[:2] + transform[2:]
            alternate, _ = reduce_red_spots(alternate, points / alternate.shape[1::-1])
    return rgb, alternate, transform


def _nose_needs_2k(vertices, faces, uv, shots):
    # Measure the local change of scale between chart and camera. A distant
    # full face can still have a well-resolved opening in a compressed UV patch.
    region = uv[[48, 278, 2, 197]]
    centers = uv[faces].mean(axis=1)
    local = faces[((centers >= region.min(0)) & (centers <= region.max(0))).all(axis=1)]
    if not len(local):
        return False
    coords = uv[local]
    lengths = np.maximum(1024 * np.linalg.norm(coords - np.roll(coords, 1, axis=1), axis=2), 1e-5)
    for obs, cam, _ in shots:
        xy = cam.project(vertices)[0][local]
        scale = getattr(obs, "texture_transform", None)
        pixels = xy - np.roll(xy, 1, axis=1)
        if scale is not None:
            pixels *= scale[:2]
        if np.percentile(np.linalg.norm(pixels, axis=2) / lengths, 95) > 0.90:
            return True
    return False


def bake_views(directory, vertices, faces, uv, shots, max_size, cleanup, *, legacy_atlas=None,
               lining_mask=None, nasal_visibility=None, balance_legacy=False, face_limit=None):
    """Project each measured still individually. Alpha carries surface and photo visibility.

    These model-space UVs follow the deformed surface. The renderer only uses a layer
    near its measured camera direction. Unsupported and unseen regions keep the atlas.
    """
    if not shots:
        return []
    # Give the observed face at least one texture sample per source pixel. A 200 px
    # face in a distant capture has no need for three additional 2048 px textures.
    widths = [
        max(
            1.0,
            obs.metrics.get("faceTextureWidthPx") or np.ptp(obs.landmarks[:468, 0]) * obs.rgb.shape[1],
        )
        for obs, _, _ in shots
    ]
    size = min(max_size, 1024 if max(widths) <= 480 else 2048)
    if size < max_size and nasal_visibility and _nose_needs_2k(vertices, faces, uv, shots):
        size = max_size
    keep_photo = None
    if lining_mask is not None and np.any(lining_mask):
        keep_photo = 1 - cv2.resize(lining_mask, (size, size), interpolation=cv2.INTER_AREA) / 255.0
    ids, weights = _surface_map(faces, uv, size)
    # View layers carry the face skin only. Hair, the eyes (gaze differs between
    # photos), the ears and the neck keep the single blended atlas, so turning the
    # head never swaps their colour or detail between photographs.
    excluded = np.zeros(ids.shape, bool)
    if face_limit is not None:
        own = faces.max(axis=1) < face_limit
        excluded = (ids >= 0) & ~own[np.maximum(ids, 0)]
        ids[excluded] = -1
    # Legacy projects only retain the previous static bake. Combine independent
    # projections for their portable atlas, weighting fine detail towards a single
    # well-sampled, near-normal view. Leave unsupported texels as originally baked.
    if legacy_atlas is not None:
        combined = np.zeros((size, size, 3), np.float32)
        votes = np.zeros((size, size), np.float32)
        coverage = np.zeros((size, size), np.float32)
    distance, labels = cv2.distanceTransformWithLabels(
        (ids < 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    gutter = (ids < 0) & (distance <= 4)
    interior = ids >= 0
    vn = shading_normals(vertices, faces, uv)
    center = (vertices.max(axis=0) + vertices.min(axis=0)) / 2
    views = []
    has_bottom = any(obs.slot == "bottom" for obs, _, _ in shots)
    channels = 4 if has_bottom else 3
    exact = np.zeros((size, size, channels), np.uint8)
    for width, (obs, cam, mask) in zip(widths, shots):
        xy, depth = cam.project(vertices)
        zbuf, scale = source_depth_buffer(xy, depth, faces, obs.rgb.shape)
        visible = cam.visibility(vertices, vn)
        support, ratio, offset = _head_support(obs, mask)
        rgb, native, transform = _photo(obs, cleanup)
        layer = np.zeros((size, size, 4), np.uint8)
        for row in range(0, size, 96):
            strip = slice(row, row + 96)
            valid = ids[strip] >= 0
            tri = faces[ids[strip][valid]]
            if not len(tri):
                continue
            qr = weights[strip][valid]
            b = np.column_stack((1 - qr.sum(1), qr))
            bz = b * depth[tri]
            z = bz.sum(axis=1)
            projected = np.einsum("ni,nij->nj", bz, xy[tri]) / z[:, None]
            cosine = np.einsum("ni,ni->n", b, visible[tri])
            sx, sy = np.rint(projected * scale).astype(int).T
            nearest_z = zbuf[sy.clip(0, len(zbuf) - 1), sx.clip(0, zbuf.shape[1] - 1)]
            # A grazing or occluded patch must not receive a duplicate eye, cheek
            # or silhouette when a different side of the head turns into view.
            facing = np.clip((cosine - 0.12) / 0.48, 0, 1)
            depth_weight = np.clip((nearest_z - z + 3.0) / 2.0, 0, 1)
            depth_weight[~np.isfinite(nearest_z)] = 0
            xy_map = np.full((*valid.shape, 2), -1, np.float32)
            xy_map[valid] = projected
            head = cv2.remap(
                support, ((xy_map - offset.astype(np.float32)) * ratio), None, cv2.INTER_LINEAR
            )
            alpha = head[valid] * (facing * facing * (3 - 2 * facing)) * depth_weight
            color = cv2.remap(rgb, xy_map, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)[valid]
            if native is not None and transform is not None:
                native_map = xy_map * np.float32(transform[:2]) + np.float32(transform[2:])
                p = native_map[valid]
                inside = ((p >= 1) & (p < np.array(native.shape[1::-1]) - 2)).all(axis=1)
                sampled = cv2.remap(
                    native, native_map, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                )
                color[inside] = sampled[valid][inside]
            if legacy_atlas is not None:
                vote = alpha * np.clip(cosine, 0, 1) ** 10 * (width / max(widths)) ** 2
                votes[strip][valid] += vote
                combined[strip][valid] += vote[:, None] * color
                coverage[strip][valid] = np.maximum(coverage[strip][valid], alpha)
            layer[strip, :, :3][valid] = color
            layer[strip, :, 3][valid] = np.rint(255 * alpha).astype(np.uint8)
        # A photographed foreground edge (e.g. the nasal bridge crossing the far
        # inner eye) cannot be carried to nearby viewpoints. Leave a transition
        # on the well-observed side of a self-occlusion, in normalized chart units.
        alpha = layer[:, :, 3].astype(np.float32)
        distance_inside = cv2.distanceTransform((alpha > 0.90 * 255).astype(np.uint8), cv2.DIST_L2, 5)
        fade = np.clip((distance_inside * (1024 / size) - 8) / 20, 0, 1)
        if not np.any(alpha):
            continue
        if keep_photo is not None:
            alpha *= keep_photo
        measured = np.rint(alpha).astype(np.uint8)
        if nasal_visibility is not None and obs.slot in nasal_visibility:
            visible = cv2.resize(nasal_visibility[obs.slot], (size, size), interpolation=cv2.INTER_AREA)
            np.maximum(measured, visible, out=measured)
        exact[:, :, VIEW_SLOTS.index(obs.slot)] = measured
        # Encoding safe confidence in the upper half preserves straight RGB when
        # browsers premultiply PNGs, including texels used only by the exact camera.
        safe = (alpha / 255) * fade**2 * (3 - 2 * fade)
        layer[:, :, 3][interior] = np.rint(128 + 127 * safe[interior]).astype(np.uint8)
        # Extend RGB and confidence across the outside of each UV island to keep
        # hardware filtering continuous at the face/scalp seam.
        data = np.zeros((int(labels.max()) + 1, 4), np.uint8)
        data[labels[interior]] = layer[interior]
        layer[gutter] = data[labels[gutter]]
        layer[excluded, 3] = 0
        Image.fromarray(layer).save(Path(directory) / f"view-{obs.slot}.png", compress_level=2)
        direction = -cam.rotation.T @ cam.translation - center
        views.append(
            {
                "slot": obs.slot,
                "direction": (direction / np.linalg.norm(direction)).tolist(),
                "size": size,
            }
        )
    if views:
        data = np.zeros((int(labels.max()) + 1, channels), np.uint8)
        data[labels[interior]] = exact[interior]
        exact[gutter] = data[labels[gutter]]
        exact[excluded] = 0
        if has_bottom:
            # The PNG decoder can premultiply by A. Keep alpha above 0.5 so it
            # also preserves the other three independent confidence channels.
            exact[:, :, 3] = 128 + np.rint(exact[:, :, 3] * (127 / 255)).astype(np.uint8)
        Image.fromarray(exact).save(Path(directory) / "view-coverage.png", compress_level=2)
    if legacy_atlas is not None:
        # Filter premultiplied colour with its support to avoid a dark UV halo.
        mix = 0.76 * coverage * np.clip(votes / 0.025, 0, 1)
        if balance_legacy:
            # The historical hair atlas can contain a dedicated rear photograph.
            # Only the anterior facial chart has overlap with these skin patches.
            face_chart = uv[faces, 0].max(1) < 0.775
            mix *= (ids >= 0) & face_chart[ids]
        combined *= (mix / np.maximum(votes, 1e-12))[:, :, None]
        shape = legacy_atlas.shape[1::-1]
        mix = cv2.resize(mix, shape, interpolation=cv2.INTER_LINEAR)
        color = cv2.resize(combined, shape, interpolation=cv2.INTER_LINEAR)
        delta = color - legacy_atlas * mix[:, :, None]
        # Preserve the low-frequency exposure of the full multi-view capture
        # (including video). Add the measured local detail of the sharper stills.
        radius = max(1.0, shape[0] * 0.007)
        support = cv2.GaussianBlur(mix, (0, 0), radius)
        broad_delta = cv2.GaussianBlur(delta, (0, 0), radius) / np.maximum(support[:, :, None], 1e-5)
        if balance_legacy:
            # Transfer only broad light and colour, keeping original camera
            # detail, UV alignment, and unsupported areas exactly as archived.
            correction = mix[:, :, None] * broad_delta
        else:
            correction = delta - 0.90 * mix[:, :, None] * broad_delta
        legacy_atlas[:] = np.rint(legacy_atlas + correction).clip(0, 255).astype(np.uint8)
    return views
