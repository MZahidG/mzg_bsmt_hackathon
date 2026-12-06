"""Photo projection onto a fixed UV atlas with a depth-tested visibility mask."""

from functools import lru_cache

import cv2
import numpy as np

from reconstruction.fast.profile import supported_rows
from geometry.surface import SCALP_UV_CENTER, SCALP_UV_RADII, boundary, normals, subdivide, template
from preprocessing.vision import profile_direction


_FINE_POWER = 2.2


def raster_fragments(points, shape):
    """Yield a triangle's covered pixel rectangle and barycentric coordinates."""
    h, w = shape
    lo = np.maximum(np.floor(points.min(axis=0)).astype(int), 0)
    hi = np.minimum(np.ceil(points.max(axis=0)).astype(int) + 1, [w, h])
    if np.any(hi <= lo):
        return None
    x, y = np.meshgrid(
        np.arange(lo[0], hi[0], dtype=np.float32), np.arange(lo[1], hi[1], dtype=np.float32)
    )
    a, b, c = points
    d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
    if abs(d) < 1e-7:
        return None
    q = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / d
    r = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / d
    valid = (q >= -0.0001) & (r >= -0.0001) & (q + r <= 1.0001)
    return np.s_[lo[1] : hi[1], lo[0] : hi[0]], q, r, valid


def source_depth_buffer(xy, depth, faces, image_shape):
    h, w = image_shape[:2]
    scale = min(1, 480 / max(h, w))
    buffer = np.full((int(np.ceil(scale * h)), int(np.ceil(scale * w))), np.inf, dtype=np.float32)
    points = np.asarray(xy * scale, np.float32)
    for tri in faces:
        frag = raster_fragments(points[tri], buffer.shape)
        if frag is None:
            continue
        box, q, r, valid = frag
        a, b, c = depth[tri]
        z = 1 / ((1 - q - r) / a + q / b + r / c)
        np.minimum(buffer[box], z, out=buffer[box], where=valid)
    return buffer, scale


@lru_cache(maxsize=2)
def face_chart(levels):
    vertices, faces, uv = template()
    parents = []
    for _ in range(levels):
        vertices, faces, uv, edges = subdivide(vertices, faces, uv)
        parents.append(edges)
    return faces, uv, parents


@lru_cache(maxsize=4)
def uv_raster(size, levels=0):
    faces, uv, _ = face_chart(levels)
    tex = np.round(np.stack([uv[:, 0], 1 - uv[:, 1]], axis=1) * (size - 1), 5).astype(np.float32)
    ids = np.full((size, size), -1, dtype=np.int16)
    qs, rs = [np.zeros_like(ids, dtype=np.float32) for _ in range(2)]
    for i, tri in enumerate(faces):
        frag = raster_fragments(tex[tri], ids.shape)
        if frag is None:
            continue
        box, q, r, valid = frag
        ids[box][valid], qs[box][valid], rs[box][valid] = i, q[valid], r[valid]
    return ids, qs, rs


def point_colors(rgb, xy):
    h, w = rgb.shape[:2]
    x, y = np.rint(xy).astype(int).T
    return rgb[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)].astype(float)


def source_inputs(observations, cameras, vertices, faces):
    vn = normals(vertices, faces)
    patches = np.array(
        [50, 101, 117, 118, 119, 123, 147, 187, 205, 280, 330, 346, 347, 348, 352, 376, 411, 425]
    )
    sources = []
    for obs, cam in zip(observations, cameras):
        h, w = obs.rgb.shape[:2]
        rgb = obs.rgb
        projected, depth = cam.project(vertices)
        xy = projected.copy()
        profile = obs.metrics.get("profile") if len(obs.landmarks) < len(vertices) else None
        if profile:
            # Pin the profile projection locally to three actual observed image features.
            right = profile_direction(obs) == 1
            eye = vertices[[33, 133] if right else [263, 362]].mean(axis=0)
            anchors = np.vstack([eye, vertices[61 if right else 291], vertices[4]])
            recorded = np.asarray([profile["eye"], profile["mouth"], profile["noseTip"]]) * [w, h]
            anchor_xy = cam.project(anchors)[0]
            span = max(40.0, profile["bounds"][3] * h)
            distances = np.linalg.norm(xy[:, None] - anchor_xy[None], axis=2)
            influence = np.exp(-0.5 * (distances / (span * 0.13)) ** 2)
            correction = np.clip(recorded - anchor_xy, -span * 0.035, span * 0.035)
            xy += influence @ correction / np.maximum(1.0, influence.sum(1, keepdims=True))
        else:
            xy = obs.landmarks[: len(vertices), :2] * [w, h]
        visible = cam.visibility(vertices, vn)
        zbuf, scale = source_depth_buffer(xy, depth, faces, rgb.shape)
        # Interior material points have one calibrated projection per camera.
        # Independent 2D tracker residuals can double an eyelid or displace a
        # nostril. Keep their correction at the silhouette, where missing it
        # would let the cheek sample the background.
        displacement = xy - projected
        trust_landmark = np.clip((0.38 - visible[:, None]) / 0.34, 0, 1)
        trust_landmark = trust_landmark**2 * (3.0 - 2.0 * trust_landmark)
        if profile:
            trust_landmark[:] = 1
        atlas_xy = (projected + trust_landmark * displacement).astype(np.float32)
        atlas_z, _ = source_depth_buffer(atlas_xy, depth, faces, rgb.shape)
        cheek = patches[visible[patches] > 0.18]
        skin = np.median(point_colors(rgb, xy[cheek if len(cheek) else patches]), axis=0)
        # Compare the same diffuse cheek patches in both images. Independent
        # medians of two visible halves would mistake side lighting for a change
        # in exposure or white balance. Average over a small source-space patch
        # so an isolated coloured pixel cannot determine the correction.
        neighborhood = cv2.GaussianBlur(rgb, (0, 0), max(1.0, np.ptp(xy[:, 1]) * 0.009))
        cheek_samples = point_colors(neighborhood, xy[patches])
        xs, ys = np.clip(xy.min(axis=0).astype(int), 0, [w - 1, h - 1])
        xe, ye = np.clip(xy.max(axis=0).astype(int) + 1, [xs + 1, ys + 1], [w, h])
        face_crop = cv2.resize(rgb[ys:ye, xs:xe], (224, 224), interpolation=cv2.INTER_AREA)
        sharp = float(cv2.Laplacian(cv2.cvtColor(face_crop, cv2.COLOR_RGB2GRAY), cv2.CV_32F).var())
        sources.append(
            dict(
                rgb=rgb,
                xy=xy.astype(np.float32),
                atlas_xy=atlas_xy,
                atlas_z=atlas_z,
                depth=depth.astype(np.float32),
                visible=visible.astype(np.float32),
                zbuf=zbuf,
                scale=scale,
                skin=skin,
                cheek_samples=cheek_samples,
                sharp=sharp,
                face_sampling_px_per_model_mm=float(cam.focal / np.median(depth)),
                profile_edge=np.asarray(profile["outline"]) * [w, h] if profile else None,
                profile_direction=profile_direction(obs) or (1 if obs.slot == "right90" else -1),
            )
        )
    ref = min(range(len(observations)), key=lambda i: abs(observations[i].yaw))
    median_sharp = np.median([s["sharp"] for s in sources])
    for s, obs in zip(sources, observations):
        common = (sources[ref]["visible"][patches] > 0.30) & (s["visible"][patches] > 0.30)
        if not getattr(obs, "photometry_calibrated", False) and np.count_nonzero(common) >= 3:
            ratios = (sources[ref]["cheek_samples"][common] + 5) / (s["cheek_samples"][common] + 5)
            gain = np.median(ratios, axis=0)
        else:
            gain = np.ones(3)
        # Skin is seen under different angles and illuminants. Only partially
        # correct the observed ratio to keep genuine shading and complexion.
        s["gain"] = np.clip(gain**0.30, 0.90, 1.10).astype(np.float32)
        s["quality"] = np.clip(np.sqrt((s["sharp"] + 1) / (median_sharp + 1)), 0.45, 1.6)
        if s["profile_edge"] is not None:
            s["quality"] *= 0.45
    return sources, sources[ref]["skin"]


def _photographic_bands(rgb, sampling):
    # Use model-space width for the frequency split: the same detail band in
    # a near still and a distant video frame occupies different pixel counts.
    mid = cv2.GaussianBlur(rgb, (0, 0), np.clip(sampling * 2.4, 1.3, 28))
    sigma = np.clip(sampling * 5.5, 2.8, 65)
    low = cv2.GaussianBlur(rgb, (0, 0), sigma)
    # Relative edge energy after a second blur distinguishes an in-focus
    # corner of a still from a locally soft one. Textureless patches carry
    # no evidence either way. This map only selects existing colour samples.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    fine = cv2.GaussianBlur(gray, (0, 0), 0.6)
    coarse = cv2.GaussianBlur(gray, (0, 0), 1.6)
    energy = cv2.GaussianBlur(np.abs(fine - coarse), (0, 0), sigma)
    structure = cv2.GaussianBlur(np.abs(fine - cv2.GaussianBlur(fine, (0, 0), 3.6)), (0, 0), sigma)
    focus = np.clip((energy + 1.6) / (0.46 * structure + 1.6), 0.65, 1.35)
    # A source pixel passes through the atlas sampler and the display
    # sampler. Recover some of the luminance contrast those two filters
    # lose, bounded by actual neighbours. Local maxima/minima cannot grow.
    local_min = cv2.erode(gray, np.ones((3, 3), np.uint8))
    local_max = cv2.dilate(gray, np.ones((3, 3), np.uint8))
    residual = gray - cv2.GaussianBlur(gray, (0, 0), 1.05)
    delta = np.clip(residual * 0.5, -4.0, 4.0)
    delta = np.clip(delta, local_min - gray, local_max - gray)
    delta = np.clip(delta, -rgb.min(2).astype(np.float32), 255.0 - rgb.max(2))
    rgb = np.rint(rgb.astype(np.float32) + delta[..., None]).astype(np.uint8)
    return rgb, mid, low, focus


def _face_photos(sources, observations, cameras, skin_cleanup):
    # A turn video often contributes several nearly coincident views. Group their
    # votes by camera direction so a burst does not outweigh a sharper still.
    directions = np.stack([cam.rotation[2] for cam in cameras])
    cosine = np.clip(directions @ directions.T, -1, 1)
    angular_distance = np.arccos(cosine)
    video = np.asarray([ob.source == "video" for ob in observations])
    same_capture_kind = video[:, None] == video[None, :]
    duplicates = (same_capture_kind * np.exp(-0.5 * (angular_distance / np.deg2rad(18)) ** 2)).sum(1)
    captures = []
    for source, ob in zip(sources, observations):
        crop = getattr(ob, "texture_rgb", None)
        transform = getattr(ob, "texture_transform", None)
        if crop is None or transform is None:
            captures.append((ob.rgb, None))
        else:
            transform = np.asarray(transform, dtype=np.float32)
            if transform.shape != (4,) or not np.isfinite(transform).all() or np.any(transform[:2] <= 0):
                raise ValueError("Yüksek çözünürlüklü doku kırpmasının koordinatları geçersiz.")
            captures.append((crop, transform))
            source["face_sampling_px_per_model_mm"] *= float(np.sqrt(transform[:2].prod()))
    sampling = np.array([s["face_sampling_px_per_model_mm"] for s in sources])
    relative_sampling = np.clip(sampling / np.median(sampling), 0.18, 3.5)
    photos = []
    for i, (s, ob, (rgb, transform)) in enumerate(zip(sources, observations, captures)):
        if skin_cleanup:
            from .skin import reduce_red_spots

            points = ob.landmarks
            if transform is not None:
                xy = points[:, :2] * ob.rgb.shape[1::-1] * transform[:2] + transform[2:]
                points = xy / rgb.shape[1::-1]
            rgb, s["skin_cleanup"] = reduce_red_spots(rgb, points)
        bands = _photographic_bands(rgb, sampling[i])
        density = relative_sampling[i] ** 2
        # Preserve each capture direction's total vote even after the high
        # frequency weights have been raised to their selection exponent.
        detail_vote = density / duplicates[i] ** (1 / _FINE_POWER)
        photos.append((bands, density / duplicates[i], detail_vote, transform))
    return photos


def _refined_projections(vertices, surface, cameras, sources):
    refined, triangles, _ = surface
    chart_faces, _, parents = face_chart(2)
    if not np.array_equal(triangles, chart_faces):
        raise ValueError("Ayrıntılı yüzey ile doku üçgenleri eşleşmiyor.")
    vn = normals(refined, triangles)
    projected = []
    for cam, source in zip(cameras, sources):
        residual = source["atlas_xy"] - cam.project(vertices)[0]
        # Use the coherent coarse surface to choose a photograph, and the
        # measured fine surface below to reject hidden texels. Otherwise a
        # small change of normal at a pore can switch its source camera.
        support = source["visible"]
        for edges in parents:
            residual = np.vstack([residual, residual[edges].mean(1)])
            support = np.r_[support, support[edges].mean(1)]
        xy, depth = cam.project(refined)
        xy = (xy + residual).astype(np.float32)
        zbuf, scale = source_depth_buffer(xy, depth, triangles, source["rgb"].shape)
        projected.append(
            dict(
                source,
                atlas_xy=xy,
                depth=depth.astype(np.float32),
                visible=cam.visibility(refined, vn).astype(np.float32),
                angular_support=support.astype(np.float32),
                atlas_z=zbuf,
                scale=scale,
            )
        )
    return projected


def sample_atlas(
    vertices,
    faces,
    uv,
    observations,
    cameras,
    size,
    progress,
    *,
    skin_cleanup=False,
    prepared=None,
    fitted_surface=None,
):
    sources, skin = (
        prepared if prepared is not None else source_inputs(observations, cameras, vertices, faces)
    )
    sources = [dict(source) for source in sources]
    photos = _face_photos(sources, observations, cameras, skin_cleanup)
    projections = sources
    projection_faces = faces
    if fitted_surface is not None:
        projections = _refined_projections(vertices, fitted_surface, cameras, sources)
        projection_faces = fitted_surface[1]
    ids, qs, rs = uv_raster(size, 2 if fitted_surface is not None else 0)
    atlas = np.full((size, size, 3), 0, dtype=np.uint8)
    total_w = np.zeros((size, size), np.float32)
    shares = np.zeros(len(sources))
    detail_shares = np.zeros(len(sources))
    for y in range(0, size, 96):
        strip = slice(y, min(size, y + 96))
        tile_ids = ids[strip]
        valid = tile_ids >= 0
        if not np.any(valid):
            continue
        tri = projection_faces[tile_ids[valid]]
        q, r = qs[strip][valid], rs[strip][valid]
        b = np.stack([1 - q - r, q, r], axis=1)
        color = np.zeros((len(b), 3), np.float32)
        mid_bands = []
        fine_bands = []
        detail_w = []
        source_w = []
        for source, (bands, vote, detail_vote, transform) in zip(projections, photos):
            rgb, mid, low, focus_map = bands
            # A UV texel's barycentric coordinates describe a point in the
            # triangle plane. Perspective projection weights image XY by depth.
            homogeneous = b * source["depth"][tri]
            depths = homogeneous.sum(1)
            xy = np.einsum("ni,nij->nj", homogeneous, source["atlas_xy"][tri]) / depths[:, None]
            cosine = np.einsum("ni,ni->n", b, source["visible"][tri])
            coarse_angle = source.get("angular_support", source["visible"])
            support = np.einsum("ni,ni->n", b, coarse_angle[tri])
            h, w = source["rgb"].shape[:2]
            inside = (xy[:, 0] >= 0) & (xy[:, 0] < w - 1) & (xy[:, 1] >= 0) & (xy[:, 1] < h - 1)
            edge = source["profile_edge"]
            if edge is not None:
                limit = np.interp(xy[:, 1], edge[:, 1], edge[:, 0])
                inside &= supported_rows(edge, xy[:, 1]) & (
                    source["profile_direction"] * (limit - xy[:, 0]) >= 1.5
                )
            zbuf = source["atlas_z"]
            ix, iy = np.rint(xy * source["scale"]).astype(int).T
            front = zbuf[iy.clip(0, zbuf.shape[0] - 1), ix.clip(0, zbuf.shape[1] - 1)]
            if transform is not None:
                xy = xy * transform[:2] + transform[2:]
                th, tw = rgb.shape[:2]
                inside &= (xy[:, 0] >= 0) & (xy[:, 0] < tw - 1) & (xy[:, 1] >= 0) & (xy[:, 1] < th - 1)
            # 2.5 mm tolerance accommodates z-buffer quantization near steep edges.
            weight = (
                inside * (depths < front + 2.5) * np.clip(cosine / 0.25, 0, 1)
                * np.clip(support, 0, 1) ** 4 * source["quality"]
            ).astype(np.float32)
            # cv2.remap limits each output dimension to int16; use packed tile maps.
            xmap, ymap = (np.full(tile_ids.shape, -1, np.float32) for _ in range(2))
            xmap[valid], ymap[valid] = xy.T
            # Gentle cubic reconstruction preserves the source sampling bandwidth.
            # Only the slowly varying lighting and colour are averaged broadly.
            px = cv2.remap(rgb, xmap, ymap, cv2.INTER_CUBIC)[valid]
            middle = cv2.remap(mid, xmap, ymap, cv2.INTER_LINEAR)[valid] * source["gain"]
            blurred = cv2.remap(low, xmap, ymap, cv2.INTER_LINEAR)[valid]
            focus = cv2.remap(focus_map, xmap, ymap, cv2.INTER_LINEAR)[valid]
            smooth = blurred * source["gain"]
            mid_bands.append(middle - smooth)
            fine_bands.append(px * source["gain"] - middle)
            source_w.append(weight * vote)
            detail_w.append(weight * detail_vote * focus)
            color += smooth * source_w[-1][:, None]
        source_w = np.asarray(source_w)
        norm = source_w.sum(axis=0)
        color /= np.maximum(norm[:, None], 1e-8)
        # Use the narrower angular response for pores and edges. Normalise
        # before exponentiation to preserve grazing-angle coverage.
        detail = np.asarray(detail_w)
        detail /= np.maximum(detail.max(axis=0), 1.0e-15)
        mid_weights = detail**2
        mid_weights /= np.maximum(mid_weights.sum(axis=0), 1.0e-15)
        detail **= _FINE_POWER
        detail /= np.maximum(detail.sum(axis=0), 1.0e-15)
        for mid_weight, fine_weight, mid, fine in zip(mid_weights, detail, mid_bands, fine_bands):
            color += mid_weight[:, None] * mid + fine_weight[:, None] * fine
        atlas[strip][valid] = np.clip(np.rint(color), 0, 255).astype(np.uint8)
        total_w[strip][valid] = norm
        shares += (source_w / np.maximum(norm, 1e-8)).sum(axis=1)
        detail_shares += detail.sum(1)
        progress(
            54 + round(29 * (strip.stop / size)), "Görünür fotoğraf pikselleri UV atlasına işleniyor"
        )

    measured = total_w >= 0.0001
    if measured.sum() < (ids >= 0).sum() * 0.5:
        raise ValueError("Doku için görünür fotoğraf kapsamı yetersiz.")
    # Fill small sampling holes and six texels of atlas gutter by nearest observed texel.
    # OpenCV's labelled distance transform avoids allocating float64 EDT grids at 2K.
    dist, labels = cv2.distanceTransformWithLabels(
        (~measured).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    lut = np.zeros((int(labels.max()) + 1, 3), np.uint8)
    lut[labels[measured]] = atlas[measured]
    fill = ~measured & ((ids >= 0) | (dist < 6))
    atlas[fill] = lut[labels[fill]]
    atlas[~measured & ~fill] = np.clip(skin, 0, 255)
    # The posterior UV disk carries a low-frequency boundary-to-skin interpolation.
    # No unseen hair, ears or scalp texture is inferred from unrelated photos.
    ring = boundary(faces)
    border = vertices[ring]
    center = (border.max(axis=0) + border.min(axis=0)) / 2
    ellipse = (border[:, :2] - center[:2]) / np.maximum(np.ptp(border[:, :2], axis=0) / 2, 1)
    theta = np.arctan2(ellipse[:, 1], ellipse[:, 0])
    sx = np.rint(uv[ring, 0] * (size - 1)).astype(int)
    sy = np.rint((1 - uv[ring, 1]) * (size - 1)).astype(int)
    border_colors = lut[labels[sy, sx]]
    cx, cy = SCALP_UV_CENTER
    rx, ry = SCALP_UV_RADII
    xmin, xmax = int((cx - rx) * size) - 3, min(size, int((cx + rx) * size) + 4)
    ymin, ymax = int((1 - cy - ry) * size) - 3, min(size, int((1 - cy + ry) * size) + 4)
    y, x = np.mgrid[ymin:ymax, xmin:xmax]
    dx, dy = (x / (size - 1) - cx) / rx, (1 - cy - y / (size - 1)) / ry
    angle = np.arctan2(dy, dx)
    blend = np.clip(np.hypot(dx, dy), 0, 1) ** 8
    for i in range(3):
        palette = np.interp(angle, theta, border_colors[:, i], period=2 * np.pi)
        atlas[ymin:ymax, xmin:xmax, i] = (blend * palette + (1 - blend) * skin[i]).astype(np.uint8)
    frac = np.divide(shares, shares.sum()).tolist()
    for s, fraction in zip(sources, detail_shares / max(detail_shares.sum(), 1)):
        s["face_detail_fraction"] = float(fraction)
    coverage = float(measured.sum() / (ids >= 0).sum())
    return atlas, frac, coverage, sources
