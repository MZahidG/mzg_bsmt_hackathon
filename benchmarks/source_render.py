"""Render the measured facial patch into a source camera (offline, unlit, perspective corrected)."""

import cv2
import numpy as np

from reconstruction.fast import Camera
from texture.atlas import raster_fragments


def render_source(vertices, faces, uv, atlas, camera):
    w, h = camera["image_size"]
    cam = Camera(
        np.asarray(camera["rotation"]),
        np.asarray(camera["translation_mm"]),
        camera["focal_px"],
        camera["center_px"],
    )
    xy, depth = cam.project(vertices)
    zbuf = np.full((h, w), np.inf, dtype=np.float32)
    tex = np.zeros((h, w, 2), dtype=np.float32)
    for tri in faces:
        frag = raster_fragments(xy[tri].astype(np.float32), (h, w))
        if frag is None:
            continue
        box, q, r, valid = frag
        z = depth[tri]
        bary = np.stack([(1 - q - r) / z[0], q / z[1], r / z[2]], axis=-1)
        dist = 1 / bary.sum(axis=-1)
        visible = valid & (dist < zbuf[box])
        frag_uv = (bary @ uv[tri]) * dist[:, :, None]
        zbuf[box][visible] = dist[visible]
        tex[box][visible] = frag_uv[visible]
    tex[:, :, 0] *= atlas.shape[1] - 1
    tex[:, :, 1] = (1 - tex[:, :, 1]) * (atlas.shape[0] - 1)
    return cv2.remap(atlas, tex, None, cv2.INTER_LINEAR), np.isfinite(zbuf)
