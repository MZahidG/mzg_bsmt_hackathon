import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from geometry.cranium import apply_outline, fit_outline, refine_shell
from geometry.quality import inspect
from geometry.surface import complete_cranium, template
from reconstruction.fast import Camera


def test_outline_follows_observed_asymmetric_head_and_preserves_facial_shape():
    face, triangles, uv = template()
    v, f, uv, _, seam = complete_cranium(face, triangles, uv, np.ones(len(face)))
    angles = (-55, 0, 55)
    cameras = [
        Camera(
            np.diag([1.0, -1.0, -1.0]) @ Rotation.from_euler("y", angle, degrees=True).as_matrix(),
            np.array([0.0, 0.0, 570.0]),
            980,
            np.array([320.0, 280.0]),
        )
        for angle in angles
    ]
    # An asymmetric broad bulge defined directly in 3D, independent of the fitted basis.
    coords = v[len(face) :]
    target = v.copy()
    free = np.minimum(1, np.tile(np.arange(14)[:, None] / 4, (1, len(seam)))).ravel()
    # Placed on the upper side of the vault, where the oblique views see a silhouette.
    crown = coords[:, 1].max() - 50
    dist = ((coords[:, 0] + 44) / 45) ** 2 + ((coords[:, 1] - crown) / 32) ** 2
    target[len(face) :, 1] += 18 * np.exp(-0.5 * dist) * np.r_[free, 0]
    masks = []
    for cam in cameras:
        image = np.zeros((560, 640), np.uint8)
        pixels = cam.project(target)[0].round().astype(np.int32)
        for tri in pixels[f]:
            cv2.fillConvexPoly(image, tri, 1)
        masks.append(dict(labels=image, ratio=1.0, offset=np.zeros(2)))
    coeffs, stats = fit_outline(v, f, uv, len(face), len(seam), cameras, masks)
    revised = apply_outline(v, uv, len(face), len(seam), coeffs)
    assert np.array_equal(revised[: len(face) + len(seam)], v[: len(face) + len(seam)])
    assert stats["outline_views"] == 3 and np.linalg.norm(revised - v, axis=1).max() > 3
    assert stats["outline_residual_after_model_mm"] < 0.7 * stats["outline_residual_before_model_mm"]
    no_fit, _ = fit_outline(v, f, uv, len(face), len(seam), cameras, [None] * len(masks))
    assert np.array_equal(apply_outline(v, uv, len(face), len(seam), no_fit), v)


def test_cranial_interpolation_preserves_knots_uv_and_closed_mesh():
    face, triangles, uv = template()
    v, f, uv, _, seam = complete_cranium(face, triangles, uv, np.ones(len(face)))
    new_v, new_f, new_uv = refine_shell(v, f, uv, len(face), len(seam))
    n = len(seam)
    assert np.array_equal(new_v[: len(face)], face)
    assert np.array_equal(
        new_v[len(face) : -1].reshape(-1, n, 3)[::2], v[len(face) : -1].reshape(-1, n, 3)
    )
    assert np.array_equal(
        new_uv[len(face) : -1].reshape(-1, n, 2)[::2], uv[len(face) : -1].reshape(-1, n, 2)
    )
    q = inspect(new_v, new_f, new_uv)
    assert q["boundary_edges"] == q["nonmanifold_edges"] == 0
    assert q["self_intersecting_pairs"] == 0
