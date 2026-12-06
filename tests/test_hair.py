from pathlib import Path
import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from geometry.surface import complete_cranium, template, SCALP_UV_CENTER
from reconstruction.fast import Camera
from texture.hair import fit_volume, scalp_basis


def test_photographic_volume_fit_and_chart_spacing():
    face, facets, uv = template()
    full, _, atlas, _, seam = complete_cranium(face, facets, uv, np.ones(len(face)))
    n = len(seam)
    step = np.linalg.norm(
        atlas[len(face) : len(face) + n] - atlas[len(face) + n : len(face) + 2 * n], axis=1
    )
    assert 1024 * step.min() > 7 and np.allclose(atlas[-1], SCALP_UV_CENTER)
    modes = scalp_basis(full, len(face), n)
    assert not modes[: len(face) + n].any()
    target = full + np.einsum("nmc,m->nc", modes, [11, 16, 3, 4, 6, 2])
    masks = []
    cams = []
    for yaw in (0, -45, 45):
        rotation = np.diag([1.0, -1.0, -1.0]) @ Rotation.from_euler("y", yaw, degrees=True).as_matrix()
        cam = Camera(rotation, np.array([0.0, 0.0, 570.0]), 880, np.array([320.0, 260.0]))
        mask = np.zeros((520, 640), np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(cam.project(target)[0]).astype(np.int32)), 1)
        cams.append(cam)
        masks.append(dict(labels=mask, offset=np.zeros(2), ratio=1.0))
    coefficients, stats = fit_volume(full, len(face), n, cams, masks)
    assert np.max(coefficients) > 3
    assert (
        stats["median_support_residual_after_model_mm"]
        < stats["median_support_residual_before_model_mm"] * 0.7
    )


def test_london_hair_atlas_preserves_measured_and_unknown_regions(tmp_path):
    from preprocessing import analyze
    from reconstruction import run

    base = Path("runtime/london/001")
    if not base.exists():
        pytest.skip("Yerel London çekimleri gerekiyor.")
    observations = [analyze(base / (s + ".jpg"), s) for s in ("front", "right45", "left45")]
    result = run(observations, tmp_path, engine="fast")
    scalp = result["scalp"]
    assert scalp["hair_exemplar_source"] in ("front", "right45", "left45")
    assert scalp["cranial_chart_texels"] > 130000
    assert 0.10 < scalp["cranial_area_observed_fraction"] < 0.95
    assert (
        scalp["median_support_residual_after_model_mm"]
        < scalp["median_support_residual_before_model_mm"]
    )
    with np.load(tmp_path / "model.npz") as m:
        cap = m["confidence"][result["geometry_counts"]["face_vertices"] :]
        assert (cap == 0).any() and np.max(cap) > 0.15 and np.max(cap) <= 0.421
