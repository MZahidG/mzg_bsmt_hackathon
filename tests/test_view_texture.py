import numpy as np
import os
import pytest
from PIL import Image

from preprocessing.vision import Observation
from reconstruction.fast import Camera
from texture.views import bake_views, protect_lining


@pytest.mark.parametrize("slot", ["front", "bottom"])
def test_projected_photo_stays_on_visible_uv_and_preserves_hidden_atlas(tmp_path, slot):
    xy = np.array([[-20, -20], [20, -20], [0, 20]])
    vertices = np.vstack((np.column_stack((xy, [10] * 3)), np.column_stack((xy, [0] * 3))))
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    uv = np.array([[0.05, 0.1], [0.45, 0.1], [0.25, 0.9], [0.55, 0.1], [0.95, 0.1], [0.75, 0.9]])
    camera = Camera(
        np.diag([1.0, -1.0, -1.0]), np.array([0.0, 0.0, 100.0]), 100.0, np.array([48.0, 48.0])
    )
    y, x = np.indices((96, 96))
    rgb = np.stack((x * 2, y * 2, np.full_like(x, 55)), axis=2).astype(np.uint8)
    obs = Observation(slot=slot, rgb=rgb, landmarks=np.tile([[0.5, 0.5, 0]], (468, 1)))
    mask = {"labels": np.ones((96, 96), np.uint8), "ratio": 1.0, "offset": np.zeros(2)}
    atlas = np.full((64, 64, 3), 170, np.uint8)
    views = bake_views(
        tmp_path, vertices, faces, uv, [(obs, camera, mask)], 64, False, legacy_atlas=atlas
    )
    np.testing.assert_allclose(views[0]["direction"], [0, 0, 1])
    with Image.open(tmp_path / f"view-{slot}.png") as img:
        rgba = np.asarray(img)
    with Image.open(tmp_path / "view-coverage.png") as img:
        coverage = np.asarray(img)
    if slot == "bottom":
        assert tuple(coverage[32, 16]) == (0, 0, 0, 255)
        assert tuple(coverage[32, 48]) == (0, 0, 0, 128)
    else:
        assert tuple(coverage[32, 16]) == (255, 0, 0) and np.all(coverage[32, 48] == 0)
    assert rgba[32, 16, 3] == 255 and rgba[32, 48, 3] == 128
    assert abs(int(rgba[32, 16, 0]) - 96) <= 3
    assert rgba[26, 16, 1] < rgba[37, 16, 1] and rgba[32, 16, 2] == 55
    assert 145 < atlas[32, 16, 2] < 170 and np.all(atlas[32, 48] == 170)


@pytest.mark.parametrize("channels", [3, 4])
def test_inferred_lining_controls_exact_and_orbit_visibility_without_mutating_parent(tmp_path, channels):
    original = tmp_path / "original"
    original.mkdir()
    rgba = np.full((8, 8, 4), [68, 81, 53, 225], np.uint8)
    confidence = np.full((8, 8, channels), 191, np.uint8)
    for slot, pixels in (("front", rgba), ("coverage", confidence)):
        path = original / f"view-{slot}.png"
        Image.fromarray(pixels).save(path)
        os.link(path, tmp_path / path.name)
    mask = np.zeros((16, 16), np.uint8)
    mask[4:12, 4:12] = 255
    protect_lining(tmp_path, [{"slot": "front"}], mask)
    with Image.open(tmp_path / "view-front.png") as image:
        assert tuple(np.array(image)[4, 4]) == (68, 81, 53, 128)
        assert tuple(np.array(image)[0, 0]) == (68, 81, 53, 225)
    with Image.open(tmp_path / "view-coverage.png") as image:
        assert tuple(np.array(image)[4, 4]) == ((0, 0, 0, 128) if channels == 4 else (0, 0, 0))
        assert np.all(np.array(image)[0, 0] == 191)
    with Image.open(original / "view-front.png") as image:
        np.testing.assert_array_equal(image, rgba)
    with Image.open(original / "view-coverage.png") as image:
        np.testing.assert_array_equal(image, confidence)


def test_measured_oval_stays_visible_at_its_camera_and_lined_in_free_orbit(tmp_path):
    vertices = np.array([[-20, -20, 0], [20, -20, 0], [0, 20, 0]])
    faces = np.array([[0, 1, 2]])
    uv = np.array([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]])
    camera = Camera(np.diag([1., -1., -1.]), np.array([0., 0., 100.]), 100., np.array([48., 48.]))
    mask = {"labels": np.ones((96, 96), np.uint8), "ratio": 1., "offset": np.zeros(2)}
    obs = Observation(slot="front", rgb=np.full((96, 96, 3), 72, np.uint8),
                      landmarks=np.tile([[0.5, 0.5, 0.]], (468, 1)))
    lining = np.full((64, 64), 255, np.uint8)
    observed = np.zeros_like(lining)
    observed[30:34, 30:34] = 255
    bake_views(tmp_path, vertices, faces, uv, [(obs, camera, mask)], 64, False, lining_mask=lining,
               nasal_visibility={"front": observed})
    with Image.open(tmp_path / "view-front.png") as image:
        assert np.asarray(image)[32, 32, 3] == 128
    with Image.open(tmp_path / "view-coverage.png") as image:
        assert np.asarray(image)[32, 32, 0] == 255
        assert np.asarray(image)[38, 32, 0] == 0
