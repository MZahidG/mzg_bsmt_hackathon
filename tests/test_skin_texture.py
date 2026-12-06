import cv2
import numpy as np
import pytest

from geometry.surface import template
from texture.skin import reduce_red_spots


def face_source(tone):
    vertices, _, _ = template()
    xy = vertices[:, :2] * [1.6, -1.6] + [160, 145]
    y, x = np.mgrid[:320, :320]
    # Fine, neutral lightness texture. Darker skin also has local red contrast.
    rgb = np.asarray(tone) + (2 * np.sin(1.1 * x) * np.cos(1.3 * y))[:, :, None]
    red = np.array([6, -44, -33])
    centers = [xy[5], xy[70], xy[0], xy[59], [10, 10]]
    for cx, cy in centers:
        rgb += np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 9)[:, :, None] * red
    # A neutral brown mark at the cheek is separate from the red spot.
    cx, cy = xy[50]
    rgb -= np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 9)[:, :, None] * np.asarray(tone) * 0.35
    return rgb.clip(0, 255).astype(np.uint8), xy / 320


@pytest.mark.parametrize("tone", [(222, 166, 140), (135, 88, 69)])
def test_compact_redness_is_reduced_with_facial_features_and_texture_preserved(tone):
    rgb, landmarks = face_source(tone)
    snapshot = rgb.copy()
    cleaned, stats = reduce_red_spots(rgb, landmarks)
    assert np.array_equal(rgb, snapshot)
    assert stats["patches"] == 1
    assert 2 < stats["changed_pixels"] < stats["eligible_pixels"] * 0.01
    x, y = np.rint(landmarks[5] * 320).astype(int)
    before = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(float)
    after = cv2.cvtColor(cleaned, cv2.COLOR_RGB2LAB).astype(float)
    baseline = before[y, x + 11, 1]
    assert after[y, x, 1] - baseline < 0.35 * (before[y, x, 1] - baseline)
    target = np.s_[y - 10 : y + 11, x - 10 : x + 11]
    outside = np.ones(rgb.shape[:2], bool)
    outside[target] = False
    assert np.array_equal(cleaned[outside], rgb[outside])


def test_sparse_profile_and_uniform_source_remain_untouched():
    rgb, landmarks = face_source((180, 130, 102))
    sparse, stats = reduce_red_spots(rgb, landmarks[:5])
    assert sparse is rgb and stats["changed_pixels"] == 0
    rgb[:] = (180, 130, 102)
    uniform, stats = reduce_red_spots(rgb, landmarks)
    assert uniform is rgb and stats["patches"] == 0
