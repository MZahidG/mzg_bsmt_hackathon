from types import SimpleNamespace

import numpy as np

from preprocessing.illumination import normalized_luminance, stabilize_landmarks


def test_shape_input_keeps_local_features_under_exposure_and_color_change():
    y, x = np.mgrid[-1:1:180j, -1:1:240j]
    signal = 102 + 15 * np.sin(8 * x) + 10 * np.cos(11 * y)
    rgb = np.rint(signal[..., None] * [1.15, 0.91, 0.8]).astype(np.uint8)
    illuminated = np.rint(rgb * (0.83 * np.exp(0.28 * x + 0.12 * y))[..., None]
                          * [1.12, 1., 0.84]).astype(np.uint8)
    points = np.linspace(0.18, 0.82, 468)
    marks = np.column_stack([points, points[::-1], np.zeros_like(points)])
    a, b = [normalized_luminance(image, marks) for image in (rgb, illuminated)]
    core = np.s_[30:-30, 35:-35]
    assert np.std(a[core]) > 12
    assert np.abs(a[core].astype(float) - b[core]).mean() < 5
    wrong = [SimpleNamespace(x=0.1, y=0.1, z=0.1)] * 468
    np.testing.assert_array_equal(
        stabilize_landmarks(rgb, marks, lambda _: SimpleNamespace(face_landmarks=[wrong])), marks,
    )
