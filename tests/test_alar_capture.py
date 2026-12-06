from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from anatomy import frame
from geometry.alar_capture import _dark_contour, fit_observed_rims
from geometry.dorsal_capture import _curve, _silhouette_faces
from geometry.nostrils import ring_samples, shape_vestibules
from geometry.quality import intersections
from geometry.surface import template
from reconstruction.fast import Camera


@pytest.mark.parametrize("scale", [0.80, 1.25])
def test_fitted_lower_rim_follows_person_specific_oblique_oval_without_crossings(scale):
    v, f, uv = template()
    v, f, uv, _, openings = shape_vestibules(v, f, uv, np.full((128, 128, 3), 150, np.uint8), [], [])
    opening = openings["left"]
    ids, bary = ring_samples(uv, f, opening)
    ring = np.einsum("ki,kij->kj", bary, v[ids])
    cam = Camera(
        np.diag([1.0, -1.0, -1.0]) @ Rotation.from_euler("y", -35, degrees=True).as_matrix(),
        np.array([0.0, 0.0, 480.0]),
        1600,
        np.array([360.0, 300.0]),
    )
    before = cam.project(ring)[0]
    center = before.mean(0) + [2.2, 1.8]
    rx, ry = np.ptp(before, axis=0) / 2
    xx, yy = np.meshgrid(np.arange(720), np.arange(600))
    scaled = np.hypot((xx - center[0]) / (rx * scale), (yy - center[1]) / (scale * ry))
    gray = np.uint8(25 + 135 * np.clip((scaled - 0.9) / 0.15, 0, 1))
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    obs = SimpleNamespace(slot="left45", rgb=rgb)
    opposite = Camera(
        np.diag([1.0, -1.0, -1.0]) @ Rotation.from_euler("y", 35, degrees=True).as_matrix(),
        cam.translation,
        cam.focal,
        cam.center,
    )
    blank = SimpleNamespace(slot="right45", rgb=np.full_like(rgb, 128))
    revised, report = fit_observed_rims(v, f, uv, {"left": opening}, [(obs, cam), (blank, opposite)])
    # The free dome supplies the opposite oblique silhouette. Its outline stays put
    # even though the material rim changes width, height and position next to it.
    topology, axes, rows = _silhouette_faces(f), frame(v), np.linspace(0.6, 1.25, 35)
    neutral = _curve(v, f, topology, opposite, axes, rows)
    final = _curve(revised, f, topology, opposite, axes, rows, reference=v)
    common = neutral[2] & final[2]
    shift = (final[0][common] - neutral[0][common]) @ neutral[3]
    assert np.mean(abs(shift)) < 0.10
    metrics = report["left"]["views"]["left45"]
    assert metrics["after_px"] < 0.70 * metrics["before_px"]
    after = cam.project(np.einsum("ki,kij->kj", bary, revised[ids]))[0]
    assert np.all((np.ptp(after, axis=0) - np.ptp(before, axis=0)) * (scale - 1) > 0)
    np.testing.assert_array_equal(revised[[0, 33, 263]], v[[0, 33, 263]])
    assert not intersections(revised, f)
    far_side = SimpleNamespace(slot="right45", rgb=rgb)
    unchanged, report = fit_observed_rims(v, f, uv, {"left": opening}, [(far_side, cam)])
    assert report == {}
    np.testing.assert_array_equal(unchanged, v)


def test_weak_or_subpixel_shadow_is_not_contour_evidence():
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    ring = np.column_stack((90 + 9 * np.cos(a), 90 + 3 * np.sin(a)))
    img = np.full((180, 180, 3), 125, np.uint8)
    assert _dark_contour(img, ring) is None
    cv2.ellipse(img, (90, 90), (10, 4), -8, 0, 360, (40, 35, 35), -1)
    assert _dark_contour(img, ring) is not None
    assert _dark_contour(img, 90 + (ring - 90) * 0.15) is None


def test_foreshortened_crescent_contributes_gradually_under_side_lighting():
    a = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ring = np.column_stack([122 + 16 * np.cos(a), 114 + 5 * np.sin(a)])
    y, x = np.mgrid[:210, :240]
    axial = (x - 122.5) / 17
    middle = 114 + 19 * (axial**2 - 0.30)
    thickness = 4.5 + 1.2 * np.cos(2 * axial)
    radius = np.hypot(axial, (y - middle) / thickness)
    skin = 48 + 117 / (1 + np.exp(np.clip(-9 * (radius - 0.94), -40, 40)))
    skin += 3 * np.sin(0.27 * x + 0.19 * y)
    rgb = np.clip(skin[..., None] * [1.10, 0.88, 0.79], 0, 255).astype(np.uint8)
    light = np.exp(0.55 * (x - 122) / 100 + 0.25 * (y - 114) / 100)
    altered = np.rint(np.clip(rgb * light[..., None] * [0.86, 1.05, 1.07], 0, 255)).astype(np.uint8)
    nominal, relit = _dark_contour(rgb, ring), _dark_contour(altered, ring)
    assert nominal is not None and relit is not None
    # A shallow crescent gives weak, consistent evidence at both illuminations.
    assert max(nominal[0], relit[0]) < 0.20
    assert abs(nominal[0] - relit[0]) < 0.05
    assert np.linalg.norm(nominal[1].mean(0) - relit[1].mean(0)) < 1.5
