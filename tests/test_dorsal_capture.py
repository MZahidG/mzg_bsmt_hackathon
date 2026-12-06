from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from anatomy import frame
from geometry.dorsal_capture import _curve, _silhouette_faces, fit_oblique_dorsum
from geometry.surface import template
from reconstruction.fast import Camera


def photographed_ridge(displacement):
    """Rasterize a known smooth bridge into two calibrated oblique views."""
    v, f, _ = template()
    x, y, z, _ = frame(v)
    relative = v - v[195]
    nasal = np.exp(-((relative @ x / 16) ** 2 + (relative @ y / 14) ** 2 + (relative @ z / 19) ** 2) / 2)
    truth = v + (displacement * nasal[:, None]) * z
    return v, f, render_views(v, f, truth)


def render_views(v, f, truth):
    shots = []
    topology = _silhouette_faces(f)
    rows = np.linspace(-0.20, 1.40, 180)
    for yaw, name in ((51, "right45"), (-48, "left45")):
        cam = Camera(
            np.diag([1.0, -1.0, -1.0]) @ Rotation.from_euler("y", yaw, degrees=True).as_matrix(),
            np.array([0.0, 0.0, 570.0]),
            1100.0,
            np.array([275.0, 250.0]),
        )
        pixels, _, valid, horiz, vertical, _ = _curve(truth, f, topology, cam, frame(v), rows, reference=v)
        yy, xx = np.mgrid[:500, :550]
        coord = np.stack((xx, yy), axis=-1)
        exterior = (coord @ horiz) > np.interp(
            coord @ vertical, pixels[valid] @ vertical, pixels[valid] @ horiz
        )
        rgb = np.full((500, 550, 3), [180, 137, 112], np.uint8)
        rgb[exterior] = [70, 71, 74]
        image = cv2.GaussianBlur(rgb, (0, 0), 0.85)
        landmarks = cam.project(v)[0] / [550, 500]
        obs = SimpleNamespace(rgb=image, slot=name, landmarks=landmarks, source="photo", metrics={})
        shots.append((obs, cam))
    return shots


def test_measured_curved_rested_ridge_follows_both_signs():
    for displacement in (4.5, -4.5):
        v, f, shots = photographed_ridge(displacement)
        result, report = fit_oblique_dorsum(v, f, shots)
        assert report["status"] == "fitted"
        assert len(report["views"]) == 2
        assert all(s["after_mean_px"] < 0.70 * s["before_mean_px"] for s in report["views"])
        assert np.sign((result[195] - v[195]) @ frame(v)[2]) == np.sign(displacement)
        np.testing.assert_array_equal(
            result[[0, 10, 33, 133, 263, 362, 152]], v[[0, 10, 33, 133, 263, 362, 152]]
        )


def test_one_sided_and_constant_photos_leave_the_neutral_mesh_untouched():
    v, f, shots = photographed_ridge(4.5)
    for case in (
        [shots[0], shots[0]],
        [(SimpleNamespace(**(vars(o) | {"rgb": np.zeros_like(o.rgb)})), c) for o, c in shots],
    ):
        result, report = fit_oblique_dorsum(v, f, case)
        assert report["status"] == "insufficient_oblique_evidence"
        np.testing.assert_array_equal(v, result)


def test_infratip_tracks_the_photographed_lower_curve():
    v, f, _ = template()
    _, up, forward, _ = frame(v)
    local = np.linalg.norm((v - v[1]) / [11, 8, 14], axis=1)
    truth = v + np.exp(-(local**2) / 2)[:, None] * (3.1 * forward - 2.2 * up)
    shots = render_views(v, f, truth)
    after, report = fit_oblique_dorsum(v, f, shots)
    assert report["status"] == "fitted"
    rows = np.linspace(1.04, 1.24, 17)
    for _, cam in shots:
        tracks = []
        for surface in (truth, v, after):
            points, _, valid, horiz, *_ = _curve(
                surface, f, _silhouette_faces(f), cam, frame(v), rows, reference=v
            )
            assert valid.all()
            tracks.append(points @ horiz)
        target, before, fitted = tracks
        assert np.mean(abs(target - fitted)) < 0.62 * np.mean(abs(target - before))
