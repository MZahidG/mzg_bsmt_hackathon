from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from backend import appearance
from geometry import basal_aperture, tip_capture
from geometry.dorsal_capture import _profile_error
from geometry.surface import edges, template
from reconstruction import capture
from reconstruction.fast import Camera
from reconstruction.fast.profile import _outer_curve


def test_fresh_and_versioned_capture_apply_each_stage_once(monkeypatch):
    calls = []

    def stage(name, offset):
        def apply(vertices, *args, **kwargs):
            calls.append(name)
            return vertices + offset, {"max_displacement_mm": float(offset)}
        return apply

    monkeypatch.setattr(capture, "fit_oblique_dorsum", stage("bridge", 1))
    monkeypatch.setattr(capture, "fit_observed_rims", stage("rims", 2))
    monkeypatch.setattr(tip_capture, "fit_tip_contours", stage("tip", 3))
    monkeypatch.setattr(basal_aperture, "fit_basal_apertures", stage("base", 4))
    monkeypatch.setattr(basal_aperture, "fit_vestibular_walls", stage("wall", 5))
    monkeypatch.setattr(basal_aperture, "fit_aperture_entries", stage("entry", 6))
    original = np.zeros((3, 3))
    fresh, fit = capture.fit_capture(original, None, None, None, [])
    assert calls == ["bridge", "rims", "tip", "base", "wall", "entry"]
    calls.clear()
    previous = {"version": 1, "dorsum": fit["dorsum"], "openings": fit["openings"]}
    result, resumed = capture.fit_capture(original + 3, None, None, None, [], previous=previous)
    assert previous["version"] == 1 and "tip" not in previous
    np.testing.assert_array_equal(result, fresh)
    assert fit == resumed
    capture.fit_capture(result, None, None, None, [], previous=resumed)
    assert calls == ["tip", "base", "wall", "entry"]
    calls.clear()
    previous = {**previous, "tip": fit["tip"], "version": 2}
    result, resumed = capture.fit_capture(original + 6, None, None, None, [], previous=previous)
    np.testing.assert_array_equal(result, fresh)
    assert fit == resumed and calls == ["base", "wall", "entry"]
    calls.clear()
    previous = {**previous, "base": fit["base"], "version": 3}
    result, resumed = capture.fit_capture(original + 10, None, None, None, [], previous=previous)
    np.testing.assert_array_equal(result, fresh)
    assert fit == resumed and calls == ["wall", "entry"]
    calls.clear()
    previous = {**previous, "vestibule": fit["vestibule"], "version": 4}
    result, resumed = capture.fit_capture(original + 15, None, None, None, [], previous=previous)
    np.testing.assert_array_equal(result, fresh)
    assert fit == resumed and calls == ["entry"]


def test_archive_fit_uses_original_camera_units_with_length_reference(monkeypatch):
    scale = 1.65
    mesh = {"vertices": np.array([[1., 5., 7.]]), "faces": [], "uv": []}
    camera = Camera(np.eye(3), np.array([2., 3., 635.]), 1300., np.array([200., 150.]))
    meta = {"options": {"reference": {"a": 0, "b": 1, "mm": 12.}},
            "calibration": {"factor": scale},
            "capture_fit": {"version": 1, "dorsum": {"max_displacement_mm": 1.2}, "openings": {}}}

    def measure(v, faces, uv, nostrils, shots, previous):
        np.testing.assert_allclose(v, mesh["vertices"] / scale)
        np.testing.assert_allclose(shots[0][1].project(v)[0], camera.project(mesh["vertices"])[0])
        return v + 1., {**previous, "version": 2, "tip": {"max_displacement_mm": 2.0}}

    monkeypatch.setattr(capture, "fit_capture", measure)
    out = appearance._fit_saved_geometry(mesh, [(None, camera)], meta)
    np.testing.assert_allclose(out, mesh["vertices"] + scale)
    assert meta["capture_fit"]["dorsum"]["max_displacement_mm"] == 1.2
    assert meta["capture_fit"]["tip"]["max_displacement_mm"] == scale * 2.0


def test_real_profile_protects_an_aligned_infratip_even_with_aligned_bridge():
    v, faces, _ = template()
    cam = Camera(np.diag([1., -1., -1.]) @ Rotation.from_euler("y", 90, degrees=True).as_matrix(),
                 np.array([0., 0., 570.]), 1300., np.array([250., 250.]))
    xy, depth = cam.project(v)
    rows = np.linspace(*sorted(xy[[168, 2], 1]), 160)
    _, outline = _outer_curve(v, edges(faces), xy, depth, rows, 1)
    profile = {"outline": (np.stack((outline, rows), axis=1) / 500).tolist()}
    ob = SimpleNamespace(rgb=np.zeros((500, 500, 3), np.uint8), slot="right90", metrics={"profile": profile})
    moved = v.copy()
    below = np.clip((xy[:, 1] - xy[4, 1]) / (xy[2, 1] - xy[4, 1]), 0., 1.)
    moved[:, 2] -= 4. * below
    assert not _profile_error(v, moved, faces, [(ob, cam)])
    assert _profile_error(v, moved, faces, [(ob, cam)], include_lobule=True)
