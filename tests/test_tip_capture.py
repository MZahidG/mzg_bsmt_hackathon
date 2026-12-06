from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from anatomy import frame
from geometry.dorsal_capture import _silhouette_faces
from geometry.surface import template
from geometry.tip_capture import _fold, _region, fit_tip_contours
from reconstruction.fast import Camera


def _photos(distance, views, mesh=None):
    v, faces, _ = template() if mesh is None else mesh
    axes = frame(v)
    _, up, forward, _ = axes
    width = np.linalg.norm(v[98] - v[327])
    delta = (v - v[1]) @ np.array(axes[:3]).T
    envelope = np.exp(-0.5 * ((delta / [9.5, 6.8, 9]) ** 2).sum(1))
    truth = v + distance * envelope[:, None] * (0.45 * forward - up)
    topology = _silhouette_faces(faces)
    local = _region(v, axes, width)
    shots = []
    for yaw, name in views:
        cam = Camera(
            np.diag([1.0, -1.0, -1.0]) @ Rotation.from_euler("y", yaw, degrees=True).as_matrix(),
            np.array([0.0, 0.0, 570.0]),
            1200.0,
            np.array([260.0, 250.0]),
        )
        center = 0.48 * v[4] + 0.52 * v[1] - 0.25 * width * forward
        screen, _ = cam.project(np.stack((center, center + up, center + forward)))
        y = screen[0] - screen[1]
        y /= np.linalg.norm(y)
        x = np.array([y[1], -y[0]])
        x *= np.sign((screen[2] - screen[0]) @ x)
        angles = np.deg2rad(np.linspace(-76, 142, 180))
        rays = np.cos(angles)[:, None] * x + np.sin(angles)[:, None] * y
        radius, valid, *_ = _fold(truth, faces, topology, local, cam, screen[0], rays)
        points = screen[0] + radius[valid, None] * rays[valid]
        back = screen[0] - 45 * x
        poly = np.vstack((points, back + 40 * y, back - 70 * y))
        rgb = np.full((500, 520, 3), [68, 74, 72], np.uint8)
        cv2.fillPoly(rgb, [np.int32(np.round(poly * 16))], [187, 134, 106], cv2.LINE_AA, shift=4)
        ob = SimpleNamespace(
            rgb=cv2.GaussianBlur(rgb, (0, 0), 0.7),
            landmarks=cam.project(v)[0] / [520, 500],
            slot=name,
            source="photo",
            metrics={},
        )
        shots.append((ob, cam))
    return v, faces, truth, shots


@pytest.mark.parametrize("shift", [3.0, -3.0])
def test_reconstructs_different_lower_lobules_in_either_direction(shift):
    v, f, truth, shots = _photos(shift, [(50, "right45"), (-49, "left45")])
    out, info = fit_tip_contours(v, f, shots)
    assert info["status"] == "fitted"
    for score in info["views"]:
        assert score["lower_after_px"] < 0.6 * score["lower_before_px"]
    displacement = (out[1] - v[1]) @ frame(v)[1]
    assert abs(displacement - (truth[1] - v[1]) @ frame(v)[1]) < 1.6
    np.testing.assert_array_equal(out[[0, 10, 152, 168]], v[[0, 10, 152, 168]])


def test_single_profile_but_uninformative_and_lone_obliques_are_skipped():
    v, f, _, shots = _photos(2.8, [(84, "right90"), (48, "right45")])
    _, report = fit_tip_contours(v, f, shots[:1])
    assert report["status"] == "fitted"
    untouched, _ = fit_tip_contours(v, f, shots[1:])
    np.testing.assert_array_equal(untouched, v)
    for ob, _ in shots:
        ob.rgb[:] = 115
    untouched, _ = fit_tip_contours(v, f, shots)
    np.testing.assert_array_equal(untouched, v)


def test_disconnected_skin_edges_cannot_define_a_lobule():
    v, faces, _, shots = _photos(3.0, [(50, "right45"), (-49, "left45")])
    _, up, forward, _ = frame(v)
    width = np.linalg.norm(v[98] - v[327])
    center = 0.48 * v[4] + 0.52 * v[1] - 0.25 * width * forward
    for ob, cam in shots:
        screen, _ = cam.project(np.stack((center, center + up, center + forward)))
        y = screen[0] - screen[1]
        y /= np.linalg.norm(y)
        x = np.array([y[1], -y[0]])
        x *= np.sign((screen[2] - screen[0]) @ x)
        yy, xx = np.indices(ob.rgb.shape[:2])
        offset = np.stack((xx, yy), axis=-1) - screen[0]
        angles = np.rad2deg(np.arctan2(offset @ y, offset @ x))
        # The tip-to-base turn is hidden. The remaining upper edge and the
        # lower crease each have excellent contrast but are disconnected.
        ob.rgb[(angles > 10) & (angles < 79)] = [129, 118, 108]
    out, report = fit_tip_contours(v, faces, shots)
    assert report["status"] == "insufficient_tip_evidence"
    np.testing.assert_array_equal(v, out)


def test_sparse_calibrated_profile_can_constrain_infratip_without_dense_landmarks():
    v, faces, _, shots = _photos(3.0, [(84, "right90")])
    obs, cam = shots[0]
    obs.landmarks = np.empty((0, 3))
    height, width = obs.rgb.shape[:2]
    skin = obs.rgb[:, :, 0] > 125
    ys = np.flatnonzero(skin.any(1))
    edge = np.column_stack((width - 1 - skin[ys, ::-1].argmax(1), ys))
    obs.metrics["profile"] = {"outline": (edge / [width, height]).tolist()}
    surface, report = fit_tip_contours(v, faces, [(obs, cam)])
    assert report["status"] == "fitted"
    assert report["views"][0]["lower_after_px"] < report["views"][0]["lower_before_px"]
    np.testing.assert_array_equal(surface[168], v[168])


def test_resting_dome_refit_preserves_both_material_apertures():
    from geometry.nostrils import ring_samples, shape_vestibules
    from geometry.surface import subdivide

    v, faces, uv, _ = subdivide(*template())
    v, faces, uv, _, openings = shape_vestibules(
        v, faces, uv, np.full((128, 128, 3), 150, np.uint8), [], []
    )
    _, _, _, shots = _photos(2.2, [(50, "right45"), (-49, "left45")], (v, faces, uv))
    surface, report = fit_tip_contours(v, faces, shots, uv=uv, nostrils=openings)
    assert report["status"] == "fitted"
    for opening in openings.values():
        ids, _ = ring_samples(uv, faces, opening)
        np.testing.assert_array_equal(surface[ids], v[ids])


@pytest.mark.parametrize("shift", [6.0, -6.0])
def test_large_well_observed_lobule_reaches_safe_partial_fit(shift):
    v, faces, _, shots = _photos(shift, [(50, "right45"), (-49, "left45")])
    surface, report = fit_tip_contours(v, faces, shots)
    assert report["status"] == "fitted"
    for score in report["views"]:
        assert score["after_mean_px"] < 0.4 * score["before_mean_px"]
    # The initial unconstrained linear update of this dome would exceed the
    # excursion limit in either direction. Keep the same bound on all vertices.
    width = np.linalg.norm(v[98] - v[327])
    assert np.linalg.norm(surface - v, axis=1).max() <= 6 * width / 33
    old = v[faces]
    moved = surface[faces]
    normals = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
    after = np.cross(moved[:, 1] - moved[:, 0], moved[:, 2] - moved[:, 0])
    assert np.all((normals * after).sum(1) >= 0.17 * (normals**2).sum(1))
