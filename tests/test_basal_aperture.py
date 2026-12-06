from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from anatomy import frame
from geometry.basal_aperture import fit_aperture_entries, fit_basal_apertures, fit_vestibular_walls
from geometry.nostrils import chart, ring_samples, shape_vestibules
from geometry.quality import intersections
from geometry.surface import template
from reconstruction.fast import Camera


def narrow_caps():
    v, f, uv = template()
    v, f, uv, _, holes = shape_vestibules(v, f, uv, np.full((128, 128, 3), 120, np.uint8), [], [])
    return v, f, uv, holes


def points(vertices, uv, faces, opening):
    ids, bary = ring_samples(uv, faces, opening)
    return np.einsum("ij,ijk->ik", bary, vertices[ids])


def test_basal_prior_opens_small_dark_footprints_and_preserves_surrounding_skin():
    v, f, uv, holes = narrow_caps()
    x, up, forward, _ = frame(v)
    plane = np.column_stack((x, 0.355 * up + 0.935 * forward))
    out, report = fit_basal_apertures(v, f, uv, holes, [])
    for side, opening in holes.items():
        before, after = (points(surface, uv, f, opening) @ plane for surface in (v, out))
        areas = [cv2.contourArea(polygon.astype(np.float32)) for polygon in (before, after)]
        assert areas[1] > 1.25 * areas[0]
        assert report[side]["status"] == "stabilized"
    np.testing.assert_array_equal(
        out[[0, 1, 2, 4, 33, 48, 94, 98, 152, 263]], v[[0, 1, 2, 4, 33, 48, 94, 98, 152, 263]]
    )
    n0, n1 = (np.cross(s[f[:, 1]] - s[f[:, 0]], s[f[:, 2]] - s[f[:, 0]]) for s in (v, out))
    assert np.min(np.sum(n0 * n1, axis=1) / np.sum(n0 * n0, axis=1)) > 0.14
    assert not intersections(out, f)


def test_measured_bottom_aperture_overrides_inferred_size():
    v, f, uv, holes = narrow_caps()
    # Use a calibrated inferior camera looking at the photographed material rim.
    cam = Camera(
        np.diag([1.0, -1.0, -1.0]) @ Rotation.from_euler("x", -64, degrees=True).as_matrix(),
        np.array([0.0, 0.0, 570.0]),
        2500.0,
        np.array([400.0, 400.0]),
    )
    rgb = np.full((800, 800, 3), 180, np.uint8)
    for opening in holes.values():
        ring = cam.project(points(v, uv, f, opening))[0]
        cv2.fillPoly(rgb, [np.rint(ring).astype(np.int32)], (40, 38, 36), cv2.LINE_AA)
    shots = [(SimpleNamespace(slot="bottom", source="photo", rgb=rgb), cam)]
    out, report = fit_basal_apertures(v, f, uv, holes, shots)
    assert set(report) == {"right", "left"}
    assert all(side["status"] == "measured_bottom" for side in report.values())
    np.testing.assert_array_equal(out, v)
    walls, report = fit_vestibular_walls(out, f, uv, holes, shots)
    assert all(side["status"] == "measured_bottom" for side in report.values())
    np.testing.assert_array_equal(walls, out)
    entries, report = fit_aperture_entries(walls, f, uv, holes, shots)
    assert all(side["status"] == "measured_bottom" for side in report.values())
    np.testing.assert_array_equal(entries, walls)


def test_unseen_vestibule_turns_back_behind_captured_lip_without_folds():
    v, f, uv, holes = narrow_caps()
    v, _ = fit_basal_apertures(v, f, uv, holes, [])
    out, details = fit_vestibular_walls(v, f, uv, holes, [])
    _, up, forward, _ = frame(v)
    basal = -0.935 * up + 0.355 * forward
    for side, op in holes.items():
        assert details[side]["fraction"] > 0
        q = (chart(uv) - chart(np.array([op["center_uv"]]))[0]) @ op["footprint_axes"]
        radius = np.linalg.norm(q / op["radii_reference_texels"], axis=1)
        floor = radius < 0.30
        rim = points(v, uv, f, op)
        _, _, axes = np.linalg.svd(rim - rim.mean(0), full_matrices=False)
        normal = axes[2] * np.sign(axes[2] @ basal)
        long = axes[0] * np.sign(axes[0] @ forward)
        move = (out[floor] - v[floor]).mean(0)
        assert move @ normal < -1.0
        assert move @ long < -1.0
        assert np.linalg.norm(points(out, uv, f, op) - rim, axis=1).max() < 0.45
    np.testing.assert_array_equal(out[[1, 2, 4, 94, 98, 327]], v[[1, 2, 4, 94, 98, 327]])
    assert not intersections(out, f)


def test_enlarging_inferred_entry_keeps_canal_depth_and_visible_tip():
    v, f, uv, holes = narrow_caps()
    v, _ = fit_basal_apertures(v, f, uv, holes, [])
    v, _ = fit_vestibular_walls(v, f, uv, holes, [])
    out, info = fit_aperture_entries(v, f, uv, holes, [])
    for side, op in holes.items():
        before, after = (points(surface, uv, f, op) for surface in (v, out))
        dims_before, dims_after = (np.asarray(info[side][key]) for key in ("size_before", "size_after"))
        assert np.all(dims_after > 1.2 * dims_before)
        _, _, axes = np.linalg.svd(before - before.mean(0), full_matrices=False)
        chart_offset = (chart(uv) - chart(np.array([op["center_uv"]]))[0]) @ op["footprint_axes"]
        floor = np.linalg.norm(chart_offset / op["radii_reference_texels"], axis=1) < 0.30
        old_depth = (before.mean(0) - v[floor].mean(0)) @ axes[-1]
        new_depth = (after.mean(0) - out[floor].mean(0)) @ axes[-1]
        assert abs(old_depth - new_depth) < 0.05
    np.testing.assert_array_equal(out[[1, 2, 4, 94, 98, 327]], v[[1, 2, 4, 94, 98, 327]])
    assert not intersections(out, f)


def test_rounding_rolls_out_small_steps_in_the_captured_lip():
    from geometry.basal_aperture import _round_entry_lip

    v, f, uv, openings = narrow_caps()
    v, _ = fit_basal_apertures(v, f, uv, openings, [])
    v, _ = fit_vestibular_walls(v, f, uv, openings, [])
    for op in openings.values():
        samples = ring_samples(uv, f, op)
        out = _round_entry_lip(v, f, uv, op, np.ones(len(v)), samples)
        roughness = []
        for surface in (v, out):
            ring = points(surface, uv, f, op)
            modes = np.fft.rfft(ring - ring.mean(0), axis=0)
            # Fine oscillations around the mouth relative to its oval and
            # the lower modes that describe asymmetric lip shape.
            roughness.append(np.linalg.norm(modes[7:]) / np.linalg.norm(modes[1:7]))
        assert roughness[1] < 0.8 * roughness[0]
