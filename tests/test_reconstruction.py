from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from calibration.checkerboard import calibrate_corners, detect_checkerboard
from reconstruction.fast import Camera, fit_face, scale_factor
from geometry.quality import inspect, intersections
from geometry.surface import complete_cranium, subdivide, template
from texture.atlas import source_depth_buffer


def synthetic_views():
    """Procedural calibration target with known focal length, head and board scale."""
    base, faces, _ = template()
    true = base.copy()
    distance = np.linalg.norm(base - base[4], axis=1)
    true[:, 2] += 5 * np.exp(-0.5 * (distance / 12) ** 2)
    pupils = np.stack([true[[33, 133]].mean(axis=0), true[[263, 362]].mean(axis=0)])
    pupils[:, 2] += 2
    size, focal, real_scale, square = 800, 1080, 1.12, 10
    cams, views = [], []
    axes = np.diag([1.0, -1.0, -1.0])
    # Board in front of and beside the face, rigidly attached in world space.
    board_to_head = axes
    board_origin = [58.0, -12.0, 65.0]
    for i, yaw in enumerate((0.0, 42.0, -42.0)):
        rot = axes @ Rotation.from_euler("yx", [yaw, [0, 7, -5][i]], degrees=True).as_matrix()
        cam = Camera(rot, np.array([0.0, 0.0, 550.0]), focal, np.array([size / 2.0] * 2))
        points = np.vstack(
            [
                true,
                pupils[0],
                np.repeat(pupils[:1], 4, axis=0),
                pupils[1],
                np.repeat(pupils[1:], 4, axis=0),
            ]
        )
        xy = cam.project(points)[0] / size
        rgb = np.full((size, size, 3), 180, np.uint8)
        real_cam = cam.scale_world(real_scale)
        for x in range(-1, 7):
            for y in range(-1, 5):
                corners = np.array([[x, y, 0], [x + 1, y, 0], [x + 1, y + 1, 0], [x, y + 1, 0]]) * square
                coords = real_cam.project(corners @ board_to_head.T + board_origin)[0]
                level = 15 if (x + y) % 2 else 248
                cv2.fillConvexPoly(
                    rgb, np.rint(coords * 16).astype(np.int32), (level,) * 3, cv2.LINE_AA, 4
                )
        views.append(
            SimpleNamespace(
                rgb=rgb,
                slot=["front", "right45", "left45"][i],
                yaw=yaw,
                pitch=0,
                source="photo",
                ok=True,
                timestamp_s=None,
                metrics={"sharpness": 80},
                landmarks=np.column_stack([xy, np.zeros(len(xy))]),
            )
        )
        cams.append(cam)
    return true, views, cams, pupils


def test_multiview_fit_preserves_nose_change_and_known_ipd():
    true, views, cameras, pupils = synthetic_views()
    base, faces, _ = template()
    fit, estimated_cameras, _ = fit_face(views, base, faces, lambda *args: None)
    assert fit[4, 2] - base[4, 2] > 2
    assert np.linalg.norm(fit[4] - true[4]) < np.linalg.norm(base[4] - true[4])
    known = np.linalg.norm(pupils[1] - pupils[0]) * 1.12
    factor, meta = scale_factor(views, cameras, true, known)
    assert factor == pytest.approx(1.12, abs=0.004)
    assert np.linalg.norm(np.diff(meta["pupils_mm"], axis=0)) == pytest.approx(known, abs=0.0001)


def test_correlated_low_resolution_frames_do_not_outvote_still_nose_geometry(monkeypatch):
    from copy import copy
    import reconstruction.fast as fast

    true, photos, _, _ = synthetic_views()
    base, faces, _ = template()
    offset = np.exp(-np.sum(((true - true[4]) / [14, 20, 8]) ** 2, axis=1))
    frames = []
    for _ in range(6):
        frame = copy(photos[1])
        frame.source = "video"
        frame.rgb = cv2.resize(frame.rgb, (256, 256))
        frame.landmarks = frame.landmarks.copy()
        frame.landmarks[:468, 0] += 0.013 * offset
        frames.append(frame)
    observations = photos + frames
    estimate, _, _ = fit_face(observations, base, faces, lambda *args: None)
    monkeypatch.setattr(fast, "view_weights", lambda cams, obs: np.ones(len(cams)))
    repeated, _, _ = fit_face(observations, base, faces, lambda *args: None)
    assert np.linalg.norm(estimate[4] - true[4]) < 0.65 * np.linalg.norm(repeated[4] - true[4])


def test_single_view_colored_spot_cannot_displace_the_surface():
    from reconstruction.high_fidelity import refine
    from texture.atlas import source_inputs

    vertices, views, cameras, _ = synthetic_views()
    _, faces, uv = template()
    for view in views:
        view.rgb.fill(195)
    x, y = cameras[0].project(vertices[[5]])[0][0].astype(int)
    cv2.circle(views[0].rgb, (x, y), 5, (206, 95, 108), -1)
    sources, _ = source_inputs(views, cameras, vertices, faces)
    refined, _, _, report = refine(vertices, faces, uv, cameras, sources)
    assert np.array_equal(refined[:468], vertices)
    assert report["max_applied_mm"] == 0
    assert report["vertices_displaced_over_0_05_mm"] == 0


def test_curved_subdivision_preserves_anchors_and_flat_patches():
    import trimesh

    from reconstruction.high_fidelity import subdivide_surface

    sphere = trimesh.creation.icosphere(subdivisions=1, radius=10)
    vertices, faces = np.asarray(sphere.vertices), np.asarray(sphere.faces)
    uv = np.zeros((len(vertices), 2))
    curved, _, _, pairs = subdivide_surface(vertices, faces, uv)
    linear = vertices[pairs].mean(axis=1)
    assert np.array_equal(curved[: len(vertices)], vertices)
    curvature_error = 10 - np.linalg.norm(curved[len(vertices) :], axis=1)
    chord_error = 10 - np.linalg.norm(linear, axis=1)
    assert np.all(abs(curvature_error) < chord_error * 0.5)

    plane = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0]])
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    curved, _, _, _ = subdivide_surface(plane, triangles, uv[:4])
    assert not np.any(curved[:, 2])


def test_checkerboard_estimates_scale_and_focal_from_pixels():
    _, views, cameras, _ = synthetic_views()
    checker = detect_checkerboard(views, 10)
    scale, report = checker.head_scale(cameras)
    assert scale == pytest.approx(1.12, abs=0.04)
    assert report["focal_px_at_reference_size"] == pytest.approx(1080, rel=0.04)
    assert report["camera_rms_px"] < 1
    cameras[0] = Camera(cameras[1].rotation, cameras[0].translation, cameras[0].focal, cameras[0].center)
    with pytest.raises(ValueError, match="hareket"):
        checker.head_scale(cameras)


def test_checkerboard_rejects_missing_corners():
    with pytest.raises(ValueError, match="En az üç"):
        calibrate_corners([], [], [], 10)


def test_closed_mesh_semantics_uv_and_intersections():
    v, f, uv = template()
    v1, f1, uv1, _ = subdivide(v, f, uv)
    assert np.array_equal(v1[:468], v)
    assert len(f1) == len(f) * 4
    full, all_f, all_uv, confidence, seam = complete_cranium(v1, f1, uv1, np.ones(len(v1)))
    assert not confidence[len(v1) :].any()
    assert np.array_equal(full[seam], full[len(v1) : len(v1) + len(seam)])
    report = inspect(full, all_f, all_uv)
    assert report["valid_uv"]
    assert report["signed_volume_mm3"] > 0
    for key in [
        "degenerate_triangles",
        "boundary_edges",
        "nonmanifold_edges",
        "inconsistent_winding_edges",
        "self_intersecting_pairs",
    ]:
        assert report[key] == 0


def test_intersection_and_occlusion_diagnostics():
    xyz = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.1, 0.1, -1.0],
            [0.1, 0.1, 1.0],
            [0.6, 0.6, 0.1],
        ]
    )
    tri = np.array([[0, 1, 2], [3, 4, 5]])
    assert intersections(xyz, tri) == [(0, 1)]
    xyz[3:] = [[0.1, 0.1, 0], [0.2, 0.1, 0], [0.1, 0.2, 0]]
    assert intersections(xyz, tri) == [(0, 1)]
    xy = np.array([[0, 0], [99, 0], [0, 99]] * 2)
    z, _ = source_depth_buffer(xy, np.array([80.0, 80.0, 80.0, 60.0, 60.0, 60.0]), tri, (100, 100))
    assert z[5, 5] == pytest.approx(60)


def test_end_to_end_checker_with_untextured_face_reports_fallback(tmp_path):
    from PIL import Image
    from reconstruction import run

    _, views, _, _ = synthetic_views()
    result = run(views, tmp_path / "calibrated", engine="fast", checker_square_mm=10)
    assert result["calibration"]["method"] == "checkerboard_camera"
    assert result["calibration"]["factor"] == pytest.approx(1.12, abs=0.06)
    assert all(c["focal_source"] == "checkerboard" for c in result["cameras"])
    for obs in views:
        obs.rgb.fill(178)
    result = run(views, tmp_path, engine="detail")
    assert result["engine"] == "fast" and result["fallback_reason"]
    model = np.load(tmp_path / "model.npz")
    assert len(model["vertices"]) == result["geometry_counts"]["vertices"]
    assert all(side["opening_source"] == "anatomical_prior" for side in result["nostrils"].values())
    with Image.open(tmp_path / "texture.png") as atlas:
        assert atlas.size == (1024, 1024)


def test_sparse_profile_uses_measured_silhouette_to_move_nose():
    from reconstruction.fast.profile import _outer_curve, fit_profiles
    from geometry.surface import edges

    base, faces, _ = template()
    true, _, _, _ = synthetic_views()
    edge_ids = edges(faces)
    size = 800
    cam = Camera(
        np.diag([1.0, -1.0, -1.0]) @ Rotation.from_euler("y", 88, degrees=True).as_matrix(),
        np.array([0.0, 0.0, 550.0]),
        1080,
        np.array([400.0, 400.0]),
    )
    img, depth = cam.project(true)
    rows = np.linspace(img[:, 1].min() + 1, img[:, 1].max() - 1, 180)
    _, xx = _outer_curve(true, edge_ids, img, depth, rows, 1)
    measured = {
        "source": "yunet-silhouette",
        "outline": (np.stack([xx, rows], axis=1) / size).tolist(),
        "eye": (cam.project(true[[33, 133]].mean(axis=0)[None])[0][0] / size).tolist(),
        "mouth": (img[61] / size).tolist(),
        "noseTip": (img[4] / size).tolist(),
        "bounds": [0.3, 0.3, 0.35, 0.5],
        "score": 0.99,
    }
    obs = SimpleNamespace(
        rgb=np.zeros((size, size, 3), np.uint8),
        slot="right90",
        metrics={"profile": measured},
        source="photo",
        timestamp_s=None,
        ok=True,
        yaw=90.0,
        pitch=0.0,
        landmarks=np.empty((0, 3)),
    )
    vertices, accepted, _, info = fit_profiles(base, faces, [obs])
    assert accepted == [obs]
    assert vertices[4, 2] > base[4, 2] + 0.4
    assert np.array_equal(vertices[10], base[10])
    assert (
        info["accepted"][0]["after_median_abs_contour_px"]
        < info["accepted"][0]["before_median_abs_contour_px"]
    )
    obs.metrics["profile"] = dict(measured, outline=[[0.4, 0.3], [0.4, 0.5]])
    vertices, accepted, _, info = fit_profiles(base, faces, [obs])
    assert not accepted and info["excluded"][0]["slot"] == "right90"
    assert np.array_equal(vertices, base)

def test_retained_reference_preserves_camera_projection_on_refit():
    from calibration import apply_length_reference
    from reconstruction.fast import Camera

    v = np.array([[0., 0., 0.], [10., 5., 2.]])
    camera = Camera(np.eye(3), np.array([1., 2., 500.]), 850., np.array([320., 240.]))
    xy = camera.project(v)[0]
    meta = {"cameras": [{"translation_mm": camera.translation.tolist()}],
            "capture_fit": {"dorsum": {"max_displacement_mm": 3.0}}}
    after = apply_length_reference(v, meta, {"a": 0, "b": 1, "mm": 13.})
    camera.translation = np.array(meta["cameras"][0]["translation_mm"])
    np.testing.assert_allclose(camera.project(after)[0], xy)
    np.testing.assert_allclose(np.linalg.norm(after[0] - after[1]), 13.)
    assert meta["capture_fit"]["dorsum"]["max_displacement_mm"] == 3 * meta["calibration"]["factor"]
