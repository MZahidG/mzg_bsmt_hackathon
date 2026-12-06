from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from geometry.nostrils import CHART, fit_opening
from geometry.surface import template
from reconstruction.fast import Camera
from texture.basal import refine_basal_texture


def basal_scene():
    v, faces, uv = template()
    openings = {}
    for key in ("left", "right"):
        opening = fit_opening(key, [], [])
        openings[key] = {
            "center_uv": (opening.center / [CHART, -CHART] + [0, 1]).tolist(),
            "radii_reference_texels": opening.radii.tolist(),
            "footprint_axes": opening.axes.tolist(),
        }
    return v, faces, uv, openings


def test_occluded_bridge_uses_neighbor_skin_and_preserves_each_nostril():
    v, faces, uv, openings = basal_scene()
    size = 1024
    atlas = np.full((size, size, 3), (110, 74, 62), np.uint8)
    y, x = np.mgrid[:size, :size]
    core = np.zeros((size, size), bool)
    for side in openings.values():
        center = np.array(side["center_uv"]) * [CHART, -CHART] + [0, CHART]
        delta = np.stack((x - center[0], y - center[1]), -1) @ side["footprint_axes"]
        core |= np.linalg.norm(delta / side["radii_reference_texels"], axis=-1) < 1.05
    atlas[core] = [40, 28, 25]
    xy = np.rint((uv[94] * [1, -1] + [0, 1]) * size).astype(int)
    x, y = xy
    atlas[y - 2 : y + 3, x - 2 : x + 3] = [190, 140, 100]
    before = atlas.copy()
    # Look from behind the face so that none of the inferior bridge can be sampled.
    cam = Camera(np.eye(3), np.array([0.0, 0.0, 600.0]), 800, np.array([256.0, 256.0]))
    obs = SimpleNamespace(
        slot="front", landmarks=np.zeros((468, 3)), rgb=np.full((512, 512, 3), 255, np.uint8)
    )
    stats = refine_basal_texture(atlas, v, faces, uv, [(obs, cam)], openings)
    assert stats["changed_texels"] > 0 and not stats["bottom_photo_used"]
    assert np.max(np.abs(atlas[y, x].astype(float) - [110, 74, 62])) <= 2
    assert np.array_equal(atlas[core], before[core])
    assert np.array_equal(atlas[:500], before[:500])


def test_visible_bottom_photo_supplies_measured_detail_on_columella():
    v, faces, uv, openings = basal_scene()
    cam = Camera(
        np.diag([1.0, -1.0, -1.0]) @ Rotation.from_euler("x", -36, degrees=True).as_matrix(),
        np.array([0.0, 0.0, 610.0]),
        1700,
        np.array([400.0, 400.0]),
    )
    image = np.full((800, 800, 3), [125, 89, 71], np.uint8)
    x, y = np.rint(cam.project(v[[94]])[0][0]).astype(int)
    # Marker copied from a controlled source, independent of the flat starting atlas.
    cv2.circle(image, (x, y), 5, (76, 58, 50), -1, cv2.LINE_AA)
    obs = SimpleNamespace(slot="bottom", landmarks=np.zeros((468, 3)), rgb=image)
    atlas = np.full((1024, 1024, 3), [125, 89, 71], np.uint8)
    stats = refine_basal_texture(atlas, v, faces, uv, [(obs, cam, None)], openings)
    px, py = np.rint((uv[94] * [1, -1] + [0, 1]) * 1024).astype(int)
    assert stats["bottom_photo_used"]
    assert np.max(np.abs(atlas[py, px].astype(float) - image[y, x])) <= 12
    assert atlas[py, px, 0] + 20 < atlas[py, px - 19, 0]


def test_bright_hidden_floor_extends_photographed_shadow_only_inside_unsupported_region():
    from texture.basal import _restore_floor

    y, x = np.mgrid[-18:19, -18:19]
    r = np.hypot(x / 13, y / 10)
    patch = np.full((*r.shape, 3), [118, 73, 58], np.uint8)
    patch[r < 1.20] = [55, 28, 21]
    patch[r < 0.75] = [101, 62, 47]
    support = np.where(r < 0.75, 0.0, 0.90)
    before = patch.copy()
    under = np.where((r < 0.8) & (x >= 0), 0.75, 0.0)
    assert _restore_floor(patch, r, support, under, 1) == 0
    assert np.array_equal(patch, before)
    assert _restore_floor(patch, r, support, 0.0 * support, 1) > 0
    assert patch[18, 18, 0] < 70
    assert np.array_equal(patch[support >= 0.48], before[support >= 0.48])
    assert np.array_equal(patch[r >= 1.04], before[r >= 1.04])
    # A dark interior that already agrees with the observed wall remains untouched.
    patch[r < 0.75] = [54, 28, 20]
    assert _restore_floor(patch, r, support, 0.0 * support, 1) == 0


def modeled_scene(size):
    from geometry.nostrils import shape_vestibules

    v, faces, uv = template()
    atlas = np.full((size, size, 3), (149, 104, 85), np.uint8)
    v, faces, uv, _, details = shape_vestibules(v, faces, uv, atlas, [], [])
    atlas[:] = (149, 104, 85)
    y, x = np.mgrid[:size, :size]
    reference = np.stack(((x + 0.5) * CHART / size, (y + 0.5) * CHART / size), axis=-1)
    radii = []
    for side in details.values():
        center = np.array(side["center_uv"]) * [CHART, -CHART] + [0, CHART]
        local = (reference - center) @ side["footprint_axes"] / side["radii_reference_texels"]
        radii.append(np.linalg.norm(local, axis=-1))
    return v, faces, uv, details, atlas, radii


def test_lining_replaces_projected_artifacts_inside_each_wall_and_feathers_into_original_rim():
    v, f, uv, holes, atlas, radii = modeled_scene(1024)
    r = np.minimum(*radii)
    corrupt = atlas.copy()
    corrupt[r < 0.77] = [236, 77, 102]
    before = corrupt.copy()
    mask = np.zeros(r.shape, np.uint8)
    stats = refine_basal_texture(corrupt, v, f, uv, [], holes, lining_only=True, lining_mask=mask)
    refine_basal_texture(atlas, v, f, uv, [], holes, lining_only=True)
    assert stats["vestibule_source"] == {"left": "modeled_lining", "right": "modeled_lining"}
    assert stats["lining_texels"] == np.count_nonzero(mask)
    assert np.array_equal(atlas, corrupt)
    assert np.array_equal(corrupt[r >= 1.04], before[r >= 1.04])
    assert not mask[r >= 1.04].any()
    assert np.all(mask[r < 0.77] == 255)
    assert np.any((mask > 0) & (mask < 255))
    for radius in radii:
        floor = atlas[radius < 0.45]
        inner_wall = atlas[(radius > 0.68) & (radius < 0.83)]
        assert 0 < np.median(floor[:, 0]) < np.median(inner_wall[:, 0]) - 12
        assert np.ptp(inner_wall[:, 0]) > 8


def test_direct_inferior_video_preserves_the_measured_interior_without_hiding_its_photo_layer():
    v, f, uv, holes, atlas, _ = modeled_scene(1024)
    # Choose an inferior camera without attaching any "bottom" slot label.
    cam = Camera(
        np.diag([1.0, -1.0, -1.0]) @ Rotation.from_euler("x", -48, degrees=True).as_matrix(),
        np.array([0.0, 0.0, 600.0]),
        1600,
        np.array([360.0, 360.0]),
    )
    obs = SimpleNamespace(
        slot="video", landmarks=np.zeros((468, 3)), rgb=np.full((720, 720, 3), 123, np.uint8)
    )
    before = atlas.copy()
    mask = np.zeros(atlas.shape[:2], np.uint8)
    stats = refine_basal_texture(
        atlas, v, f, uv, [(obs, cam)], holes, lining_only=True, lining_mask=mask
    )
    assert stats["vestibule_source"] == {"left": "inferior_capture", "right": "inferior_capture"}
    assert np.array_equal(atlas, before)
    assert not mask.any()


def test_cast_shadow_on_the_lip_is_not_applied_again_to_the_inferred_floor():
    v, faces, uv, holes, clear, radii = modeled_scene(768)
    shaded = clear.copy()
    left = radii[1]
    lip = (left > 1.03) & (left < 1.28)
    shaded[lip] = np.rint(shaded[lip] * 0.38).astype(np.uint8)
    refine_basal_texture(clear, v, faces, uv, [], holes, lining_only=True)
    refine_basal_texture(shaded, v, faces, uv, [], holes, lining_only=True)
    floor = left < 0.55
    delta = abs(clear[floor].astype(float) - shaded[floor])
    assert np.percentile(delta, 90) < 4


def test_single_oblique_wing_edge_is_not_repainted_across_the_basal_bridge():
    from texture.basal import _refine_bridge

    size = 65
    y, x = np.indices((size, size))
    zone = (np.hypot(x - 32, y - 32) < 20).astype(float)
    skin = np.full((size, size, 3), (132., 90., 70.))
    candidate = skin.copy()
    candidate[28:37, 30:33] -= 36
    seen = np.ones((1, size, size))
    inferred = _refine_bridge(skin, [candidate], seen, seen[0], [3.], [False], zone, 1., 0. * zone)
    measured = _refine_bridge(skin, [candidate], seen, seen[0], [3.], [True], zone, 1., seen[0])
    assert np.max(skin[32, 31] - inferred[32, 31]) < 12
    np.testing.assert_array_equal(measured[32, 31], candidate[32, 31])


def test_oblique_wall_color_survives_modeled_lining_only_where_the_camera_sees_it():
    from geometry.surface import shading_normals
    from texture.basal import _observe, _patch

    v, f, uv, holes, atlas, _ = modeled_scene(1024)
    cam = Camera(
        np.diag([1.0, -1.0, -1.0]) @ Rotation.from_euler("y", -44, degrees=True).as_matrix(),
        np.array([0.0, 0.0, 590.0]), 1250, np.array([200.0, 200.0]),
    )
    # An incomplete side view shows ordinary skin across the upper wall. Its
    # unobserved recess must keep the same shading as a fit without this view.
    skin = [149, 104, 85]
    obs = SimpleNamespace(slot="left45", landmarks=np.zeros((468, 3)),
                          rgb=np.full((400, 400, 3), skin, np.uint8))
    prior = atlas.copy()
    refine_basal_texture(prior, v, f, uv, [], holes, lining_only=True)
    mask = np.zeros(atlas.shape[:2], np.uint8)
    refine_basal_texture(atlas, v, f, uv, [(obs, cam)], holes, lining_only=True, lining_mask=mask)

    box, triangles, bary, _, coords = _patch(f, uv, 1024, 1024, holes)
    position = np.einsum("hwi,hwij->hwj", bary, v[triangles])
    normal = np.einsum("hwi,hwij->hwj", bary, shading_normals(v, f, uv)[triangles])
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
    _, incidence, _ = _observe(obs, cam, v, f, position, normal, False)
    radius = np.linalg.norm(coords["left"], axis=-1)
    # A photographed, fully resolved wall stays exact. The narrow occlusion
    # boundary between skin and the recessed floor must have intermediate coverage.
    visible_distance = cv2.distanceTransform((incidence > 0.10).astype(np.uint8), cv2.DIST_L2, 5)
    visible = (radius < 0.99) & (incidence > 0.55) & (visible_distance >= 2.0)
    transition = (radius < 0.95) & (incidence > 0.12) & (visible_distance < 2.1)
    assert np.any((mask[box][transition] > 0) & (mask[box][transition] < 255))
    hidden = (radius < 0.85) & (incidence < 0.02)
    assert visible.sum() >= 4 and hidden.sum() >= 12
    assert np.all(atlas[box][visible] == skin) and not mask[box][visible].any()
    assert np.any(prior[box][visible] != skin)
    np.testing.assert_array_equal(atlas[box][hidden], prior[box][hidden])
