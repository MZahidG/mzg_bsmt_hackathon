from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from geometry.surface import template
from reconstruction.fast import Camera
from texture.photometry import _correct, balance_captures


def _scene(albedo):
    v, _, _ = template()
    cameras, observations = [], []
    for slot, angle in (("front", 0), ("left45", -41), ("right45", 46)):
        cam = Camera(np.diag([1., -1., -1.]) @ Rotation.from_euler("y", angle, degrees=True).as_matrix(),
                     np.array([0., 0., 530.]), 990., np.array([210., 210.]))
        rgb = np.full((420, 420, 3), albedo, np.uint8)
        xy, _ = cam.project(v)
        observations.append(SimpleNamespace(slot=slot, source="photo", rgb=rgb,
                                            landmarks=xy / [420, 420], texture_rgb=None))
        cameras.append(cam)
    return v, cameras, observations


@pytest.mark.parametrize("albedo", [[76, 52, 43], [183, 139, 110]])
def test_gain_cast_and_directional_shading_are_reconciled_from_three_photos(albedo):
    v, cams, obs = _scene(albedo)
    # Simulate linear-light colour gains independently of the correction model.
    ob = obs[2]
    xy = ob.landmarks[[10, 152]] * [420, 420]
    center = xy.mean(axis=0)
    scale = np.linalg.norm(xy[0] - xy[1]) / 2
    yy, xx = np.mgrid[:420, :420]
    lateral = np.clip((xx - center[0]) / scale, -1.2, 1.2)
    vertical = np.clip((yy - center[1]) / scale, -1.2, 1.2)
    # A camera changing illuminant and exposure, with a side-to-side shade gradient.
    radiance = ((np.array(albedo) / 255 + 0.055) / 1.055) ** 2.4
    image = radiance * 2 ** (np.array([-.82, -.54, -.30]) + (0.55 * lateral - 0.22 * vertical)[..., None])
    ob.rgb = np.rint(255 * (1.055 * image ** (1 / 2.4) - 0.055)).clip(0, 255).astype(np.uint8)
    raw = ob.rgb.copy()
    result, report = balance_captures(v, obs, cams)
    assert len(report["views"]) == 3
    assert report["reference"] == "shared_skin"
    np.testing.assert_array_equal(obs[2].rgb, raw)
    xy = cams[2].project(v[[1, 4, 10, 205, 425, 17, 195, 101, 330]])[0].round().astype(int)
    values = result[2].rgb[xy[:, 1], xy[:, 0]].astype(float)
    before = np.abs(raw[xy[:, 1], xy[:, 0]].astype(float) - albedo).mean()
    assert np.abs(values - albedo).mean() < before * 0.52
    # The two independent ordinary exposures remain close to their actual complexion.
    assert abs(result[0].rgb[210, 210].astype(float) - albedo).max() < 8


def test_unresolved_or_single_capture_and_half_pixel_native_crop():
    v, cams, obs = _scene([137, 96, 87])
    for ob in obs:
        ob.rgb[:] = 255
    result, report = balance_captures(v, obs, cams)
    assert report["views"] == [] and result[0] is obs[0]
    result, _ = balance_captures(v, obs[:1], cams[:1])
    assert result[0] is obs[0]

    base = np.full((100, 120, 3), [124, 90, 86], np.uint8)
    base[34:39, 61:66] = [143, 77, 65]
    model = np.array([.36, .28, .12, .44, -.3])
    center = np.array([60, 50])
    full = _correct(base, model, center, 46)
    crop = np.repeat(np.repeat(base[20:80, 10:100], 2, axis=0), 2, axis=1)
    native = _correct(crop, model, center, 46, (2., 2., -19.5, -39.5))
    np.testing.assert_allclose(native[::2, ::2].astype(float), full[20:80, 10:100], atol=1)
    assert int(full[35, 62, 0]) - int(full[35, 62, 1]) > 50


def test_archived_diffuse_illumination_transfer_keeps_hidden_chart_and_detail(tmp_path):
    from texture.views import bake_views

    xy = np.array([[-20, -20], [20, -20], [0, 20]])
    v = np.vstack((np.column_stack((xy, [10] * 3)), np.column_stack((xy, [0] * 3))))
    f = np.array([[0, 1, 2], [3, 4, 5]])
    uv = np.array([[.05, .1], [.45, .1], [.25, .9], [.80, .1], [.98, .1], [.89, .9]])
    cam = Camera(np.diag([1., -1., -1.]), np.array([0., 0., 100.]), 100., np.array([48., 48.]))
    obs = SimpleNamespace(slot="front", rgb=np.full((96, 96, 3), [114, 91, 83], np.uint8),
                          metrics={}, landmarks=np.tile([[.5, .5]], (468, 1)))
    mask = {"labels": np.ones((96, 96), np.uint8), "ratio": 1., "offset": np.zeros(2)}
    atlas = np.full((64, 64, 3), 158, np.uint8)
    atlas[32, 16] = 140
    bake_views(tmp_path, v, f, uv, [(obs, cam, mask)], 64, False, legacy_atlas=atlas, balance_legacy=True)
    assert atlas[32, 17].mean() < 119
    assert (atlas[32, 17].astype(float) - atlas[32, 16]).mean() > 13
    np.testing.assert_array_equal(atlas[32, 56], [158, 158, 158])
