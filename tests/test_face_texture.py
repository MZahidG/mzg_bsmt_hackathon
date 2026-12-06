from types import SimpleNamespace

import numpy as np

from geometry.surface import template
from reconstruction.fast import Camera
from texture.atlas import _photographic_bands, sample_atlas, uv_raster


def test_repeated_low_resolution_frames_cannot_duplicate_a_photographic_feature():
    # Same camera, same gray matte surface. A shifted, out-of-register dark stripe
    # occurs repeatedly in the (lower-resolution) video. Only the still samples
    # the true stripe. Inspect the baked texels at the two different positions.
    vertices, faces, uv = template()
    observations, cameras = [], []
    for i, size in enumerate([700] + [280] * 4):
        cx = size / 2
        cam = Camera(np.diag([1.0, -1.0, -1.0]), np.array([0, 0, 550]), size * 1.4, np.array([cx, cx]))
        xy = cam.project(vertices)[0]
        rgb = np.full((size, size, 3), 165, np.uint8)
        # At the nose base the true stripe lies on vertex 4. Video duplicates
        # place it roughly 4 model mm off centre in the same field of view.
        x = int(round(xy[4, 0] + (0 if i == 0 else 0.013 * size)))
        width = max(1, round(size * 0.002))
        rgb[:, x - width : x + width + 1] = 75
        observations.append(
            SimpleNamespace(
                rgb=rgb,
                landmarks=np.column_stack([xy / size, np.zeros(len(xy))]),
                slot="front" if i == 0 else "video",
                source="photo" if i == 0 else "video",
                yaw=0,
                metrics={},
            )
        )
        cameras.append(cam)
    atlas, base_shares, covered, inputs = sample_atlas(
        vertices, faces, uv, observations, cameras, 512, lambda *args: None
    )
    assert covered > 0.5
    # Small lateral patches only pass the depth test in the coarser frame buffers.
    assert sum(s["face_detail_fraction"] for s in inputs[1:]) < 0.05
    assert np.isclose(sum(base_shares), 1) and np.isclose(
        sum(s["face_detail_fraction"] for s in inputs), 1
    )
    x, y = np.rint(uv[4] * (atlas.shape[0] - 1)).astype(int)
    assert atlas[atlas.shape[0] - 1 - y, x].mean() < 100
    # Locate the video stripe's projected position on the front of the nose.
    ids, q, r = uv_raster(len(atlas))
    rows, cols = np.ogrid[: len(atlas), : len(atlas)]
    near_tip = np.hypot(rows - (len(atlas) - 1 - y), cols - x) < 30
    good = (ids >= 0) & near_tip
    b = np.stack((1 - q[good] - r[good], q[good], r[good]), axis=1)
    points = np.einsum("ni,nij->nj", b, vertices[faces[ids[good]]])
    projected = cameras[0].project(points)[0]
    target = cameras[0].project(vertices[4:5])[0][0] + [0.013 * 700, 0]
    sample = np.linalg.norm(projected - target, axis=1).argmin()
    assert atlas[good][sample].min() > 145


def test_native_crop_samples_the_same_points_as_full_resolution_photograph():
    import cv2

    vertices, faces, uv = template()
    large = 1200
    cam = Camera(np.diag([1.0, -1.0, -1.0]), np.array([0, 0, 550]), 1440, np.array([600, 600]))
    xy = cam.project(vertices)[0]
    # A native high-frequency pattern exposes subpixel coordinate and scale errors.
    rows, cols = np.mgrid[:large, :large]
    stripe = np.where((cols // 3 + rows // 5) % 2 == 0, 95, 180).astype(np.uint8)
    native = np.stack((stripe, stripe, stripe), axis=2)
    cv2.circle(native, tuple(np.rint(xy[5]).astype(int)), 7, (180, 95, 95), -1)
    landmarks = np.column_stack([xy / large, np.zeros(len(xy))])
    ordinary = SimpleNamespace(
        rgb=native, landmarks=landmarks, slot="front", source="photo", yaw=0, metrics={}
    )
    small_cam = Camera(cam.rotation, cam.translation, cam.focal / 2, cam.center / 2)
    small = cv2.resize(native, (600, 600), interpolation=cv2.INTER_AREA)
    crop = SimpleNamespace(
        **{
            **vars(ordinary),
            "rgb": small,
            "texture_rgb": native[200:995, 270:930].copy(),
            "texture_transform": (2, 2, -270, -200),
        }
    )
    measured = []
    for ob, c in ((ordinary, cam), (crop, small_cam)):
        measured.append(
            sample_atlas(vertices, faces, uv, [ob], [c], 512, lambda *args: None, skin_cleanup=True)
        )
    reference, with_crop = measured
    x, y = np.rint(uv[4] * 511).astype(int)
    interior = np.s_[511 - y - 20 : 511 - y + 20, x - 20 : x + 20]
    assert np.max(np.abs(reference[0][interior].astype(int) - with_crop[0][interior])) <= 2
    assert np.isclose(
        reference[3][0]["face_sampling_px_per_model_mm"],
        with_crop[3][0]["face_sampling_px_per_model_mm"],
    )
    assert with_crop[3][0]["rgb"] is small
    assert reference[3][0]["skin_cleanup"]["patches"] == 1
    assert with_crop[3][0]["skin_cleanup"] == reference[3][0]["skin_cleanup"]


def test_local_focus_and_luminance_recovery_do_not_strengthen_isolated_red_marks():
    import cv2

    y, x = np.mgrid[:160, :220]
    pattern = 17 * np.cos(x * 0.85) + 3 * np.cos(y * 0.91)
    original = np.uint8(np.array([183, 134, 117]) + pattern[..., None])
    rgb = np.full_like(original, [183, 134, 117])
    rgb[:, :80] = original[:, :80]
    rgb[:, 100:180] = cv2.GaussianBlur(original, (0, 0), 2.5)[:, 100:180]
    rgb[55, 205] = [168, 87, 76]
    rgb[115, 205] = [204, 155, 139]
    restored, _, _, focus = _photographic_bands(rgb, 1.4)
    assert focus[80, 40] > focus[80, 140]
    assert np.any(restored[:, :70] != rgb[:, :70])
    np.testing.assert_array_equal(restored[:, 190:], rgb[:, 190:])
    # Each RGB triplet receives only a neutral correction.
    delta = restored.astype(int) - rgb.astype(int)
    assert np.ptp(delta, axis=2).max() == 0
    assert np.abs(delta).max() <= 4
