from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from preprocessing import analyze, select_video, validate_set
from preprocessing.vision import load_rgb

ROOT = Path(__file__).resolve().parents[1]
LONDON = ROOT / "runtime/london/001"


def test_exif_rotation_and_mirror(tmp_path):
    source = Image.new("RGB", (300, 400), (0, 0, 0))
    source.paste((255, 100, 0), (0, 0, 150, 200))
    exif = Image.Exif()
    exif[274] = 6
    file = tmp_path / "portrait.jpg"
    source.save(file, exif=exif)
    upright = load_rgb(file)
    assert upright.shape == (300, 400, 3)
    assert np.array_equal(load_rgb(file, True), upright[:, ::-1])
    assert upright[10, -10, 0] > 240


def test_native_texture_crop_tracks_working_pixels_and_persists(tmp_path, monkeypatch):
    from backend.storage import load_obs, save_obs
    from preprocessing import vision
    from PIL import ImageOps

    monkeypatch.setattr(vision, "MAX_EDGE", 100)
    y, x = np.indices((300, 500))
    rgb = np.stack((x // 2, y // 2, np.full_like(y, 77)), axis=-1).astype("uint8")
    exif = Image.Exif()
    exif[274] = 6
    path = tmp_path / "large.png"
    Image.fromarray(rgb).save(path, exif=exif)
    working = vision.load_rgb(path, mirrored=True)
    xy = np.tile([[0.30, 0.32, 0.0], [0.46, 0.46, 0.0]], (234, 1))
    obs = vision.Observation(slot="front", rgb=working, landmarks=xy)
    vision._native_face_texture(path, True, obs)
    assert obs.texture_rgb is not None and max(obs.texture_rgb.shape[:2]) <= 100
    sx, sy, tx, ty = obs.texture_transform
    assert min(sx, sy) > 2.0
    assert obs.metrics["faceTextureWidthPx"] > 2 * np.ptp(xy[:, 0]) * working.shape[1]
    px, py = 22, 39
    crop_pixel = obs.texture_rgb[round(py * sy + ty), round(px * sx + tx)]
    with Image.open(path) as original:
        full = np.asarray(ImageOps.mirror(ImageOps.exif_transpose(original)))
    native_pixel = full[round((py + 0.5) * 5 - 0.5), round((px + 0.5) * 5 - 0.5)]
    np.testing.assert_allclose(crop_pixel, native_pixel, atol=1)
    save_obs(tmp_path / "upload", obs)
    loaded = load_obs(tmp_path / "upload")
    np.testing.assert_array_equal(loaded.texture_rgb, obs.texture_rgb)
    assert loaded.texture_transform == obs.texture_transform


def test_no_face_low_resolution_and_invalid_file(tmp_path):
    file = tmp_path / "image.png"
    Image.new("RGB", (128, 96), (60, 60, 60)).save(file)
    failed = analyze(file, "front")
    assert not failed.ok
    assert len(failed.errors) >= 2
    assert len(validate_set([failed])) >= 3
    file.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        analyze(file, "front")
    with pytest.raises(ValueError):
        select_video(file)


@pytest.fixture
def photos():
    files = [LONDON / f"{slot}.jpg" for slot in ("front", "right45", "left45")]
    if not all(p.exists() for p in files):
        pytest.skip("Yerel, izinli London benchmark fotoğrafları mevcut değil.")
    return [analyze(p, p.stem) for p in files]


def test_one_subject_three_real_views(photos):
    assert not validate_set(photos)
    assert all(obs.ok and obs.landmarks.shape == (478, 3) for obs in photos)
    assert photos[1].yaw - photos[2].yaw > 45


def test_swapped_or_repeated_capture(photos):
    right = analyze(LONDON / "right45.jpg", "left45")
    assert right.errors
    duplicate = analyze(LONDON / "front.jpg", "right45")
    assert validate_set([photos[0], duplicate, photos[2]])
    duplicate_extra = analyze(LONDON / "front.jpg", "extra")
    assert any("aynı çekim" in e for e in validate_set([*photos, duplicate_extra]))


def test_mirrored_and_double_face(photos, tmp_path):
    right = photos[1]
    path = tmp_path / "mirror.png"
    Image.fromarray(right.rgb[:, ::-1]).save(path)
    fixed = analyze(path, "right45", mirrored=True)
    assert fixed.ok and abs(fixed.yaw - right.yaw) < 1
    assert not analyze(path, "right45").ok
    picture = photos[0].rgb
    double = np.concatenate([picture, picture], axis=1)
    Image.fromarray(double).save(path)
    double_result = analyze(path, "front")
    assert not double_result.ok and double_result.metrics["faces"] >= 2


def test_exposure_and_blur(photos, tmp_path):
    image = photos[0].rgb
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=26)
    filename = tmp_path / "poor.png"
    Image.fromarray(blurred).save(filename)
    result = analyze(filename, "front")
    assert not result.ok or any("netliği" in s for s in result.warnings)
    Image.fromarray(image // 25).save(filename)
    dark = analyze(filename, "front")
    assert not dark.ok and any("ışık" in e for e in dark.errors)


def test_video_selects_observed_new_poses(photos, tmp_path):
    path = tmp_path / "sweep.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8, (512, 512))
    assert out.isOpened()
    for observation in photos:
        rgb = cv2.resize(observation.rgb, (512, 512))
        for _ in range(8):
            out.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    out.release()
    selected = select_video(path, [photos[0]])
    assert len(selected) == 2
    assert all(p.ok and p.source == "video" and p.frame_index is not None for p in selected)
    assert {np.sign(p.yaw) for p in selected} == {-1, 1}
    assert select_video(path, photos) == []


def test_heic_content_and_spoofed_extension(tmp_path):
    photo = Image.new("RGB", (320, 240), "black")
    photo.paste((240, 100, 10), (0, 0, 80, 160))
    path = tmp_path / "camera.heic"
    path.write_bytes((ROOT / "tests/fixtures/heif-color-patch.bin").read_bytes())
    decoded = load_rgb(path)
    assert decoded.shape == (240, 320, 3)
    assert decoded[80, 30, 0] > 200
    assert np.array_equal(load_rgb(path, True), decoded[:, ::-1])
    photo.save(path, format="GIF")
    with pytest.raises(ValueError):
        load_rgb(path)


def test_exif_focal_estimate_after_resize_and_digital_zoom(tmp_path):
    photo = Image.new("RGB", (3000, 2000), "black")
    file = tmp_path / "camera.jpg"
    exif = Image.Exif()
    exif[41989] = 50
    photo.save(file, exif=exif)
    result = analyze(file, "front")
    assert result.focal_px == pytest.approx(
        50 * np.hypot(*result.rgb.shape[:2]) / np.hypot(36, 24), rel=1e-6
    )
    exif[41988] = 2
    photo.save(file, exif=exif)
    assert analyze(file, "front").focal_px is None


def test_sparse_profile_side_and_required_gate(tmp_path):
    path = ROOT / "runtime/london_profiles/001/right90.jpg"
    if not path.is_file():
        pytest.skip("Yerel tam profil fixture indirilmedi.")
    ob = analyze(path, "right90")
    assert ob.ok and not len(ob.landmarks)
    assert len(ob.metrics["profile"]["outline"]) >= 30
    assert ob.metrics["profile"]["poseSource"] == "nominal_profile_side"
    assert not analyze(path, "left90").ok
    assert not analyze(path, "right45").ok
    assert not analyze(path, "right90", profile_fallback=False).ok
    duplicate = np.concatenate([ob.rgb, ob.rgb], axis=1)
    file = tmp_path / "multiple.jpg"
    Image.fromarray(duplicate).save(file)
    assert not analyze(file, "right90").ok


def test_full_profile_quality_and_mirroring(tmp_path):
    source = ROOT / "runtime/london_profiles/001/right90.jpg"
    if not source.is_file():
        pytest.skip("Yerel tam profil fixture indirilmedi.")
    rgb = load_rgb(source)
    h, w = rgb.shape[:2]
    path = tmp_path / "profile.jpg"
    Image.fromarray(rgb[:, ::-1]).save(path)
    assert analyze(path, "right90", mirrored=True).ok
    assert not analyze(path, "right90").ok
    profile = analyze(source, "right90").metrics["profile"]
    nx, ny = np.rint(np.asarray(profile["noseTip"]) * [w, h]).astype(int)
    width = int(profile["bounds"][2] * w * 0.28)
    occluded = rgb.copy()
    occluded[ny - width : ny + width, nx - width : nx + width] = 45
    for image in (rgb // 28, np.full_like(rgb, 170), cv2.GaussianBlur(rgb, (0, 0), 20), occluded):
        Image.fromarray(image).save(path)
        assert not analyze(path, "right90").ok
