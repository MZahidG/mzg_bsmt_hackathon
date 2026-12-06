from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from geometry.surface import template
from preprocessing import analyze
from preprocessing import localization, vision
from reconstruction.fast import Camera


def test_off_center_crop_restores_full_camera_xy_and_relative_z(monkeypatch):
    """Project a known angled 3D face far off the image center, then observe it through a crop."""
    vertices = template()[0]
    frame = np.full((1200, 1600, 3), 120, np.uint8)
    h, w = frame.shape[:2]
    axis = np.diag([1, -1, -1])
    expected_rotation = cv2.Rodrigues(np.deg2rad([7.0, -39.0, 4.0]))[0]
    camera = Camera(
        axis @ expected_rotation, np.array([-210.0, -115.0, 1800.0]), 2100.0, np.array([w / 2, h / 2])
    )
    xy, depth = camera.project(vertices)
    box = np.stack([xy.min(0), np.ptp(xy, axis=0)])
    features = np.array([xy[[33, 133]].mean(0), xy[[263, 362]].mean(0), xy[4], xy[61], xy[291]])
    monkeypatch.setattr(localization, "proposals", lambda rgb: [[(box, features)]])
    obs = vision.Observation("left45", frame, metrics={"exifFocalPx": camera.focal})
    center = box[0] + box[1] / 2
    lo = np.floor(center - max(box[1])).astype(int)
    hi = np.ceil(center + max(box[1])).astype(int)
    expected_z = (depth - depth.mean()) / w

    def detect(crop):
        assert np.array_equal(crop.shape[:2], (hi - lo)[::-1])
        data = np.column_stack([(xy - lo) / (hi - lo), expected_z * w / (hi[0] - lo[0])])
        return SimpleNamespace(face_landmarks=[[SimpleNamespace(x=x, y=y, z=z) for x, y, z in data]])

    assert localization.recover_dense(obs, detect) is not None
    assert obs.rgb is frame
    np.testing.assert_allclose(obs.landmarks[:, :2] * [w, h], xy, atol=1e-8)
    np.testing.assert_allclose(obs.landmarks[:, 2], expected_z, atol=1e-10)
    np.testing.assert_allclose(obs.matrix[:3, :3], expected_rotation, atol=1e-7)
    np.testing.assert_allclose(obs.matrix[:3, 3], axis @ camera.translation / 10, atol=1e-7)
    assert obs.metrics["poseReprojectionMedianPx"] == 0
    wrong_result = detect(frame[lo[1] : hi[1], lo[0] : hi[0]])
    monkeypatch.setattr(localization, "proposals", lambda rgb: [[(box, features + [420, 0])]])
    failed = vision.Observation("left45", frame)
    assert localization.recover_dense(failed, lambda crop: wrong_result) is None
    assert not len(failed.landmarks)


LONDON = Path(__file__).resolve().parents[1] / "runtime/london/001"


@pytest.mark.parametrize(
    "slot,face_fraction",
    [
        ("front", 0.10),
        ("front", 0.08),
        ("left45", 0.10),
        ("left45", 0.08),
        ("right45", 0.10),
        ("right45", 0.08),
    ],
)
def test_distant_single_and_double_faces(tmp_path, slot, face_fraction):
    path = LONDON / f"{slot}.jpg"
    if not path.exists():
        pytest.skip("Local London images are not installed.")
    source = analyze(path, slot)
    w, h = 1650, 1900
    factor = w * face_fraction / source.metrics["faceWidthPx"]
    inset = cv2.resize(source.rgb, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    sh, sw = inset.shape[:2]
    frame = np.full((h, w, 3), 118, "uint8")
    x, y = int(0.46 * w), int(0.23 * h)
    frame[y : y + sh, x : x + sw] = inset
    image = tmp_path / "scene.png"
    Image.fromarray(frame).save(image)
    result = analyze(image, slot)
    assert result.ok and len(result.landmarks) == 478
    expected = source.landmarks[:468, :2] * [sw, sh] + [x, y]
    displacement = np.linalg.norm(result.landmarks[:468, :2] * [w, h] - expected, axis=1)
    assert np.median(displacement) < 5
    if slot == "left45" or (slot == "right45" and face_fraction == 0.08):
        assert result.metrics["poseSource"] == "full_frame_pnp"
        assert np.median(displacement) < 1.5 and displacement[4] < 1.5
        opposite = "right45" if slot == "left45" else "left45"
        wrong = analyze(image, opposite)
        assert not wrong.ok and any("açısı uygun değil" in message for message in wrong.errors)

    x, y = int(0.10 * w), int(0.61 * h)
    frame[y : y + sh, x : x + sw] = inset
    Image.fromarray(frame).save(image)
    ambiguous = analyze(image, slot)
    assert not ambiguous.ok and ambiguous.metrics["faces"] >= 2


def test_failed_auxiliary_detector_preserves_primary_and_abstains_on_recovery(monkeypatch):
    rgb = np.full((480, 640, 3), 100, np.uint8)
    land = np.ones((478, 3)) / 2
    obs = vision.Observation("front", rgb)

    def broken_model(_):
        raise cv2.error("unavailable")

    monkeypatch.setattr(localization, "proposals", broken_model)
    assert localization.check_additional_faces(obs, land, None) == 1
    assert localization.recover_dense(obs, None) is None
    assert obs.metrics["localizationModelError"]
    assert len(obs.landmarks) == 0


def test_distant_face_below_resolution_limit():
    path = LONDON / "left45.jpg"
    if not path.exists():
        pytest.skip("Local London images are not installed.")
    source = analyze(path, "left45")
    frame = np.full((1900, 1650, 3), 118, "uint8")
    ratio = 70 / source.metrics["faceWidthPx"]
    inset = cv2.resize(source.rgb, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    h, w = inset.shape[:2]
    frame[440 : 440 + h, 760 : 760 + w] = inset
    recovered = vision._analyze_rgb(frame, "left45")
    assert not recovered.ok
    if recovered.metrics.get("faceWidthPx"):
        assert recovered.metrics["faceWidthPx"] < 96
        assert any("yaklaştırın" in e for e in recovered.errors)
