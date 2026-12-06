from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.storage import load_obs, save_obs
from preprocessing import analyze
from preprocessing.rear import _hair_region
from texture.rear import fit_rear_camera
from geometry.surface import complete_cranium, template


def test_rear_mask_rejects_cropped_and_empty():
    blank = np.zeros((128, 128), np.uint8)
    with pytest.raises(ValueError):
        _hair_region(blank)
    cv2.ellipse(blank, (0, 56), (45, 46), 0, 0, 360, 1, -1)
    with pytest.raises(ValueError, match="kadraj"):
        _hair_region(blank)


def test_real_rear_has_camera_and_no_face_landmarks(tmp_path):
    folder = Path("runtime/validation/hsrd/HSR0040-Body-004")
    if not (folder / "D03.jpg").is_file() or not (folder / "A05.jpg").is_file():
        pytest.skip("D03 arka çekimi ve A05 önden kontrol çekimi gerekiyor.")
    assert not analyze(folder / "A05.jpg", "back").ok
    photo = analyze(folder / "D03.jpg", "back")
    assert photo.ok and not len(photo.landmarks)
    save_obs(tmp_path, photo)
    restored = load_obs(tmp_path)
    np.testing.assert_array_equal(restored.scalp_mask, photo.scalp_mask)
    vertices, faces, uv = template()
    full, _, _, _, _ = complete_cranium(vertices, faces, uv, np.ones(len(vertices)))
    result = fit_rear_camera(restored, full, len(vertices))
    assert result is not None
    camera, mask, info = result
    assert info["observation_type"] == "rear_silhouette"
    assert info["reprojection_median_px"] is None and np.isfinite(camera.rotation).all()
    assert np.any(mask["labels"] == 1)
