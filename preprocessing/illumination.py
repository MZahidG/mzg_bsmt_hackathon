"""A second, illumination-normalized measurement of an already located face."""

import cv2
import numpy as np


_LOG = np.log(np.maximum(np.arange(256), 3.0)).astype(np.float32)


def normalized_luminance(rgb, landmarks):
    """Remove broad lighting gradients in log space, retaining local facial contours."""
    h, w = rgb.shape[:2]
    face_width = np.ptp(landmarks[:468, 0]) * w
    log_rgb = cv2.LUT(rgb, _LOG)
    log_luma = cv2.transform(log_rgb, np.array([[0.25, 0.54, 0.21]], dtype=np.float32))
    ratio = min(1.0, 52.0 / max(face_width, 1))
    small = cv2.resize(log_luma, (max(1, round(w * ratio)), max(1, round(h * ratio))),
                       interpolation=cv2.INTER_AREA)
    field = cv2.GaussianBlur(small, (0, 0), max(1, 0.20 * face_width * ratio))
    xy = np.rint(landmarks[:468, :2] * field.shape[::-1]).astype(int)
    x, y = np.clip(xy, 0, np.array(field.shape[::-1]) - 1).T
    center = np.median(field[y, x])
    field = cv2.resize(field, (w, h), interpolation=cv2.INTER_LINEAR)
    # Retain part of the broad shading so the nose and eye sockets remain visible
    # to the detector. This grayscale working image never supplies texture pixels.
    luma = 146 * np.exp(np.clip(log_luma - field + 0.24 * (field - center), -4., 1.1))
    return np.clip(np.rint(luma), 0, 255).astype(np.uint8)


def stabilize_landmarks(rgb, measured, detect):
    """Combine two estimates only when they identify the same face and landmarks."""
    luma = normalized_luminance(rgb, measured)
    result = detect(cv2.cvtColor(luma, cv2.COLOR_GRAY2RGB))
    if len(result.face_landmarks) != 1 or len(result.face_landmarks[0]) != len(measured):
        return measured
    stable = np.array([(p.x, p.y, p.z) for p in result.face_landmarks[0]])
    pixels = np.asarray(rgb.shape[1::-1])
    width = np.ptp(measured[:468, 0]) * pixels[0]
    movement = (stable - measured)[:, :2]
    distance = np.linalg.norm(movement * pixels, axis=1)
    if not np.isfinite(stable).all() or np.percentile(distance[:468], 85) > 0.035 * width:
        return measured
    # Cap the second vote per point: a drifting eyelid or a glint on an iris
    # should not move the camera or physical scale of the reconstruction.
    weight = 0.5 * np.minimum(1.0, 0.012 * width / np.maximum(distance, 1e-8))
    out = measured.copy()
    out[:, :2] += weight[:, None] * movement
    return out
