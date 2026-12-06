"""Recover a dense face from its actual pixels when the full-frame detector misses."""

from dataclasses import replace

import cv2
import numpy as np

from .profile import LOCK, WEIGHT, detector, drop_background_faces


def proposals(rgb):
    """Check two image scales so a second, smaller face is not silently discarded.

    Faces far smaller than the largest one are background and are not proposals.
    """
    h, w = rgb.shape[:2]
    scales = []
    for edge in dict.fromkeys(min(max(h, w), limit) for limit in (720, 1200)):
        ratio = edge / max(w, h)
        frame = cv2.resize(rgb, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        with LOCK:
            model = detector()
            model.setInputSize(frame.shape[1::-1])
            rows = drop_background_faces(model.detect(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))[1])
        if rows is not None:
            scale = np.array(frame.shape[1::-1]) / [w, h]
            scales.append(
                [(row[:4].reshape(2, 2) / scale, row[4:14].reshape(5, 2) / scale) for row in rows]
            )
    return scales


def _single_candidate(scales):
    candidate = None
    for faces in scales:
        if len(faces) > 1:
            return len(faces), None
        box, features = faces[0]
        if candidate is None:
            candidate = box, features
        else:
            other = candidate[0]
            common = _intersection_area(box, other)
            if common < 0.35 * (box[1].prod() + other[1].prod() - common):
                return 2, None
    return (1, candidate) if candidate else (0, None)


def _intersection_area(a, b):
    lo = np.maximum(a[0], b[0])
    hi = np.minimum(a.sum(axis=0), b.sum(axis=0))
    return np.maximum(0, hi - lo).prod()


def _proposals_for_observation(obs):
    if not WEIGHT.is_file():
        obs.metrics["localizationModelError"] = "FileNotFoundError"
        return []
    try:
        return proposals(obs.rgb)
    except (cv2.error, OSError, RuntimeError) as exc:
        obs.metrics["localizationModelError"] = type(exc).__name__
        return []


def _features(px):
    return np.array([px[[33, 133]].mean(0), px[[263, 362]].mean(0), px[4], px[61], px[291]])


def check_additional_faces(obs, landmarks, detect):
    """Require independent dense landmarks before rejecting an existing valid face."""
    px = landmarks[:468, :2] * obs.rgb.shape[1::-1]
    reference = _features(px)
    for faces in _proposals_for_observation(obs):
        for box, features in faces:
            face_size = max(box[1])
            if np.median(np.linalg.norm(reference - features, axis=1)) < 0.35 * face_size:
                continue
            for result, _, _, _, measured in _measurements(obs, box, features, detect):
                if len(result.face_landmarks) > 1:
                    return len(result.face_landmarks)
                points_apart = np.linalg.norm(_features(measured) - reference, axis=1)
                if np.median(points_apart) > 0.35 * face_size:
                    return 2
    return 1


def _measurements(obs, box, features, detect):
    h, w = obs.rgb.shape[:2]
    center = box[0] + box[1] / 2
    longest = max(box[1])
    # A wider context can help a turned head, a closer crop can help a distant one.
    for extent in (2.0, 1.5, 2.75):
        lo = np.maximum(0, np.floor(center - extent * longest / 2)).astype(int)
        hi = np.minimum([w, h], np.ceil(center + extent * longest / 2)).astype(int)
        if np.any(hi <= lo):
            continue
        result = detect(obs.rgb[lo[1] : hi[1], lo[0] : hi[0]])
        if len(result.face_landmarks) > 1:
            yield result, None, None, None, None
            return
        if not result.face_landmarks:
            continue
        points = np.array([(p.x, p.y, p.z) for p in result.face_landmarks[0]])
        px = points[:, :2] * (hi - lo) + lo
        # YuNet eye centers, nose tip and mouth corners must identify the same face.
        distance = np.linalg.norm(_features(px) - features, axis=1)
        if np.median(distance) > 0.18 * longest or max(distance) > 0.34 * longest:
            continue
        points[:, :2] = px / [w, h]
        points[:, 2] *= (hi[0] - lo[0]) / w

        yield result, lo, hi, points, px


def recover_dense(obs, detect):
    """Set full-frame landmarks and pose only for a face confirmed by both detectors."""
    count, candidate = _single_candidate(_proposals_for_observation(obs))
    obs.metrics["faces"] = count
    if count != 1:
        return None
    box, features = candidate
    for result, lo, hi, points, px in _measurements(obs, box, features, detect):
        if len(result.face_landmarks) > 1:
            obs.metrics["faces"] = len(result.face_landmarks)
            return None
        # A crop-centered transform has the wrong principal point for this photo.
        # Refit rotation and translation using the same full-frame camera as reconstruction.
        from geometry.surface import template
        from reconstruction.fast import make_camera

        base = template()[0]
        try:
            camera = make_camera(base, replace(obs, landmarks=points))
        except (cv2.error, ValueError):
            continue
        residual = np.median(np.linalg.norm(camera.project(base)[0] - px[:468], axis=1))
        if not np.isfinite(residual) or residual > 0.08 * max(box[1]):
            continue
        axes = np.diag([1, -1, -1])
        obs.landmarks = points
        obs.matrix = np.eye(4)
        obs.matrix[:3, :3] = axes @ camera.rotation
        obs.matrix[:3, 3] = axes @ camera.translation / 10  # canonical matrix uses cm
        obs.metrics.update(
            landmarkSource="yunet_crop_mediapipe",
            poseSource="full_frame_pnp",
            landmarkCropPx=[*lo.tolist(), *hi.tolist()],
            poseReprojectionMedianPx=round(float(residual), 3),
        )
        return result
    return None
