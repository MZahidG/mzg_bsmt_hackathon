"""Register a labelled rear photograph to the visible upper cranial silhouette."""

import cv2
import numpy as np
from scipy.optimize import least_squares

from reconstruction.fast import Camera


def fit_rear_camera(obs, head, face_count):
    stats = obs.metrics["rear"]
    ratio = stats["ratio"]
    offset = np.asarray(stats["offset"])
    labels = obs.scalp_mask
    contours, _ = cv2.findContours(
        (labels > 0).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    boundary = max(contours, key=cv2.contourArea)[:, 0].astype(float) / ratio + offset
    # Use the crown and sides above the nape. Hair hanging onto clothing cannot establish head scale.
    top = boundary[:, 1].min()
    width = stats["head_width_px"]
    outline = boundary[boundary[:, 1] <= top + 0.92 * width]
    if len(outline) < 5:
        return None
    angles = np.linspace(-np.pi, 0, 31)
    directions = np.array([np.cos(angles), np.sin(angles)])
    supports = np.max(outline @ directions, axis=0)
    h, w = obs.rgb.shape[:2]
    focal = obs.focal_px or 1.35 * max(w, h)
    center = np.array([w / 2, h / 2])
    cranial = head[face_count:]
    origin = (cranial.min(0) + cranial.max(0)) * 0.5
    depth = focal * np.ptp(cranial[:, 0]) / width
    screen_center = [np.mean([outline[:, 0].min(), outline[:, 0].max()]), top + 0.58 * width]

    def camera(parameters):
        dx, dy, log_scale, roll = parameters
        c, s = np.cos(roll), np.sin(roll)
        rotation = np.array([[-c, s, 0.0], [-s, -c, 0.0], [0.0, 0.0, 1.0]])
        z = depth * np.exp(log_scale)
        screen = (np.asarray(screen_center) + np.array([dx, dy]) * width - center) * z / focal
        return Camera(rotation, np.r_[screen, z] - rotation @ origin, focal, center)

    def deviations(parameters):
        xy, _ = camera(parameters).project(cranial)
        upper = xy[xy[:, 1] <= xy[:, 1].min() + 0.92 * width]
        return (np.max(upper @ directions, axis=0) - supports) / width

    def residual(parameters):
        return np.r_[deviations(parameters), parameters[3] * 0.25, parameters[2] * 0.055]

    result = least_squares(
        residual,
        np.zeros(4),
        bounds=([-0.45, -0.45, -0.6, -0.18], [0.45, 0.45, 0.6, 0.18]),
        loss="soft_l1",
        f_scale=0.02,
        max_nfev=50,
    )
    errors = np.abs(deviations(result.x))
    if np.quantile(errors, 0.9) > 0.11:
        return None
    cam = camera(result.x)
    info = {
        "slot": "back",
        "source": "photo",
        "timestamp_s": None,
        "image_size": [w, h],
        "center_px": cam.center.tolist(),
        "focal_px": cam.focal,
        "focal_source": "exif_35mm" if obs.focal_px else "image_size_prior",
        "rotation": cam.rotation.tolist(),
        "translation_mm": cam.translation.tolist(),
        "yaw_deg": 180.0,
        "pitch_deg": 0.0,
        "pose_source": "labelled_rear_with_upper_silhouette_fit",
        "observation_type": "rear_silhouette",
        "silhouette_support_median_px": float(np.median(errors) * width),
        "reprojection_median_px": None,
        "texture_contribution_fraction": 0.0,
    }
    return cam, {"labels": labels, "offset": offset, "ratio": ratio}, info
