"""A known planar card at pupil depth supplies a local metric reference."""

import cv2
import numpy as np


def apply_length_reference(vertices, result, reference):
    """Keep the supplied distance and the calibrated camera projections in agreement."""
    a, b = reference["a"], reference["b"]
    if min(a, b) < 0 or max(a, b) >= 468 or a == b:
        raise ValueError("İki farklı yüz referans noktası seçin.")
    factor = reference["mm"] / max(float(np.linalg.norm(vertices[a] - vertices[b])), 1e-8)
    if not 0.4 <= factor <= 2.5:
        raise ValueError("Fiziksel referans uzunluğu model aralığının dışında.")
    for camera in result.get("cameras", []):
        for key in ("translation", "translation_mm"):
            if key in camera:
                camera[key] = (np.asarray(camera[key]) * factor).tolist()
    for opening in (result.get("nostrils") or {}).values():
        for key in ("recess_from_base_model_mm", "rim_from_base_model_mm"):
            if key in opening:
                opening[key] *= factor
    for region in ("dorsum", "tip", "base"):
        fit = (result.get("capture_fit") or {}).get(region, {})
        if "max_displacement_mm" in fit:
            fit["max_displacement_mm"] *= factor
    result["calibration"] = dict(method="reference", label="Ölçülen referansla ölçeklendi", factor=factor, **reference)
    return vertices * factor


def card_ipd(obs, card):
    corners = np.asarray(card["corners"], np.float32)
    width, height = card["width_mm"], card["height_mm"]
    if (
        corners.shape != (4, 2)
        or not np.isfinite(corners).all()
        or (corners < 0).any()
        or (corners > 1).any()
    ):
        raise ValueError("Kartın dört köşesini fotoğraf üzerinde sırayla işaretleyin.")
    if abs(obs.yaw) > 15 or abs(obs.pitch) > 20:
        raise ValueError("Kart kalibrasyonu için önden ve dik bir çekim kullanın.")
    pixels = (corners * obs.rgb.shape[1::-1]).astype(np.float32)
    if not cv2.isContourConvex(pixels) or abs(cv2.contourArea(pixels)) < 900:
        raise ValueError("Kart köşelerini sol üstten başlayarak saat yönünde yeniden seçin.")
    plane = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    H = cv2.getPerspectiveTransform(pixels, plane)
    iris = (obs.landmarks[[468, 473], :2] * obs.rgb.shape[1::-1]).astype(np.float32)
    xy = cv2.perspectiveTransform(iris[None], H)[0]
    length = float(np.linalg.norm(xy[1] - xy[0]))
    if not 30 <= length <= 95:
        raise ValueError(
            "Karttan bulunan göz aralığı güvenilir değil. Boyutu, sıralamayı ve derinliği kontrol edin."
        )
    return length, {
        "method": "planar_card",
        "label": "Kart düzlemiyle ölçeklendi",
        "corners": corners.tolist(),
        "width_mm": width,
        "height_mm": height,
        "image_to_plane": H.tolist(),
        "assumption": "Kart ve iki göz bebeği aynı düzlemde olmalı.",
    }
