"""Sparse measurements for full profiles overlooked by the dense face landmarker."""

from functools import lru_cache
from pathlib import Path
from threading import RLock

import cv2
import mediapipe as mp
import numpy as np
from scipy.ndimage import median_filter

WEIGHT = Path(__file__).resolve().parents[1] / "weights" / "face_detection_yunet_2023mar.onnx"
LOCK = RLock()
SLOTS = ("right90", "left90")


@lru_cache(maxsize=1)
def detector():
    return cv2.FaceDetectorYN.create(str(WEIGHT), "", (640, 640), 0.75, 0.3)


def edge_samples(rgb, box, direction):
    """Refine a connected semantic face/hair contour against the original RGB background."""
    from texture.scalp import _LOCK, segmenter

    h, w = rgb.shape[:2]
    x, y, bw, bh = box
    x0, y0 = np.maximum(0, np.floor([x - 0.6 * bw, y - 0.40 * bh])).astype(int)
    x1, y1 = np.minimum([w, h], np.ceil([x + 1.6 * bw, y + 1.35 * bh])).astype(int)
    crop = rgb[y0:y1, x0:x1]
    if direction < 0:
        crop = crop[:, ::-1]
    scale = min(1.0, 640 / max(crop.shape[:2]))
    small = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    with _LOCK:
        result = segmenter().segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=small))
        labels = result.category_mask.numpy_view().copy()
    n, cc, stats, _ = cv2.connectedComponentsWithStats((labels == 3).astype("uint8"))
    if n < 2:
        return np.empty((0, 2))
    face = cc == np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
    face_y, face_x = np.nonzero(face)
    n, groups = cv2.connectedComponents((face | (labels == 1)).astype("uint8"))
    connected = groups == groups[face_y[len(face_y) // 2], face_x[len(face_x) // 2]]
    mask = cv2.resize(connected.astype("uint8"), crop.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    signal = cv2.GaussianBlur(crop, (3, 3), 0.7).astype(np.float32)
    radius = max(6, round(0.06 * bh))
    step = max(1, round(bh / 180))
    rows = []
    for cy in range(max(0, int(y - y0 - 0.08 * bh)), min(len(crop), int(y - y0 + 1.14 * bh)), step):
        hit = np.flatnonzero(mask[cy])
        if len(hit) < 8:
            continue
        edge = hit[-1]
        low = max(0, edge - radius)
        high = min(crop.shape[1], edge + radius + 1)
        outside = signal[cy, high : high + radius]
        if len(outside) < 5:
            continue
        background = np.median(outside, axis=0)
        noise = np.median(np.linalg.norm(outside - background, axis=1))
        if noise > 18:
            continue
        inside = np.linalg.norm(signal[cy, low:high] - background, axis=1) > max(14.0, 5 * noise)
        runs = np.flatnonzero(np.convolve(inside, np.ones(4), mode="valid") == 4)
        if len(runs) and runs[-1] + 4 < len(inside):
            cx = low + runs[-1] + 3
            rows.append([x0 + cx if direction > 0 else x1 - 1 - cx, cy + y0])
    return np.array(rows, dtype=float).reshape(-1, 2)


# A detection whose box is this much smaller than the largest face is background
# (a poster, a distant passer-by), not a second subject in the photo.
BACKGROUND_FACE_RATIO = 0.3


def drop_background_faces(rows):
    """Keep the detections that could be the subject; None stays None."""
    if rows is None or len(rows) < 2:
        return rows
    size = np.maximum(rows[:, 2], rows[:, 3])
    return rows[size >= BACKGROUND_FACE_RATIO * size.max()]


def apply_profile(obs):
    if not WEIGHT.is_file():
        obs.errors.append(
            "Yerel profil modeli bulunamadı. scripts/setup_python.sh ile model dosyalarını kurun."
        )
        return
    h, w = obs.rgb.shape[:2]
    ratio = min(1.0, 720 / max(h, w))
    frame = cv2.resize(obs.rgb, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    with LOCK:
        model = detector()
        model.setInputSize(frame.shape[1::-1])
        rows = model.detect(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))[1]
    rows = drop_background_faces(rows)
    count = len(rows) if rows is not None else 0
    obs.metrics["faces"] = count
    if count != 1:
        obs.errors.append(
            "Profilde tek bir yüz bulunamadı. Yalnızca bir yüzü gösteren net bir fotoğraf yükleyin."
        )
        return
    row = rows[0]
    box = row[:4].astype(float) / ratio
    x, y, bw, bh = box
    if min(bw, bh) < 96 or x < 0.008 * w or y < 0.008 * h or x + bw > 0.992 * w or y + bh > 0.992 * h:
        obs.errors.append("Profilde alın, çene ve burun kadrajda ve yeterince büyük görünmeli.")
        return
    features = row[4:14].reshape(5, 2) / ratio
    if obs.slot in ("right90", "left90"):
        direction = 1 if obs.slot == "right90" else -1
    else:
        # A free-angle photo: the nose points to the side the face is turned to.
        direction = 1 if features[2, 0] > x + 0.5 * bw else -1
    eye = features[0 if direction == 1 else 1]
    mouth = features[3 if direction == 1 else 4]
    nose = features[2]
    # A true side view has a protruding nose past both eyes. Landmarks of the
    # far eye/corner are used only for pose rejection and never as observations.
    # The far eye is hidden in a true profile and the detector only guesses it, often
    # right at the silhouette: the visible eye must lie clearly behind the nose, the
    # guessed one just not in front of it.
    ahead = np.sort(direction * (nose[0] - features[:2, 0]))
    if (
        ahead[1] < 0.025 * bh
        or ahead[0] < -0.02 * bh
        or not eye[1] + 0.06 * bh < nose[1] < mouth[1] - 0.04 * bh
        or np.ptp(features[:2, 0]) > 0.37 * bw
    ):
        obs.errors.append(
            "Profil yönü veya açısı uygun değil. Burnun işaret ettiği tarafı ve ayna seçimini kontrol edin."
        )
        return
    outline = edge_samples(obs.rgb, box, direction)
    around = abs(outline[:, 1] - nose[1]) <= 0.12 * bh
    if (
        len(outline) < 30
        or around.sum() < 6
        or not (outline[:, 1] < eye[1] - 0.06 * bh).any()
        or not (outline[:, 1] > mouth[1] + 0.03 * bh).any()
    ):
        obs.errors.append(
            "Alın, burun ve çene silueti seçilemiyor. Düz ve kontrastlı bir arka plan kullanın."
        )
        return
    nasal = outline[around]
    smoothed = median_filter(nasal[:, 0], 3, mode="nearest")
    tip = nasal[np.argmax(direction * smoothed)]
    if (
        abs(tip[0] - nose[0]) > 0.14 * bh
        or abs(tip[1] - nose[1]) > 0.115 * bh
        or direction * (tip[0] - eye[0]) < 0.09 * bh
    ):
        obs.errors.append("Algılanan burun ucu ile yüz silueti uyuşmuyor. Tam yandan tekrar çekin.")
        return
    inward = tip - [direction * 0.065 * bh, 0]
    pad = max(4, int(0.043 * bh))
    px, py = inward.astype(int)
    patch = obs.rgb[max(0, py - pad) : min(h, py + pad + 1), max(0, px - pad) : min(w, px + pad + 1)]
    if not patch.size:
        obs.errors.append("Profilde burun alanı kadraj dışına taşıyor.")
        return
    gray = cv2.cvtColor(cv2.resize(patch, (48, 48)), cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    brightness = float(np.median(gray))
    if sharpness < 5 or not 23 <= brightness <= 242:
        obs.errors.append("Profilde burun yeterince net veya iyi aydınlatılmış görünmüyor.")
        return

    def norm(points):
        return np.round(np.asarray(points) / [w, h], 6).tolist()

    obs.yaw = direction * 90.0
    obs.metrics.update(
        faceWidthPx=round(bw, 2),
        sharpness=round(sharpness, 3),
        brightness=round(brightness, 2),
        profile={
            "source": "yunet-silhouette",
            "direction": direction,
            "score": round(float(row[-1]), 5),
            "noseTip": norm(tip),
            "eye": norm(eye),
            "mouth": norm(mouth),
            "bounds": np.round(box / [w, h, w, h], 6).tolist(),
            "outline": norm(outline),
            "poseSource": "nominal_profile_side",
            "pitchMeasured": False,
        },
    )
    obs.warnings.append(
        "Profil açısı yaklaşık ±90° kabul edildi. Görünen göz, ağız köşesi ve dış kontur kullanıldı."
    )
