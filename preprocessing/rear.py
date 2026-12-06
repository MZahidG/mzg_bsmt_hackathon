"""Identify a single visible hair silhouette in a user-labelled rear capture."""

import cv2
import numpy as np


def _hair_region(labels):
    _, components, stats, _ = cv2.connectedComponentsWithStats(np.isin(labels, [1, 3]).astype("uint8"))
    if len(stats) < 2:
        raise ValueError("Başın arkası seçilemedi. Saçın tamamını sade bir fon önünde çekin.")
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    keep = components == index
    x, y, w, h, area = stats[index].tolist()
    if (
        area < 0.025 * labels.size
        or w < 25
        or h < 25
        or not 0.3 <= w / h <= 1.75
        or (labels[keep] == 1).mean() < 0.6
    ):
        raise ValueError(
            "Arka saç konturu yeterince görünmüyor. Başın tam arkasından, omuz hizasında çekin."
        )
    if np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] > 0.35 * area) > 1:
        raise ValueError("Birden fazla baş bölgesi görünüyor. Kadrajda tek kişi olmalı.")
    if x < 2 or y < 2 or x + w >= labels.shape[1] - 1 or y + h >= labels.shape[0] - 1:
        raise ValueError("Saç konturu kadrajın dışında. Başın üstünde ve iki yanında boşluk bırakın.")
    return np.where(keep, labels, 0).astype(np.uint8), np.array([x, y, w, h])


def observe_rear(obs):
    # First locate the head in the whole image; a second, tighter pass preserves hairline detail.
    from texture.scalp import classify_head

    image = obs.rgb
    h, w = image.shape[:2]
    reduced = min(1.0, 640 / max(w, h))
    overview = cv2.resize(image, None, fx=reduced, fy=reduced, interpolation=cv2.INTER_AREA)
    _, box = _hair_region(classify_head(overview))
    x, y, sw, sh = box / reduced
    pad = max(sw, sh) * 0.28
    x0, y0 = np.maximum(0, np.floor([x - pad, y - pad])).astype(int)
    x1, y1 = np.minimum([w, h], np.ceil([x + sw + pad, y + sh + pad])).astype(int)
    ratio = min(1.0, 640 / max(x1 - x0, y1 - y0))
    crop = cv2.resize(image[y0:y1, x0:x1], None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    labels, box = _hair_region(classify_head(crop))
    x, y, sw, sh = box
    if min(sw, sh) / ratio < 96:
        raise ValueError("Arka saç fotoğrafında baş çok küçük. Kamerayı yaklaştırın.")
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    hair = cv2.erode((labels == 1).astype(np.uint8), np.ones((5, 5), np.uint8)) != 0
    if hair.sum() < 80 or float(np.std(gray[hair])) < 2.5:
        raise ValueError("Arka saç dokusu seçilemiyor. Net ve dengeli ışıkta bir fotoğraf yükleyin.")
    obs.yaw = 180.0
    obs.scalp_mask = labels
    obs.metrics["rear"] = {
        "method": "segmented_hair_silhouette",
        "offset": [int(x0), int(y0)],
        "ratio": ratio,
        "head_width_px": round(float(sw / ratio), 2),
        "head_height_px": round(float(sh / ratio), 2),
    }
    obs.metrics["brightness"] = float(np.median(gray[hair]))
