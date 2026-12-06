"""Compare a previous three-photo head and revised head against source and held-out scalp imagery."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from benchmarks.source_render import render_source
from geometry.surface import template
from preprocessing import analyze
from reconstruction.fast.profile import _camera
from texture.scalp import segment_heads


def read_mesh(directory):
    with np.load(directory / "model.npz") as data:
        geometry = tuple(data[k] for k in ("vertices", "faces", "uv"))
    return geometry + (np.asarray(Image.open(directory / "texture.png")),)


def scalp_region(ob):
    h, w = ob.rgb.shape[:2]
    mask = segment_heads([ob])[0]
    xf, yf = mask["offset"]
    m = cv2.resize(
        mask["labels"], None, fx=1 / mask["ratio"], fy=1 / mask["ratio"], interpolation=cv2.INTER_NEAREST
    )
    labels = np.zeros((h, w), np.uint8)
    sh = labels[yf : yf + m.shape[0], xf : xf + m.shape[1]].shape
    labels[yf : yf + sh[0], xf : xf + sh[1]] = m[: sh[0], : sh[1]]
    eye = (
        ob.landmarks[[33, 263], 1].mean()
        if len(ob.landmarks) >= 468
        else ob.metrics["profile"]["eye"][1]
    ) * h
    return labels, int(eye)


def score(ob, camera, old, new):
    source, eye = scalp_region(ob)
    rgb = ob.rgb.astype(np.float32)
    ref = source[:eye] > 0
    hair = cv2.erode((source == 1).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    rendered = [render_source(*mesh, camera) for mesh in (old, new)]
    common = hair & rendered[0][1] & rendered[1][1]
    common[eye:] = False

    def bandwidth(rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return np.mean(abs(gray - cv2.GaussianBlur(gray, (0, 0), 2))[common])

    def metrics(result):
        color, vis = result
        inter = np.count_nonzero(ref & vis[:eye])
        union = np.count_nonzero(ref | vis[:eye])
        raw_mae = np.mean(abs(color.astype(np.float32) - rgb).mean(2)[common])
        return {
            "upper_head_iou": round(inter / union, 4),
            "hair_rgb_mae": round(float(raw_mae), 3),
            "hair_highpass_to_source": round(float(bandwidth(color) / max(bandwidth(rgb), 1.0e-4)), 3),
        }

    return {
        "slot": ob.slot,
        "common_interior_hair_pixels": int(common.sum()),
        "baseline": metrics(rendered[0]),
        "revised": metrics(rendered[1]),
    }


def save_frontal_comparison(ob, camera, mesh, destination):
    """Save a local full-head proof with the same image coordinates on both sides."""
    colors, visible = render_source(*mesh, camera)
    x, y, width, height = cv2.boundingRect(visible.astype(np.uint8))
    pad = round(height * 0.08)
    bounds = np.s_[max(0, y - pad) : y + height + pad, max(0, x - pad) : x + width + pad]
    rendering = np.full_like(colors, [25, 36, 40])
    rendering[visible] = colors[visible]
    pair = np.hstack((ob.rgb[bounds], rendering[bounds]))
    Image.fromarray(pair).save(destination, quality=91)


def compare(subject, baseline, revised):
    original_dir = baseline / subject
    old = read_mesh(original_dir)
    new = read_mesh(revised / subject)
    cameras = json.loads((original_dir / "result.json").read_text())["cameras"]
    _, faces, _ = template()
    results = []
    for slot in ("front", "right45", "left45", "right90", "left90"):
        profile = slot in ("right90", "left90")
        ob = analyze(
            Path("runtime") / ("london_profiles" if profile else "london") / subject / (slot + ".jpg"),
            slot,
        )
        if profile:
            cam = _camera(old[0][:468], faces, ob)[0]
            item = dict(
                focal_px=cam.focal,
                rotation=cam.rotation,
                translation_mm=cam.translation,
                center_px=cam.center,
                image_size=list(ob.rgb.shape[1::-1]),
            )
        else:
            item = next(c for c in cameras if c["slot"] == slot)
        results.append(score(ob, item, old, new))
        if subject == "001" and slot == "front":
            save_frontal_comparison(ob, item, new, revised / subject / "full_head_front.jpg")
    return {"subject": subject, "views": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("revised", type=Path)
    p.add_argument("--metrics", type=Path, required=True)
    args = p.parse_args()
    result = {
        "protocol": "Three input photos per person in both models. Source-camera render and two true profiles never used to fit the models. Withheld camera poses registered on visible eye, mouth and non-nasal facial contour. Same camera applied to both. IoU on photograph skin+hair segmentation above eye. RGB absolute and high-pass magnitude ratio on eroded hair pixels visible on both rendered heads. Rendered without lighting.",
        "rows": [compare(sub, args.baseline, args.revised) for sub in ("001", "083", "173")],
    }
    args.metrics.write_text(json.dumps(result, indent=2) + "\n")
