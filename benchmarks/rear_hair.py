"""Compare the same person's posterior hair rendering, with and without their rear photo."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from preprocessing import analyze
from reconstruction import run

from .source_render import render_source


def compare(folder, output):
    photos = [
        analyze(folder / (name + ".jpg"), slot)
        for name, slot in [("A05", "front"), ("F06", "right45"), ("B04", "left45")]
    ]
    rear = analyze(folder / "D03.jpg", "back")
    assert rear.ok, rear.errors
    materials = []
    for label, obs in [("three", photos), ("four", [*photos, rear])]:
        out = output / label
        result = run(obs, out, "fast", 1024)
        with np.load(out / "model.npz") as arrays:
            mesh = [arrays[name] for name in ("vertices", "faces", "uv")]
        with Image.open(out / "texture.png") as im:
            atlas = np.asarray(im.convert("RGB"))
        materials.append((mesh, atlas, result))
    meta = materials[1][-1]
    rear_result = meta["scalp"]["rear_photo"]
    assert rear_result["registered"] and rear_result["scalp_texture_weight"] > 0, rear_result
    cam = next(c for c in meta["cameras"] if c["slot"] == "back").copy()
    ox, oy = rear.metrics["rear"]["offset"]
    scale = rear.metrics["rear"]["ratio"]
    mask = rear.scalp_mask
    # Crop and rescale the evaluation camera to the actual segmented source crop.
    cam["image_size"] = list(mask.shape[::-1])
    cam["center_px"] = ((np.asarray(cam["center_px"]) - [ox, oy]) * scale).tolist()
    cam["focal_px"] *= scale
    ys, xs = np.indices(mask.shape, dtype=np.float32)
    source = cv2.remap(rear.rgb, xs / scale + ox, ys / scale + oy, cv2.INTER_LINEAR)
    renders = [render_source(*mesh, atlas, cam) for mesh, atlas, _ in materials]
    region = cv2.erode((mask == 1).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    region &= renders[0][1] & renders[1][1]
    assert region.sum() > 150
    err = [float(np.abs(im.astype(float) - source).mean(2)[region].mean()) for im, _ in renders]
    return {
        "source": "HSRD-100 HSR0040-Body-004; A05, B04 and F06 as facial sources, D03 as optional rear.",
        "protocol": "Same registered posterior camera for both unlit textured renders; mean absolute RGB difference (0–255) over eroded photographed hair visible in both. D03 is an input to the four-photo model, so this measures reproduction of observed hair, not unseen-view accuracy.",
        "compared_pixels": int(region.sum()),
        "three_photo_mean_abs_rgb": err[0],
        "with_rear_mean_abs_rgb": err[1],
        "rear_weight_in_scalp_atlas": rear_result["scalp_texture_weight"],
        "camera_upper_silhouette_support_median_px": cam["silhouette_support_median_px"],
    }


if __name__ == "__main__":
    data = compare(Path("runtime/validation/hsrd/HSR0040-Body-004"), Path("runtime/qa/rear-hair"))
    Path("benchmarks/rear_hair_metrics.json").write_text(json.dumps(data, indent=2) + "\n")
    print(data)
