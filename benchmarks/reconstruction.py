"""Repeat the local, consented multi-view test and retain only aggregate numeric results."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from preprocessing import analyze
from reconstruction import run
from geometry.quality import inspect
from .source_render import render_source


def benchmark(folder, out, engine="fast", resolution=1024):
    t = perf_counter()
    obs = [analyze(folder / (slot + ".jpg"), slot) for slot in ["front", "right45", "left45"]]
    inference = perf_counter() - t
    out.mkdir(parents=True, exist_ok=True)
    result = run(obs, out, engine, resolution)
    elapsed = perf_counter() - t
    mesh = np.load(out / "model.npz")
    facial = result["geometry_counts"]["face_vertices"]
    face_tri = mesh["faces"][np.max(mesh["faces"], axis=1) < facial]
    atlas = np.array(Image.open(out / "texture.png"))
    comparisons = []
    for i, cam in enumerate(result["cameras"]):
        render, visible = render_source(mesh["vertices"], face_tri, mesh["uv"], atlas, cam)
        x, y, w, h = cv2.boundingRect(visible.astype(np.uint8))
        matched = np.full_like(render, 35)
        matched[visible] = render[visible]
        left = obs[i].rgb[y : y + h, x : x + w]
        right = matched[y : y + h, x : x + w]
        Image.fromarray(np.hstack([left, right])).save(out / ("comparison_" + cam["slot"] + ".jpg"))
        intensity_mae = np.abs(render.astype(np.float32) - obs[i].rgb.astype(np.float32)).mean(axis=2)
        comparisons.append(
            {
                "slot": cam["slot"],
                "visible_face_pixels": int(visible.sum()),
                "median_rgb_abs_difference_0_to_255": float(np.median(intensity_mae[visible])),
            }
        )
    geometry = inspect(mesh["vertices"], mesh["faces"], mesh["uv"])
    (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return {
        "subject": folder.name,
        "engine": engine,
        "texture": resolution,
        "timings_s": result["timings"],
        "preprocessing_s": inference,
        "input_to_texture_s": elapsed,
        "quality": geometry,
        "reprojection": result["metrics"],
        "source_render": comparisons,
        "contribution_fractions": [c["texture_contribution_fraction"] for c in result["cameras"]],
        "dense_refinement": result["dense_refinement"],
        "scalp": result["scalp"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="one subdirectory per participant with front/right45/left45.jpg"
    )
    parser.add_argument("output", type=Path, help="private output directory for images and meshes")
    parser.add_argument("--engine", choices=["fast", "detail", "hybrid"], default="fast")
    parser.add_argument("--texture", type=int, choices=[1024, 2048], default=1024)
    parser.add_argument("--metrics", type=Path, required=True, help="aggregate, photo-free JSON output")
    args = parser.parse_args()
    stats = [
        benchmark(p, args.output / p.name, args.engine, args.texture)
        for p in sorted(args.input.iterdir())
        if p.is_dir()
    ]
    args.metrics.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
