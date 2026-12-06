"""Measure alar surface changes and test aperture location against withheld frontal shadow samples."""

import json
from pathlib import Path

import numpy as np

from geometry.nostrils import (
    SIDES,
    chart,
    fit_opening,
    photo_opening,
    sample_patch,
    shape_vestibules,
    split_near_openings,
)
from geometry.quality import inspect
from geometry.surface import template
from preprocessing import analyze
from reconstruction.fast import fit_face
from texture.atlas import sample_atlas


def evaluate(folder):
    observations = [analyze(folder / f"{slot}.jpg", slot) for slot in ("front", "right45", "left45")]
    slots = [o.slot for o in observations]
    v0, faces, uv = template()
    v, cameras, _ = fit_face(observations, v0, faces, lambda *args: None)
    atlas, _, _, arrays = sample_atlas(v, faces, uv, observations, cameras, 1024, lambda *args: None)
    original_texture = atlas.copy()
    smooth, _, _ = split_near_openings(v, faces, uv)
    detailed, dense_faces, dense_uv, confidence, manifest = shape_vestibules(
        v, faces, uv, atlas, arrays, slots
    )
    display_uv = chart(dense_uv)
    result = {
        "person": folder.name,
        "sides": {},
        "surface_intersections": inspect(detailed, dense_faces, dense_uv)["self_intersecting_pairs"],
    }
    for side in SIDES:
        patch = sample_patch(side)
        # No frontal intensities are used when estimating the candidate footprint.
        # Both versions share the mandatory three-view landmark-and-camera fit.
        prior = fit_opening(side, [], [])
        candidate = fit_opening(side, arrays[1:], slots[1:])
        witness = photo_opening(arrays[0], patch)
        fitted = fit_opening(side, arrays, slots)
        full = manifest[side]
        core = np.linalg.norm((display_uv - fitted.center) @ fitted.axes / fitted.radii, axis=1) < 0.45
        features = {
            "opening_sources": full["views"],
            "depth_method": full["depth_source"],
            "estimated_inward_depth_mm": round(full["recess_from_base_model_mm"], 3),
            "estimated_rim_height_mm": round(full["rim_from_base_model_mm"], 3),
            "aperture_vertices": full["cavity_vertices"],
            "median_mesh_change_at_core_mm": round(
                float(np.median(np.linalg.norm(detailed[core] - smooth[core], axis=1))), 3
            ),
            "core_confidence_cap": round(float(confidence[core].max()), 2),
        }
        mask = np.linalg.norm((patch[0] - fitted.center) @ fitted.axes / fitted.radii, axis=-1) < 0.5
        xy = patch[0][mask].astype(int)
        before = original_texture[xy[:, 1], xy[:, 0]].mean(1)
        after = atlas[xy[:, 1], xy[:, 0]].mean(1)
        features["core_mean_rgb_level_before_after"] = [
            round(float(a.mean()), 2) for a in [before, after]
        ]
        if witness is not None and candidate.views:
            xy_src = np.einsum("hwij,hwi->hwj", arrays[0]["xy"][patch[1]], patch[2])

            def image_xy(center):
                offset = np.rint(center - patch[0][0, 0]).astype(int)
                return xy_src[offset[1], offset[0]]

            target = image_xy(witness[0])
            features["withheld_frontal_shadow_center_error_px"] = {
                "anatomical_seed": round(float(np.linalg.norm(image_xy(prior.center) - target)), 3),
                "other_views_fit": round(float(np.linalg.norm(image_xy(candidate.center) - target)), 3),
                "other_views_used": candidate.views,
            }
        result["sides"][side] = features
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    rows = [evaluate(root / "runtime" / "london" / p) for p in ("001", "083", "173")]
    data = {
        "protocol": "Three real London adults. Compare output vertices to the exact same tessellated, unopened alar surface. Depth is a prior. In the separate photographic check, leave frontal RGB out of aperture fitting and compare estimated center to the intensity-derived shadow center in that frontal image; the shared baseline shape and cameras still use three-view landmarks. Distances are projected pixels. No independent anatomical lumen scan or depth labels.",
        "rows": rows,
    }
    print(json.dumps(data, indent=2))
    (root / "benchmarks" / "nostril_revision_metrics.json").write_text(json.dumps(data, indent=2) + "\n")
