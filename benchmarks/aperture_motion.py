"""Compare material rim spans, centroid and columella on the same neutral head in v4/v5."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from anatomy import anchors, frame
from geometry.nostrils import ring_samples
from benchmarks.deformation_sweep import evaluate
from deformation import deform, detail_driver, fields, safe_fraction


def measure(folder, safety=True):
    meta = json.loads((folder / "manifest.json").read_text())
    edits_path = folder / "labels.json"
    edits = json.loads(edits_path.read_text()) if edits_path.exists() else {}
    with np.load(folder / "model.npz", allow_pickle=False) as mesh:
        v, f, uv = (mesh[k] for k in ("vertices", "faces", "uv"))
        driver = detail_driver(mesh)
    marks = anchors(edits.get("landmarks"), len(v))
    face = f[f.max(axis=1) < meta["geometry_counts"]["face_vertices"]]
    xyz = np.array(frame(v)[:3])
    rings = {}
    for side, opening in meta["nostrils"].items():
        ids, bary = ring_samples(uv, face, opening)
        rest = np.einsum("ij,ijk->ik", bary, v[ids])
        _, _, axes = np.linalg.svd(rest - rest.mean(axis=0), full_matrices=False)
        axes[0] *= np.sign(axes[0] @ xyz[2])
        rings[side] = ids, bary, axes, rest
    result = {}
    poses = {
        **{f"projection_{a}": {"projection": a} for a in (-4, -2, 2, 4)},
        **{f"hump_{a}": {"hump": a} for a in (-4, -2, 1, 2)},
        "project_raise_rotate": {"projection": 3, "hump": 2, "rotation": 10, "flare": 1},
        "retract_lower_rotate": {"projection": -3, "hump": -2, "rotation": -10, "flare": -1},
    }
    for version in (4, 5):
        tools = fields(
            v, f, marks, edits.get("radii"), edits.get("ridge"), edits.get("brushes"), driver,
            version=version, uv=uv, nostrils=meta["nostrils"],
        )
        run = {}
        for name, params in poses.items():
            target = deform(v, tools, params)
            factor = safe_fraction(v, target, f)
            d = factor * (target - v)
            metrics = {}
            for side, (ids, bary, axes, rest) in rings.items():
                change = np.einsum("ij,ijk->ik", bary, d[ids])
                before = np.ptp(rest @ axes[:2].T, axis=0)
                after = np.ptp((rest + change) @ axes[:2].T, axis=0)
                front, back = np.argmax(rest @ axes[0]), np.argmin(rest @ axes[0])
                metrics[side] = {
                    "span_delta_long_short_model_mm": (after - before).round(4).tolist(),
                    "span_change_long_short_percent": (100 * (after / before - 1)).round(3).tolist(),
                    "advance_anterior_posterior_model_mm": (change[[front, back]] @ xyz[2]).round(4).tolist(),
                }
            metrics["columella_travel_model_mm"] = round(float(np.linalg.norm(d[marks["columella"]])), 4)
            metrics["guard_fraction"] = round(float(factor), 6)
            run[name] = metrics
        result[f"v{version}"] = run
    if safety:
        keys = ("hump", "projection", "rotation", "columella", "flare")
        mixes = {f"combined_{i}": dict(zip(keys, values)) for i, values in enumerate(
            product((-4, 2), (-4, 4), (-15, 15), (-3, 3), (-2, 2))
        )}
        sweep = evaluate(folder, tools=tools, extra_cases=mixes)
        result["v5_endpoint_and_random_safety"] = {k: sweep[k] for k in (
            "cases", "maximum_intersections", "maximum_flips", "cases_limited_by_geometry_guard", "failures"
        )}
    return result


def report(cases):
    sweeps = [case["v5_endpoint_and_random_safety"] for case in cases.values()]
    return {
        "method": (
            "72 UV ring samples per opening, barycentrically tracked on the final facial surface. "
            "Long and short spans are support widths along fixed neutral 3D principal axes. "
            "Advance is signed along the person's anterior axis at the same two neutral ring poles. "
            "Safety tests 24 single extrema, all-min/max, 24 seeded mixed extrema and all 32 "
            "hump/projection/rotation/columella/flare endpoint combinations after the editor guard. "
            "All distances and gains describe the constructed model."
        ),
        "summary": {
            "models": len(sweeps),
            "checked_poses": sum(s["cases"] for s in sweeps),
            "limited_by_guard": sum(s["cases_limited_by_geometry_guard"] for s in sweeps),
            "maximum_intersections": max(s["maximum_intersections"] for s in sweeps),
            "maximum_flips": max(s["maximum_flips"] for s in sweeps),
            "failed_poses": sum(len(s["failures"]) for s in sweeps),
        },
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", nargs=2, metavar=("SUBJECT", "MODEL_DIR"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = report({name: measure(Path(directory)) for name, directory in args.case})
    args.output.write_text(json.dumps(result, indent=2) + "\n")
