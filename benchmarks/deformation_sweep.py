"""Check numerical extrema on already reconstructed, privately stored head meshes."""

import argparse
import json
from pathlib import Path

import numpy as np

from anatomy import LANDMARKS
from deformation import fields, deform, detail_driver, safe_fraction
from geometry.quality import inspect, intersections


def evaluate(folder, random_cases=24, *, tools=None, extra_cases=None):
    mesh = np.load(folder / "model.npz")
    v, f, uv = (mesh[k] for k in ("vertices", "faces", "uv"))
    rest = inspect(v, f, uv)
    driver = detail_driver(mesh)
    if tools is None:
        manifest = folder / "manifest.json"
        nostrils = json.loads(manifest.read_text()).get("nostrils") if manifest.is_file() else None
        tools = fields(v, f, LANDMARKS, driver=driver, uv=uv, nostrils=nostrils)
    limited = 0
    cases = {q: {t["id"]: t[q] for t in tools} for q in ["min", "max"]}
    rng = np.random.default_rng(20261205)
    for i in range(random_cases):
        cases[f"mixed_{i}"] = {t["id"]: float(rng.choice([t["min"], t["max"]])) for t in tools}
    for t in tools:
        for q in ["min", "max"]:
            cases[t["id"] + "_" + q] = {t["id"]: t[q]}
    cases.update(extra_cases or {})
    base = v[f]
    normals = np.cross(base[:, 1] - base[:, 0], base[:, 2] - base[:, 0])
    bad, maximum, maxpairs, maxflipped = [], 0.0, 0, 0
    for key, params in cases.items():
        target = deform(v, tools, params)
        factor = safe_fraction(v, target, f) if driver is not None else 1.0
        if factor < 1:
            target = v + (target - v) * factor
            limited += 1
        disp = np.linalg.norm(target - v, axis=1)
        affected = (disp[f] > 1e-8).any(axis=1)
        if not affected.any():
            continue
        tri = target[f]
        current = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        flipped = int(((normals * current).sum(1) <= 0).sum())
        # Every new crossing touches a moving triangle. Candidate submesh contains
        # every face whose AABB overlaps the complete moved region's AABB.
        moving = tri[affected].reshape(-1, 3)
        low, high = moving.min(0), moving.max(0)
        subset = np.all(tri.min(1) <= high, axis=1) & np.all(tri.max(1) >= low, axis=1)
        pairs = intersections(target, f[subset])
        maximum = max(maximum, float(disp.max()))
        maxpairs, maxflipped = max(maxpairs, len(pairs)), max(maxflipped, flipped)
        if pairs or flipped:
            bad.append({"case": key, "intersections": len(pairs), "flips": flipped})
    return dict(
        subject=folder.name,
        vertices=len(v),
        triangles=len(f),
        cases=len(cases),
        original=rest,
        failures=bad,
        cases_limited_by_geometry_guard=limited,
        maximum_intersections=maxpairs,
        maximum_flips=maxflipped,
        max_displacement_mm=maximum,
        random_seed=20261205,
        random_mixed_extremes=random_cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--metrics", type=Path, required=True)
    args = parser.parse_args()
    report = [evaluate(p) for p in sorted(args.folder.iterdir()) if (p / "model.npz").exists()]
    args.metrics.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
