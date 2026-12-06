"""A paired comparison of photo-refined facial points and the unrefined triangle subdivisions."""

import json

import numpy as np
from scipy.spatial import cKDTree
from trimesh.triangles import closest_point

from benchmarks.scan_reference import (
    ANCHORS,
    DATA,
    NOSE,
    POSE,
    ROOT,
    SLOTS,
    read_scan,
    reference_topography,
    similarity,
)
from preprocessing import analyze
from reconstruction import run
from geometry.surface import subdivide, template


def point_distances(points, triangles):
    centers = triangles.mean(axis=1)
    tree = cKDTree(centers)
    radius = np.linalg.norm(triangles - centers[:, None], axis=2).max()
    errors = []
    for i in range(0, len(points), 128):
        sample = points[i : i + 128]
        # Any triangle closer than the nearest centroid must have its own
        # centroid within nearest_centroid_distance + its bounding sphere radius.
        bound, _ = tree.query(sample)
        lists = tree.query_ball_point(sample, bound + radius + 1.0e-6)
        ids = np.concatenate(lists)
        lengths = np.array([len(row) for row in lists])
        p = np.repeat(sample, lengths, axis=0)
        delta = np.linalg.norm(closest_point(triangles[ids], p) - p, axis=1)
        errors.extend(np.minimum.reduceat(delta, np.r_[0, np.cumsum(lengths[:-1])]).tolist())
    return np.asarray(errors)


def stats(distance, nasal):
    def summarize(data):
        return {
            "n": len(data),
            "median_mm": round(float(np.median(data)), 4),
            "p95_mm": round(float(np.percentile(data, 95)), 4),
            "mean_mm": round(float(data.mean()), 4),
        }

    return {"all_face": summarize(distance), "nasal": summarize(distance[nasal])}


def main():
    obs = [analyze(DATA / (camera + ".jpg"), slot) for slot, camera in SLOTS.items()]
    report = run(obs, DATA / "dense_fit", "detail")
    full = np.load(DATA / "dense_fit" / "model.npz")["vertices"][
        : report["geometry_counts"]["face_vertices"]
    ]
    _, f, uv = template()
    base = full[:468].copy()
    weights = np.isin(np.arange(468), NOSE).astype(float)
    for _ in range(2):
        base, f, uv, pairs = subdivide(base, f, uv)
        weights = np.r_[weights, weights[pairs].mean(1)]
    scan, colors, faces = read_scan(DATA / "LOD1.obj")
    anchors, triangles = reference_topography(scan, colors, faces)
    nasal = weights >= 0.5
    d0 = point_distances(similarity(base, anchors)[0], triangles)
    # Compare corresponding regular subdivision vertices; local alar tessellation
    # appends new points with no corresponding entry in the original density mask.
    d1 = point_distances(similarity(full[: len(base)], anchors)[0], triangles)
    assert np.array_equal(base[ANCHORS], full[ANCHORS])
    result = {
        "dataset": POSE,
        "cameras": SLOTS,
        "engine": "detail",
        "fast_interpolated": stats(d0, nasal),
        "photo_refined": stats(d1, nasal),
        "actual_displacement": report["dense_refinement"],
        "protocol": "Same image-conditioned sparse fit and same independently estimated 7-DOF registration "
        "for both surfaces. Both surfaces share the same "
        "18 non-nasal anchors. Nasal mask interpolates the 28 predefined sparse nasal landmarks "
        "at 0.5 threshold. Includes interpolated vertices. One-sided closest scan surface; "
        "single person, no clinical or generalization claim.",
    }
    (ROOT / "benchmarks/hsrd_dense_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
