"""Compare three real HSRD photographs with their independently supplied scan surface.

Run from the repository root: .venv/bin/python -m benchmarks.scan_reference
"""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from trimesh.triangles import closest_point

from preprocessing import analyze
from preprocessing.vision import _analyze_rgb
from reconstruction import run
from geometry.surface import normals, template
from texture.atlas import raster_fragments

ROOT = Path(__file__).resolve().parents[1]
POSE = "HSR0040-Body-004"
DATA = ROOT / "runtime/validation/hsrd" / POSE
SLOTS = {"front": "A05", "right45": "F06", "left45": "B04"}
# Stable eye corners, brows, lips and chin register the independent surfaces.
# All nasal vertices are held out for evaluation.
ANCHORS = [10, 152, 33, 133, 362, 263, 70, 300, 61, 291, 199, 9, 105, 334, 107, 336, 13, 14]
NOSE = [
    1,
    2,
    4,
    5,
    6,
    19,
    45,
    48,
    49,
    60,
    64,
    94,
    97,
    98,
    115,
    168,
    195,
    197,
    220,
    275,
    278,
    279,
    290,
    294,
    326,
    327,
    344,
    440,
]


def read_scan(path):
    xyz, colors, faces = [], [], []
    with path.open() as stream:
        for line in stream:
            if line.startswith("v "):
                vertex = list(map(float, line.split()[1:]))
                xyz.append(vertex[:3])
                colors.append(vertex[3:6])
            elif line.startswith("f "):
                faces.append([int(v.split("/")[0]) - 1 for v in line.split()[1:4]])
    return np.array(xyz) * 1000, np.array(colors) * 255, np.array(faces)


def render_front(vertices, faces, center_x, top, colors=None):
    h, w = 560, 512
    xy = np.column_stack(
        [w / 2 - (vertices[:, 0] - center_x) * 1.85, h / 2 - (vertices[:, 2] - (top - 130)) * 1.85]
    )
    depth = np.full((h, w), -np.inf)
    world = np.full((h, w, 3), np.nan)
    image = np.full((h, w, 3), 115, dtype=np.uint8)
    for tri in faces:
        fragment = raster_fragments(xy[tri], (h, w))
        if fragment is None:
            continue
        box, q, r, valid = fragment
        bary = np.stack([1 - q - r, q, r], axis=-1)
        z = bary @ vertices[tri, 1]
        keep = valid & (z > depth[box])
        depth[box][keep] = z[keep]
        world[box][keep] = bary[keep] @ vertices[tri]
        if colors is not None:
            image[box][keep] = np.clip(bary[keep] @ colors[tri], 0, 255)
    return image, world


def reference_surface(vertices, colors, faces):
    """Reference scan's published +Y front. Rasterize measured vertex colors with z-buffer."""
    top = vertices[:, 2].max()
    center_x = vertices[vertices[:, 2] > top - 160, 0].mean()
    face_tris = faces[vertices[faces, 2].min(axis=1) > top - 285]
    image, world = render_front(vertices, face_tris, center_x, top, colors)
    h, w = image.shape[:2]
    observation = _analyze_rgb(image, "front")
    if not observation.ok:
        raise ValueError(f"Tarama referans noktaları bulunamadı: {observation.errors}")
    ij = np.rint(observation.landmarks[ANCHORS, :2] * [w, h]).astype(int)
    anchors = world[ij[:, 1], ij[:, 0]]
    if not np.isfinite(anchors).all():
        raise ValueError("Tarama üzerindeki bazı hizalama noktaları görünmüyor.")
    hull = cv2.convexHull(np.rint(observation.landmarks[:468, :2] * [w, h]).astype(np.int32))
    region = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(region, hull, 1)
    region = cv2.erode(region, np.ones((7, 7), np.uint8)).astype(bool)
    return dict(
        anchors=anchors,
        triangles=vertices[face_tris],
        world=world,
        region=region,
        center_x=center_x,
        top=top,
    )


def reference_topography(vertices, colors, faces):
    surface = reference_surface(vertices, colors, faces)
    return surface["anchors"], surface["triangles"]


def similarity(points, anchors):
    source = points[ANCHORS]
    a, b = source - source.mean(axis=0), anchors - anchors.mean(axis=0)
    u, _, vh = np.linalg.svd(a.T @ b)
    parity = np.diag([1, 1, np.sign(np.linalg.det(u @ vh))])
    rotation = u @ parity @ vh
    scale = np.sum((a @ rotation) * b) / np.sum(a**2)
    return scale * (points - source.mean(axis=0)) @ rotation + anchors.mean(axis=0), float(scale)


def distances(points, reference):
    anchors, triangles = reference["anchors"], reference["triangles"]
    aligned, scale = similarity(points, anchors)
    faces = template()[1]
    predicted_normals = normals(aligned, faces)
    scan_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    scan_normals /= np.maximum(1e-12, np.linalg.norm(scan_normals, axis=1)[:, None])
    errors, matched_triangles = [], []
    for point in aligned:
        near = closest_point(triangles, np.broadcast_to(point, (len(triangles), 3)))
        dist = np.linalg.norm(near - point, axis=1)
        matched = int(np.argmin(dist))
        errors.append(dist[matched])
        matched_triangles.append(matched)
    errors = np.array(errors)
    cosine = abs(np.sum(predicted_normals * scan_normals[matched_triangles], axis=1))
    _, predicted = render_front(aligned, faces, reference["center_x"], reference["top"])
    # Regular visible front-view grid, 3-pixel pitch, common support of both surfaces.
    ref_xyz = reference["world"][::3, ::3]
    fit_xyz = predicted[::3, ::3]
    support = reference["region"][::3, ::3] & np.isfinite(ref_xyz).all(axis=2)
    shared = support & np.isfinite(fit_xyz).all(axis=2)
    a, b = ref_xyz[shared], fit_xyz[shared]
    chamfer = (cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean()) / 2

    def stats(data):
        return {
            "count": len(data),
            "median_mm": round(float(np.median(data)), 3),
            "p95_mm": round(float(np.percentile(data, 95)), 3),
            "mean_mm": round(float(data.mean()), 3),
        }

    return {
        "visible_face_chamfer_mean_mm": round(float(chamfer), 3),
        "visible_face_sample_count": int(shared.sum()),
        "visible_face_shared_fraction": round(float(shared.sum() / support.sum()), 4),
        "mean_unsigned_normal_cosine": round(float(cosine.mean()), 4),
        "face_vertex_to_scan": stats(errors),
        "nose_vertex_to_scan": stats(errors[NOSE]),
        "alignment_scale": round(scale, 5),
        "anchor_rms_mm": round(
            float(np.sqrt(np.mean(np.sum((aligned[ANCHORS] - anchors) ** 2, axis=1)))), 3
        ),
    }


def main():
    observations = [analyze(DATA / f"{camera}.jpg", slot) for slot, camera in SLOTS.items()]
    output_dir = DATA / "fit"
    result = run(observations, output_dir, "fast", 1024)
    vertices = np.load(output_dir / "model.npz")["vertices"][:468]
    scan, colors, faces = read_scan(DATA / "LOD1.obj")
    reference = reference_surface(scan, colors, faces)
    report = {
        "dataset": "Digital Reality Lab HSRD-100 / CC BY 4.0",
        "pose": POSE,
        "cameras": SLOTS,
        "engine": result["engine"],
        "scan_faces": len(faces),
        "reconstruction": distances(vertices, reference),
        "unaltered_template": distances(template()[0], reference),
        "protocol": "One-sided distance to LOD1 scan triangles after independent 7-DOF similarity alignment on 18 non-nasal scan-render landmarks. Approximate scan-scale millimetres; no physical scale accuracy claim. Chamfer: symmetric mean of unsquared distances on a shared 3px frontal grid. Normal consistency: mean absolute normal dot at 468 closest triangles. One adult, one static rig.",
    }
    target = ROOT / "benchmarks/hsrd_scan_metrics.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(target.relative_to(ROOT))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
