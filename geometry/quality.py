"""Geometry diagnostics on welded geometry; use in benchmark/test runs."""

from collections import Counter

import numpy as np
from scipy.spatial import cKDTree


def _crosses(left, right, tol=1e-8):
    # Möller–Trumbore segment tests, including the interior of triangle edges.
    a, b, c = right.transpose(1, 0, 2)
    e1, e2 = b - a, c - a
    hit = np.zeros(len(left), dtype=bool)
    for k in range(3):
        p, q = left[:, k], left[:, (k + 1) % 3]
        d = q - p
        h = np.cross(d, e2)
        det = (e1 * h).sum(axis=1)
        valid = abs(det) > tol
        inv = np.divide(1, det, out=np.zeros_like(det), where=valid)
        off = p - a
        u = inv * (off * h).sum(axis=1)
        kcross = np.cross(off, e1)
        v = inv * (d * kcross).sum(axis=1)
        t = inv * (e2 * kcross).sum(axis=1)
        hit |= valid & (u >= -tol) & (v >= -tol) & (u + v <= 1 + tol) & (t >= -tol) & (t <= 1 + tol)
    return hit


def _coplanar(a, b):
    # Project coplanar pairs onto their best-conditioned plane. SAT handles both
    # edge crossings and a triangle fully contained inside another.
    n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    cop = abs(np.einsum("ni,nji->nj", n, b - a[:, :1])).max(axis=1) < 1e-7 * np.linalg.norm(n, axis=1)
    result = np.zeros(len(a), bool)
    axis = np.argmax(abs(n), axis=1)
    for i in range(3):
        group = cop & (axis == i)
        if not group.any():
            continue
        coords = [j for j in range(3) if j != i]
        p, q = a[group][:, :, coords], b[group][:, :, coords]
        overlap = np.ones(len(p), bool)
        for tri in (p, q):
            for k in range(3):
                edge = tri[:, (k + 1) % 3] - tri[:, k]
                perp = np.stack([-edge[:, 1], edge[:, 0]], axis=1)
                p1, p2 = np.einsum("ni,nji->nj", perp, p), np.einsum("ni,nji->nj", perp, q)
                overlap &= (p1.max(1) >= p2.min(1) - 1e-8) & (p2.max(1) >= p1.min(1) - 1e-8)
        result[group] = overlap
    return result


def intersections(vertices, faces):
    tri = vertices[faces]
    centers = tri.mean(axis=1)
    radius = np.linalg.norm(tri - centers[:, None], axis=2).max(axis=1)
    tree = cKDTree(centers)
    # Bin by face radius to keep comparatively large posterior triangles out of
    # the face-versus-face candidate expansion.
    order = np.argsort(radius)
    result = []
    low, high = tri.min(1), tri.max(1)
    eps = 1.0e-7
    for ids in np.array_split(order, 12):
        if not len(ids):
            continue
        candidates = tree.query_ball_point(centers[ids], radius[ids] + radius.max() + eps)
        aa = np.repeat(ids, [len(row) for row in candidates])
        bb = np.concatenate(candidates).astype(int)
        keep = (
            (aa < bb)
            & np.all(low[aa] <= high[bb] + eps, axis=1)
            & np.all(low[bb] <= high[aa] + eps, axis=1)
        )
        aa, bb = aa[keep], bb[keep]
        if not len(aa):
            continue
        separate = ~(faces[aa, :, None] == faces[bb, None, :]).any(axis=(1, 2))
        aa, bb = aa[separate], bb[separate]
        if not len(aa):
            continue
        a, b = tri[aa], tri[bb]
        crossing = _crosses(a, b) | _crosses(b, a) | _coplanar(a, b)
        result.extend(zip(aa[crossing].tolist(), bb[crossing].tolist()))
    return result


def inspect(vertices, faces, uv, self_intersections=True):
    vertices, faces = np.asarray(vertices, dtype=float), np.asarray(faces, dtype=int)
    if not np.isfinite(vertices).all() or np.min(faces) < 0 or np.max(faces) >= len(vertices):
        raise ValueError("Sonlu olmayan verteks veya sınır dışı indeks.")
    unique, remap = np.unique(vertices.round(5), axis=0, return_inverse=True)
    welded = remap[faces]
    directed = welded[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    dcounts = Counter(map(tuple, directed))
    _, counts = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
    tri = unique[welded]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    report = dict(
        boundary_edges=int(np.sum(counts == 1)),
        nonmanifold_edges=int(np.sum(counts > 2)),
        degenerate_triangles=int(np.sum(np.linalg.norm(n, axis=1) < 1e-8)),
        inconsistent_winding_edges=sum(i > 1 for i in dcounts.values()),
        signed_volume_mm3=float(np.einsum("ij,ij->", tri[:, 0], n) / 6),
        valid_uv=bool(np.isfinite(uv).all() and np.min(uv) >= 0 and np.max(uv) <= 1),
    )
    if self_intersections:
        pairs = intersections(unique, welded)
        report.update(self_intersecting_pairs=len(pairs), first_intersections=pairs[:8])
    return report


def collision_safe(base, candidate, faces):
    """Restore the sparse surface locally wherever a proposed refinement crosses itself."""
    candidate = candidate.copy()
    for _ in range(4):
        pairs = intersections(candidate, faces)
        if not pairs:
            return candidate
        touching = np.unique(faces[np.asarray(pairs).ravel()])
        neighborhood = faces[np.isin(faces, touching).any(axis=1)]
        restore = np.unique(neighborhood)
        candidate[restore] = base[restore]
    return base.copy()
