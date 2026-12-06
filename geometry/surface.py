"""Fixed facial topology, its open boundary, and an explicitly estimated cranium."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse

SCALP_UV_CENTER = np.array([0.884, 0.5])
SCALP_UV_RADII = np.array([0.109, 0.476])

CANONICAL = Path(__file__).resolve().parents[1] / "weights" / "canonical_face_model.obj"


@lru_cache(maxsize=1)
def template():
    vertices, atlas, faces, tex_faces = [], [], [], []
    for line in CANONICAL.read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v":
            vertices.append([float(x) * 10 for x in fields[1:4]])  # canonical cm -> mm
        elif fields[0] == "vt":
            atlas.append([float(x) for x in fields[1:3]])
        elif fields[0] == "f":
            pairs = [list(map(int, pair.split("/")[:2])) for pair in fields[1:]]
            faces.append([v - 1 for v, _ in pairs])
            tex_faces.append([t - 1 for _, t in pairs])
    vertices, faces = np.array(vertices), np.array(faces, dtype=np.int32)
    uv = np.zeros((len(vertices), 2))
    uv[faces] = np.asarray(atlas)[tex_faces]
    if len(vertices) != 468 or len(faces) != 898:
        raise ValueError("Beklenmeyen MediaPipe topolojisi.")
    # The right-hand square is reserved for the unmeasured cranium.
    uv[:, 0] = 0.01 + 0.76 * uv[:, 0]
    uv[:, 1] = 0.015 + 0.97 * uv[:, 1]
    return vertices, faces, uv


def edges(faces):
    return np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)


def normals(vertices, faces):
    tri = vertices[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = np.zeros_like(vertices, dtype=float)
    for column in faces.T:
        np.add.at(vn, column, n)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def uv_seam_pairs(vertices, uv):
    """Find coincident copies across the face and cranium UV charts, including old meshes."""
    order = np.lexsort(vertices.T)
    a, b = order[:-1], order[1:]
    scalp = uv[:, 0] >= SCALP_UV_CENTER[0] - SCALP_UV_RADII[0] - 1e-6
    shared = (vertices[a] == vertices[b]).all(axis=1) & (scalp[a] != scalp[b])
    return np.column_stack([a[shared], b[shared]])


def shading_normals(vertices, faces, uv):
    """Join the two UV charts for lighting while retaining both texture coordinates."""
    n = normals(vertices, faces)
    a, b = uv_seam_pairs(vertices, uv).T
    combined = n[a] + n[b]
    length = np.linalg.norm(combined, axis=1)
    valid = length > 1e-8
    n[a[valid]] = n[b[valid]] = combined[valid] / length[valid, None]
    return n


def boundary(faces):
    pairs = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, ix, counts = np.unique(np.sort(pairs, axis=1), axis=0, return_index=True, return_counts=True)
    outer = pairs[ix[counts == 1]]
    links = dict(outer)
    ordered = [int(outer[0, 0])]
    while links[ordered[-1]] != ordered[0]:
        ordered.append(int(links[ordered[-1]]))
        if len(ordered) > len(outer):
            raise ValueError("Kafa sınırı tek kapalı çevrim olmalı.")
    if len(ordered) != len(outer):
        raise ValueError("Yüz ağında beklenmeyen açıklık.")
    return np.asarray(ordered)


def laplacian(vertices, faces):
    i, j = edges(faces).T
    w = 1 / np.maximum(np.linalg.norm(vertices[i] - vertices[j], axis=1), 1)
    adj = sparse.csr_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(len(vertices),) * 2)
    return sparse.eye(len(vertices)) - sparse.diags(1 / np.asarray(adj.sum(axis=1)).ravel()) @ adj


def subdivide(vertices, faces, uv):
    pairs, inv = np.unique(
        np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0, return_inverse=True
    )
    a, b, c = faces.T
    ab, bc, ca = (inv.reshape(-1, 3) + len(vertices)).T
    refined = np.stack(([a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]), axis=1)
    return (
        np.vstack([vertices, vertices[pairs].mean(axis=1)]),
        refined.transpose(2, 1, 0).reshape(-1, 3),
        np.vstack([uv, uv[pairs].mean(axis=1)]),
        pairs,
    )


def constrain_step(base, target, faces):
    """Backtrack displacements around folded and nearly collapsed triangles."""
    old = base[faces]
    base_norm = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
    length2 = (base_norm**2).sum(axis=1)
    gain = np.ones(len(base))
    for _ in range(24):
        result = base + (target - base) * gain[:, None]
        tri = result[faces]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        bad = (n * base_norm).sum(axis=1) < 0.12 * length2
        if not bad.any():
            return result
        gain[np.unique(faces[bad])] *= 0.68
    return base.copy()


def _skull(vertices):
    """Anatomical head envelope from facial landmarks: centre, semi-axes, radius function.

    Proportions are adult anthropometric means scaled by the outer-canthal width:
    head length ~2.1x, breadth ~1.68x, vertex ~1.3x above the eyes, widest above
    the ears, and the occiput tucking in to the nape near mouth level.
    """
    eye = (vertices[33] + vertices[263]) / 2
    e = float(np.clip(np.linalg.norm(vertices[33] - vertices[263]), 40.0, 200.0))
    front = max(vertices[168, 2], vertices[9, 2])
    centre = np.array([eye[0], eye[1] + 0.12 * e, front - 1.02 * e])
    chin = vertices[152, 1]
    axes = {
        "front": 1.02 * e,
        "back": 1.0 * e,
        "side": 0.93 * e,
        "up": max(1.1 * e, vertices[10, 1] - centre[1] + 0.2 * e),
        "down_front": max(0.9 * e, centre[1] - chin - 0.05 * e),
        "down_back": 1.12 * e,
    }

    def radius(d):
        d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
        x, y, z = d[..., 0], d[..., 1], d[..., 2]
        lower = np.clip(-y, 0, 1)
        # Widest at the parietal level; the jaw and nape are narrower than the skull.
        side = axes["side"] * (1 - 0.14 * lower**1.5)
        depth = np.where(z > 0, axes["front"], axes["back"])
        blend = np.clip((z + 0.45) / 0.9, 0, 1)
        blend = blend * blend * (3 - 2 * blend)
        down = axes["down_back"] + (axes["down_front"] - axes["down_back"]) * blend
        vertical = np.where(y > 0, axes["up"], down)
        p = 2.4  # flatter parietal sides and occiput than an ellipsoid
        h = (np.abs(x / side) ** p + np.abs(z / depth) ** p) ** (1 / p)
        q = np.where(y > 0, 2.5, 2.1)  # a broad vault, a rounder base
        return (h**q + np.abs(y / vertical) ** q) ** (-1 / q)

    return centre, radius


def _slerp(a, b, t):
    dot = np.clip((a * b).sum(-1, keepdims=True), -1, 1)
    angle = np.arccos(dot)
    s = np.maximum(np.sin(angle), 1e-6)
    return (np.sin((1 - t) * angle) * a + np.sin(t * angle) * b) / s


def complete_cranium(vertices, faces, uv, confidence):
    """Close the facial oval with an anatomical head prior and a separate UV island.

    Each border vertex starts a meridian that sweeps around the head to the
    occipital pole; the meridians lie on a landmark-scaled skull envelope and
    blend smoothly from the measured facial border.
    """
    ring = boundary(faces)
    border = vertices[ring]
    center = (border.max(axis=0) + border.min(axis=0)) / 2
    span = np.ptp(border, axis=0)
    nx = (border[:, 0] - center[0]) / (span[0] / 2)
    ny = (border[:, 1] - center[1]) / (span[1] / 2)
    xy = np.stack([nx, ny], axis=1)
    xy /= np.maximum(np.linalg.norm(xy, axis=1, keepdims=True), 0.01)
    skull, radius = _skull(vertices)
    start = border - skull
    start_r = np.linalg.norm(start, axis=1)
    start_d = start / start_r[:, None]
    pole_d = np.array([0.0, 0.08, -1.0])
    pole_d /= np.linalg.norm(pole_d)
    rings, atlas, sides = [], [], []
    n = len(ring)
    for k in range(14):
        t = k / 14
        d = _slerp(start_d, pole_d[None], t)
        # Leave the measured border tangentially, then follow the envelope.
        w = np.clip(t / 0.3, 0, 1)
        w = w * w * (3 - 2 * w)
        r = (1 - w) * start_r + w * radius(d)
        rings.append(skull + d * r[:, None] if k else border.copy())
        # Equal radial spacing reserves texels for the first strips at the
        # forehead. A cosine disk compressed that visible hairline into one texel.
        atlas.append(SCALP_UV_CENTER + xy * SCALP_UV_RADII * (1.0 - t))
        if k:
            a = len(vertices) + (k - 1) * n + np.arange(n)
            b = np.roll(a, -1)
            sides.extend([np.stack([b, a, a + n], axis=1), np.stack([b, a + n, b + n], axis=1)])
    pole = len(vertices) + n * len(rings)
    last = pole - n + np.arange(n)
    sides.append(np.stack([np.roll(last, -1), last, np.full(n, pole)], axis=1))
    all_v = np.vstack([vertices, *rings, skull + pole_d * radius(pole_d)])
    all_uv = np.vstack([uv, *atlas, SCALP_UV_CENTER])
    return (
        all_v,
        np.vstack([faces, *sides]),
        all_uv,
        np.r_[confidence, np.zeros(len(all_v) - len(vertices))],
        ring,
    )
