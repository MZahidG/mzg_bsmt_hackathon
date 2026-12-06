"""Give the open eyes depth: an eyeball surface behind the lid margins.

The face mesh spans each eye opening with flat triangles between the 16 lid-margin
landmarks, so the photographed eye reads as painted on a plane. Here those triangles
are replaced by a polar patch. Every new vertex first sits on the old flat surface and
takes its UV from there, so the photographed eye keeps exactly the same mapping; then
it is moved along the opening's normal: tucked a little behind the lid margin (the lid
has thickness) and bulging towards the centre like the sclera and cornea.

The new vertices are appended after the existing ones; no existing index changes.
"""

import numpy as np

# Lid margin, in order around each opening (MediaPipe face mesh indices).
CONTOURS = {
    "right": [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
    "left": [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249],
}
# Polar rings from the lid margin (s = 1) to the centre, and their offset along the
# opening normal in mm for an outer-canthal width of 90 mm: a small step behind the lid
# margin, then the convex eyeball (sagitta of a ~12 mm sphere plus the corneal bulge).
RINGS_S = np.array([0.9, 0.68, 0.44, 0.2])
OFFSET_MM = np.array([-0.55, 0.30, 0.80, 1.02])
CENTRE_MM = 1.08


def _plane(points):
    centre = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centre)
    return centre, vt[0], vt[1], vt[2]


def _locate(p2, tri2):
    """Barycentric coordinates of 2D points in the best containing (or nearest) triangle."""
    a, b, c = tri2[:, 0], tri2[:, 1], tri2[:, 2]
    v0, v1 = b - a, c - a
    det = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    d = p2[:, None, :] - a[None]
    u = (d[..., 0] * v1[None, :, 1] - d[..., 1] * v1[None, :, 0]) / det
    v = (v0[None, :, 0] * d[..., 1] - v0[None, :, 1] * d[..., 0]) / det
    w = 1 - u - v
    worst = np.minimum(np.minimum(u, v), w)  # >= 0 inside
    best = worst.argmax(axis=1)
    i = np.arange(len(p2))
    bary = np.stack([w[i, best], u[i, best], v[i, best]], 1)
    bary = np.clip(bary, 0, None)
    return best, bary / bary.sum(axis=1, keepdims=True)


def add_eyes(vertices, faces, uv, confidence):
    """Replace each flat eye opening with a convex eyeball patch; returns grown arrays."""
    from anatomy import frame

    e = float(np.clip(np.linalg.norm(vertices[33] - vertices[263]), 40.0, 200.0))
    scale = e / 90.0
    forward = frame(vertices)[2]
    info = {}
    keep = np.ones(len(faces), bool)
    new_v, new_uv, new_c, new_f = [], [], [], []
    count = len(vertices)
    for side, ring in CONTOURS.items():
        ring = np.asarray(ring)
        if ring.max() >= len(vertices):
            info[side] = "skipped: no landmarks"
            continue
        centre, ax, ay, normal = _plane(vertices[ring])
        if normal @ forward < 0:
            normal = -normal
        to2 = lambda p: np.c_[(p - centre) @ ax, (p - centre) @ ay]  # noqa: E731
        q2 = to2(vertices[ring])
        inset = np.isin(faces, ring).all(axis=1)
        cand = np.flatnonzero(inset)
        from matplotlib.path import Path

        inside = Path(q2).contains_points(to2(vertices[faces[cand]].mean(axis=1)))
        opening = cand[inside]
        if len(opening) < len(ring) - 4:
            info[side] = "skipped: opening not found"
            continue
        # The removed region must be bounded exactly by the lid margin.
        edges = np.sort(faces[opening][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        uniq, cnt = np.unique(edges, axis=0, return_counts=True)
        boundary = {tuple(x) for x in uniq[cnt == 1]}
        margin = {tuple(sorted((ring[i], ring[(i + 1) % len(ring)]))) for i in range(len(ring))}
        if boundary != margin:
            info[side] = "skipped: opening is not a single lid-bounded patch"
            continue
        old = faces[opening]
        tri2 = to2(vertices[old].reshape(-1, 3)).reshape(-1, 3, 2)
        c2 = q2.mean(axis=0)
        n = len(ring)
        s = np.r_[np.repeat(RINGS_S, n), 0.0]
        k = np.r_[np.tile(np.arange(n), len(RINGS_S)), 0]
        p2 = c2 + s[:, None] * (q2[k] - c2)
        which, bary = _locate(p2, tri2)
        base = np.einsum("ni,nij->nj", bary, vertices[old[which]])
        tex = np.einsum("ni,nij->nj", bary, uv[old[which]])
        conf = np.einsum("ni,ni->n", bary, confidence[old[which]])
        # A narrow (squinting) opening shows only a sliver of the eyeball: less bulge.
        height = np.ptp(q2[:, 1]) if np.ptp(q2[:, 0]) >= np.ptp(q2[:, 1]) else np.ptp(q2[:, 0])
        bulge = scale * float(np.clip(height / (9.0 * scale), 0.35, 1.0))
        offset = np.r_[np.repeat(OFFSET_MM, n), CENTRE_MM] * bulge
        pos = base + offset[:, None] * normal
        # Faces: margin -> ring 0 -> ... -> last ring -> centre fan.
        idx = lambda r, j: count + r * n + (j % n)  # noqa: E731
        hub = count + len(RINGS_S) * n
        tris = []
        for j in range(n):
            tris += [(ring[j], ring[(j + 1) % n], idx(0, j)), (ring[(j + 1) % n], idx(0, j + 1), idx(0, j))]
            for r in range(len(RINGS_S) - 1):
                tris += [(idx(r, j), idx(r, j + 1), idx(r + 1, j)), (idx(r, j + 1), idx(r + 1, j + 1), idx(r + 1, j))]
            tris.append((idx(len(RINGS_S) - 1, j), idx(len(RINGS_S) - 1, j + 1), hub))
        tris = np.asarray(tris)
        # Match the winding of the replaced triangles (their normals face forward).
        allv = np.vstack([vertices, *new_v, pos]) if new_v else np.vstack([vertices, pos])
        t = allv[tris]
        if np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]).sum(axis=0) @ normal < 0:
            tris = tris[:, ::-1]
        old_t = vertices[old]
        if np.cross(old_t[:, 1] - old_t[:, 0], old_t[:, 2] - old_t[:, 0]).sum(axis=0) @ normal < 0:
            tris = tris[:, ::-1]
        keep[opening] = False
        new_v.append(pos)
        new_uv.append(tex)
        new_c.append(conf)
        new_f.append(tris)
        count += len(pos)
        info[side] = {"replaced_faces": int(len(opening)), "added_vertices": int(len(pos)),
                      "centre_bulge_mm": round(float(CENTRE_MM * bulge), 2),
                      "opening_height_mm": round(float(height), 1)}
    if not new_v:
        return vertices, faces, uv, confidence, {"eyes": info}
    return (
        np.vstack([vertices, *new_v]),
        np.vstack([faces[keep], *new_f]),
        np.vstack([uv, *new_uv]),
        np.r_[confidence, *new_c],
        {"eyes": info},
    )
