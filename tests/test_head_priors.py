"""Ears, dataset head/neck priors and background-face filtering (synthetic data only)."""
import numpy as np

from geometry import ears as ear_module
from geometry.surface import complete_cranium, template


def _head():
    face, tri, uv = template()
    face = face * (90.0 / np.linalg.norm(face[33] - face[263]))
    return complete_cranium(face, tri, uv, np.ones(len(face)))


def _areas(v, f):
    t = v[f]
    return 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)


def test_unseen_ears_come_from_the_prior_beside_the_head_and_outside_it():
    v, f, uv, conf, _ = _head()
    nv, nf, nuv, nconf, info = ear_module.add_ears(v, f, uv, conf, None, [], [], None, len(v))
    assert info["ears"] == {"right": "unseen", "left": "unseen"}
    assert info["vertex_start"] == len(v) and len(nv) > len(v)
    ear = nf[(nf >= len(v)).any(1)]
    assert ear.min() >= len(v)  # never shares a vertex with the head
    assert _areas(nv, ear).min() > 0.01  # no degenerate triangles
    e = np.linalg.norm(v[33] - v[263])
    x = ear_module._sides(v)[0]
    eye = (v[33] + v[263]) / 2
    for side, sign in (("right", -1), ("left", 1)):
        start = info["vertex_start"] if side == "right" else info["vertex_start"] + (len(nv) - len(v)) // 2
        pts = nv[start:start + (len(nv) - len(v)) // 2]
        lateral = (pts - eye) @ x * sign
        assert lateral.min() > 0.5 * e  # on its own side, out at the side of the head
        assert 0.55 * e < np.ptp(pts[:, 1]) < 0.85 * e  # ear length ~ 50-75 mm
    assert (nuv[len(v):] >= 0).all() and (nuv[len(v):] <= 1).all()


def test_a_covered_ear_is_left_out(monkeypatch):
    v, f, uv, conf, _ = _head()
    both = ear_module.add_ears(v, f, uv, conf, None, [], [], None, len(v))[0]
    clothes = np.array([0, 0.05, 0.05, 0.1, 0.8, 0.0])
    monkeypatch.setattr(ear_module, "_label_lookup", lambda obs, classify: None)
    monkeypatch.setattr(ear_module, "_coverage",
                        lambda p, verts, side, cams, looks: clothes if side == "right" else None)
    nv, nf, _, _, info = ear_module.add_ears(v, f, uv, conf, None, [object()], [object()], None, len(v))
    assert info["ears"] == {"right": "covered", "left": "unseen"}
    assert "right" not in info["length_mm"]
    assert 0 < len(nv) - len(v) < len(both) - len(v)


def test_without_profiles_the_head_takes_the_damped_dataset_shape():
    from geometry.profile_head import DATASET_PRIOR_SCALE, DATASET_SAGITTAL_E, PSI, apply_profile_head, fit_profile_head

    v, f, uv, conf, seam = _head()
    fit, info = fit_profile_head(v, f, len(v) - 0, len(seam), [], [], [])
    assert info["profile_head_method"] == "dataset_prior"
    total, _ = fit
    e = np.linalg.norm(v[33] - v[263])
    assert len(total) == len(PSI) == len(DATASET_SAGITTAL_E)
    assert np.abs(total).max() <= DATASET_PRIOR_SCALE * e * np.abs(DATASET_SAGITTAL_E).max() + 1e-9
    top, back = np.argmin(np.abs(PSI - np.pi / 2)), np.argmin(np.abs(PSI - np.deg2rad(170)))
    assert total[top] < 0 < total[back]  # lower crown, fuller occiput
    face_count = len(template()[0])
    moved = apply_profile_head(v, face_count, len(seam), fit)
    assert np.array_equal(moved[:face_count + len(seam)], v[:face_count + len(seam)])


def test_neck_prior_matches_the_measured_proportions():
    from geometry.neck import prior

    v, _, _ = template()
    v = v * (90.0 / np.linalg.norm(v[33] - v[263]))
    p = prior(v)
    assert abs(2 * p["a"][0] / 90 - 1.18) < 0.02 and abs(2 * p["b"][0] / 90 - 1.16) < 0.02


def test_small_background_faces_are_dropped_but_similar_faces_stay():
    from preprocessing.profile import drop_background_faces

    rows = np.array([[100, 100, 400, 420, 0.9], [900, 50, 50, 55, 0.8]], float)
    assert len(drop_background_faces(rows)) == 1
    twins = np.array([[100, 100, 400, 420, 0.9], [700, 100, 380, 400, 0.8]], float)
    assert len(drop_background_faces(twins)) == 2
    assert drop_background_faces(None) is None


def test_eyes_get_a_convex_eyeball_behind_the_lids_without_moving_existing_vertices():
    from anatomy import frame
    from geometry.eyes import CONTOURS, add_eyes

    v, f, uv, conf, _ = _head()
    V, F, UV, C, info = add_eyes(v, f, uv, conf)
    assert set(info["eyes"]) == {"right", "left"} and all(isinstance(x, dict) for x in info["eyes"].values())
    assert np.array_equal(V[: len(v)], v) and len(UV) == len(C) == len(V)

    def open_edges(faces):
        e = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
        u, c = np.unique(e, axis=0, return_counts=True)
        return {tuple(x) for x in u[c == 1]}

    assert open_edges(F) == open_edges(f)  # no new holes or cracks
    t = V[F]
    assert (0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)).min() > 0.01
    z = frame(v)[2]
    for side, ring in CONTOURS.items():
        hub = len(v) + (65 if side == "left" else 0) + 64
        chord = v[ring].mean(0)
        assert (V[hub] - chord) @ z > 0.2  # the eye bulges forward of its lid chord
    # UVs of the new vertices stay inside the eye region of the chart.
    lo, hi = uv[sum(CONTOURS.values(), [])].min(0), uv[sum(CONTOURS.values(), [])].max(0)
    assert ((UV[len(v):] >= lo - 1e-6) & (UV[len(v):] <= hi + 1e-6)).all()


def test_turned_profile_camera_sees_each_point_where_the_turned_head_was():
    from geometry.profile_head import turned_camera
    from reconstruction.fast import Camera

    cam = Camera(np.array([[0, 0, -1.0], [0, -1, 0], [-1, 0, 0]]), np.array([0, 0, 600.0]), 1200.0, np.array([500.0, 500.0]))
    pts = np.random.default_rng(0).normal(0, 60, (50, 3))
    pivot, alpha = np.array([0, 10.0, 90.0]), np.deg2rad(4)
    c, s = np.cos(alpha), np.sin(alpha)
    turn = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    moved = (pts - pivot) @ turn.T + pivot
    new = turned_camera(cam, alpha, pivot)
    assert np.allclose(new.project(pts)[0], cam.project(moved)[0], atol=1e-6)
    assert np.allclose(new.project(pivot[None])[0], cam.project(pivot[None])[0])  # the face stays put
