import numpy as np

from geometry.neck import NECK_UV, RINGS, SEGMENTS, fit_neck, neck_mesh
from geometry.surface import template
from preprocessing.vision import PROFILE_REQUIRED, REQUIRED, required_slots


def test_profiles_stand_in_for_oblique_shots_only_without_them():
    assert required_slots(["front", "right90", "left90"]) == PROFILE_REQUIRED
    assert required_slots(["front", "right45", "right90", "left90"]) == REQUIRED
    assert required_slots(["front"]) == REQUIRED


def test_neck_hangs_below_the_chin_as_a_separate_outward_tube():
    v, f, _ = template()
    scale = 89.0 / np.linalg.norm(v[33] - v[263])
    v = v * scale
    shape, info = fit_neck(v, [], [])
    assert info["edge_samples"] == 0
    nv, nf, nuv = neck_mesh(shape, len(v))
    assert len(nv) == len(nuv) == RINGS * (SEGMENTS + 1) + 1  # rings plus the base-cut centre
    assert nf.min() >= len(v)  # never shares a vertex with the head
    assert nv[:, 1].min() < v[152, 1] - 60 and nv[:, 1].max() > v[152, 1]
    width = np.ptp(nv[:, 0])
    assert 0.6 < width / np.linalg.norm(v[234] - v[454]) < 0.9
    hub = len(v) + len(nv) - 1
    cap = nv[nf[(nf == hub).any(1)] - len(v)]
    assert (np.cross(cap[:, 1] - cap[:, 0], cap[:, 2] - cap[:, 0])[:, 1] < 0).all()  # base cut faces down
    nf = nf[(nf != hub).all(1)]
    tri = nv[nf - len(v)]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    axis = np.c_[np.full(len(tri), shape["cx"][0]), tri.mean(1)[:, 1], np.interp(-tri.mean(1)[:, 1], -shape["y"], shape["cz"])]
    assert ((normal * (tri.mean(1) - axis)).sum(1) > 0).mean() > 0.99
    u0, u1, v0, v1 = NECK_UV
    assert (nuv[:, 0] >= u0).all() and (nuv[:, 0] <= u1).all()
    assert (nuv[:, 1] >= v0).all() and (nuv[:, 1] <= v1).all()


def test_profile_registration_keeps_shared_shape_and_removes_view_offsets():
    from geometry.profile_head import PSI, _register

    shape = 6 * np.exp(-0.5 * ((PSI - np.pi) / 0.4) ** 2)
    u = np.stack([np.sin(PSI), np.cos(PSI)], 1)
    rows = np.array([shape + u @ [0, 12], shape + u @ [0, -12]])
    aligned, shifts = _register(rows)
    assert np.allclose(aligned[0], aligned[1], atol=1e-6)
    assert abs((shifts[0] - shifts[1])[1] - 24) < 1


def test_profile_head_moves_only_the_cranium_and_fades_from_the_face():
    from geometry.profile_head import PSI, apply_profile_head
    from geometry.surface import complete_cranium

    face, tri, uv = template()
    v, _, _, _, seam = complete_cranium(face, tri, uv, np.ones(len(face)))
    moved = apply_profile_head(v, len(face), len(seam), (np.full(len(PSI), 10.0), v[len(face):].mean(0)))
    assert np.array_equal(moved[: len(face) + len(seam)], v[: len(face) + len(seam)])
    assert np.linalg.norm(moved - v, axis=1).max() <= 10 + 1e-9


def test_any_angles_cover_the_face_when_both_sides_are_seen():
    from preprocessing.vision import coverage

    front = ("front", True, 2.0, None)
    assert coverage([front, ("extra", True, 35.0, None), ("extra", False, 90.0, -1)]) == ({"front"}, {"right", "left"})
    assert coverage([front, ("right45", True, 41.0, None), ("left45", True, -40.0, None)])[1] == {"right", "left"}
    assert coverage([front, ("extra", True, 33.0, None), ("extra", True, 70.0, None)])[1] == {"right"}
    assert coverage([("extra", True, 0.0, None)])[0] == set()  # a frontal extra is not the front slot
    assert coverage([front, ("extra", False, 0.0, None)])[1] == set()  # rear view covers no face side
