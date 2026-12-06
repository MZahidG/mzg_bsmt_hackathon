import numpy as np
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.transform import Rotation

from anatomy import LANDMARKS, frame
from deformation import safe_fraction
from deformation.dorsum import dorsal_basis
from geometry.surface import template


RADII = {"hump": 21, "root": 23, "bridge_width": 22, "supratip": 18}


def distances(vertices, faces, marks, extra=()):
    edges = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    lengths = np.linalg.norm(vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=1)
    graph = coo_matrix((lengths, edges.T), shape=(len(vertices), len(vertices))).tocsr()
    ids = sorted(set(marks.values()) | set(extra))
    return dict(zip(ids, dijkstra(graph, directed=False, indices=ids)))


@pytest.fixture(scope="module")
def face():
    vertices, faces, _ = template()
    return vertices, faces, distances(vertices, faces, LANDMARKS)


def test_raising_hump_follows_dorsal_line_and_expands_both_walls(face):
    v, _, d = face
    x, _, z, _ = frame(v)
    b = dorsal_basis("hump", v, LANDMARKS, d, RADII["hump"])
    response = {name: b[i] @ z for name, i in LANDMARKS.items()}
    assert response["rhinion"] == pytest.approx(1)
    assert 0.75 < response["dorsum"] < response["rhinion"]
    assert 0.2 < response["supratip"] < response["dorsum"]
    assert response["nasion"] == 0
    assert (
        0 < response["columella"] < b[19] @ z < b[1] @ z < response["pronasale"] < response["supratip"]
    )
    assert b[141] @ z == pytest.approx(response["columella"], abs=0.02)
    assert b[370] @ z == pytest.approx(response["columella"], abs=0.02)
    for side in ("right", "left"):
        assert 0 < response["wing_" + side] < response["nostril_" + side] < response["columella"]
        assert response["alare_" + side] == 0
    assert response["upper_lip"] == response["subnasale"] == 0
    for sign, side in ((-1, "right"), (1, "left")):
        wall = b[LANDMARKS["sidewall_" + side]]
        assert 0.3 < wall @ z < 0.65
        assert 0.1 < sign * (wall @ x) < 0.25


def test_root_break_and_width_define_different_cross_sections(face):
    v, _, d = face
    m = LANDMARKS
    x, _, z, _ = frame(v)
    root, supratip, width = [
        dorsal_basis(k, v, m, d, RADII[k]) for k in ("root", "supratip", "bridge_width")
    ]
    assert root[m["nasion"]] @ z == pytest.approx(1)
    assert 0 < root[m["glabella"]] @ z < root[m["rhinion"]] @ z < 0.5
    assert np.all(root[m["pronasale"]] == 0)
    assert supratip[m["supratip"]] @ z == pytest.approx(-1)
    assert -0.5 < supratip[m["dorsum"]] @ z < -0.25
    assert -0.16 < supratip[m["tip_left"]] @ z < 0
    assert np.all(supratip[m["pronasale"]] == 0)
    for a, b, expected in ((174, 399, 1.0), (122, 351, 0.64), (236, 456, 0.74)):
        assert (width[b] - width[a]) @ x == pytest.approx(expected, abs=0.03)
    assert not width[[m[k] for k in ("nasion", "rhinion", "dorsum", "supratip", "pronasale")]].any()


@pytest.mark.parametrize(
    "key,low,high", [("hump", -8, 2.8), ("root", -3, 3), ("bridge_width", -2, 2), ("supratip", -2, 2)]
)
def test_dorsal_extremes_radius_and_face_frame(face, key, low, high):
    v, f, d = face
    rot = Rotation.from_rotvec([0.43, -0.29, 0.18]).as_matrix()
    scale = 1.24
    other = scale * (v @ rot.T) + [23, 4, -32]
    fields = []
    for radius_scale in (0.4, 1, 2):
        rad = RADII[key] * radius_scale
        b = dorsal_basis(key, v, LANDMARKS, d, rad)
        moved = dorsal_basis(
            key, other, LANDMARKS, {i: dist * scale for i, dist in d.items()}, rad * scale
        )
        assert np.allclose(b @ rot.T, moved, atol=1e-8)
        assert not b[[10, 152, 13, 33, 133, 155, 173, 362, 263, 398, 382, 61, 291]].any()
        for value in (low, high):
            assert safe_fraction(v, v + value * b, f) == pytest.approx(1.0)
        fields.append(b)
    assert not np.allclose(fields[0], fields[-1])
    assert np.count_nonzero(np.linalg.norm(fields[-1], axis=1) > 0.02) > np.count_nonzero(
        np.linalg.norm(fields[0], axis=1) > 0.02
    )


def test_edited_ridge_and_conflicting_semantic_handles_take_primary_constraint(face):
    v, f, _ = face
    marks = dict(LANDMARKS)
    marks["nasion"] = marks["glabella"]
    custom = [122, 351, 122]  # Repeated picks are allowed by the interface.
    d = distances(v, f, marks, custom)
    z = frame(v)[2]
    b = dorsal_basis("hump", v, marks, d, 20, ridge=custom)
    np.testing.assert_allclose(b[custom], np.broadcast_to(z, (len(custom), 3)), atol=1e-10)
    root = dorsal_basis("root", v, marks, d, 23)
    np.testing.assert_allclose(root[marks["nasion"]], z, atol=1e-10)


def test_archived_v3_hump_replays_with_fixed_tip_and_both_alar_feet(face):
    from deformation import fields

    v, f, _ = face
    old = fields(v, f, LANDMARKS, version=3)
    current = fields(v, f, LANDMARKS, version=7)
    for before, after in zip(old, current):
        if before["id"] == "hump":
            for index in (4, 94, 2, 98, 327):
                np.testing.assert_array_equal(before["basis"][index], np.zeros(3))
            assert before["basis"][4] != after["basis"][4]
        else:
            assert before == after


@pytest.mark.parametrize("bump", [0.22, 0.62])
def test_profile_hump_follows_observed_peak_and_preserves_explicit_ridge(bump):
    from deformation import fields
    from geometry.surface import subdivide

    v, f, uv = template()
    for _ in range(2):
        v, f, uv, *_ = subdivide(v, f, uv)
    x, y, z, _ = frame(v)
    offset = v - v[LANDMARKS["nasion"]]
    station = offset @ -y / (offset[LANDMARKS["pronasale"]] @ -y)
    width = offset @ x
    volume = 2.3 * np.exp(-((station - bump) / 0.12) ** 2 - (width / 8) ** 2)
    surface = v + volume[:, None] * z

    def hump(points, version, ridge=None):
        tools = fields(points, f, LANDMARKS, ridge=ridge, version=version)
        return np.asarray(next(t for t in tools if t["id"] == "hump")["basis"])

    measured = hump(surface, 7)
    middle = np.where((abs(width) < 1) & (station > 0) & (station < 0.85))[0]
    peak = middle[np.argmax(measured[middle] @ z)]
    assert station[peak] == pytest.approx(bump, abs=0.055)
    # A high peak shares some of the requested travel with the root-side
    # transition. The strongest response must still reach the visible shoulder.
    assert 0.90 < measured[peak] @ z <= 1.01
    np.testing.assert_allclose(measured[LANDMARKS["nasion"]], 0, atol=1e-7)
    assert safe_fraction(surface, surface - 4 * measured, f) == 1.0
    np.testing.assert_allclose(hump(surface, 6, [197, 195]), hump(surface, 7, [197, 195]))
    np.testing.assert_array_equal(hump(v, 6), hump(v, 7))


def test_v9_hump_projection_and_tip_turn_and_never_folds(face):
    from deformation import deform, fields
    from measurements import measure

    v, f, _ = face
    tools = fields(v, f, LANDMARKS)
    hump = next(t for t in tools if t["id"] == "hump")
    assert hump["min"] == -8 and hump["max"] == 2.8
    for value in (-8, -3, 2.8):
        posed = deform(v, tools, {"hump": value})
        m = measure(v, posed, LANDMARKS)
        # Projection is kept above the knee; the ski slope takes slide_deproject mm off by -8.
        from deformation.dorsum import HUMP_V9

        lost = HUMP_V9["slide_deproject"] if value == -8 else 0
        assert m["after"]["projection"] == pytest.approx(m["before"]["projection"] - lost, abs=0.1)
        if value < -3.5:
            # Ski slope: the tip turns up (larger nasolabial angle).
            assert m["after"]["nasolabial"] > m["before"]["nasolabial"] + 5
        else:
            # Above the knee a reduced or a larger hump both lower the tip.
            assert m["after"]["nasolabial"] < m["before"]["nasolabial"] - 0.5
        assert safe_fraction(v, posed, f) > 0.95


def _arc(points, faces, rest):
    """Lateral silhouette height above the straight radix-to-tip line (mm), 33 stations."""
    x, y, z, _ = frame(rest)
    origin = rest[LANDMARKS["nasion"]]
    length = (rest[LANDMARKS["pronasale"]] - origin) @ -y
    width = np.linalg.norm(rest[LANDMARKS["alare_left"]] - rest[LANDMARKS["alare_right"]])
    rel = points - origin
    h, d, lat = rel @ -y / length, rel @ z, rel @ x
    edges = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    a, b = edges[(abs(lat[edges]) < 0.36 * width).all(axis=1)].T
    steps = np.linspace(0, 1, 33)
    out = []
    for s in steps:
        c = (abs(h[b] - h[a]) > 1e-7) & ((h[a] - s) * (h[b] - s) <= 0)
        t = (s - h[a][c]) / (h[b][c] - h[a][c])
        out.append((d[a][c] + t * (d[b][c] - d[a][c])).max())
    out = np.array(out)
    return out - (out[0] + (out[-1] - out[0]) * steps)


@pytest.mark.parametrize("bump", [0.35, 0.55])
def test_v9_hump_follows_the_persons_arc_and_minus_its_height_straightens_it(bump):
    from deformation import deform, fields
    from geometry.surface import subdivide

    v, f, uv = template()
    for _ in range(2):
        v, f, uv, *_ = subdivide(v, f, uv)
    x, y, z, _ = frame(v)
    offset = v - v[LANDMARKS["nasion"]]
    station = offset @ -y / (offset[LANDMARKS["pronasale"]] @ -y)
    volume = 2.3 * np.exp(-((station - bump) / 0.14) ** 2 - ((offset @ x) / 8) ** 2)
    surface = v + volume[:, None] * z
    tools = fields(surface, f, LANDMARKS)
    rest = _arc(surface, f, surface)
    height = rest.max()
    assert height > 1.5
    flat = _arc(deform(surface, tools, {"hump": -round(height, 1)}), f, surface)
    # Removing the measured height leaves a nearly straight bridge, not a shifted copy of the hump.
    assert np.abs(flat).max() < 0.3 * height
    # A larger hump keeps the person's own arc: the highest point stays where it was.
    grown = _arc(deform(surface, tools, {"hump": 2.8}), f, surface)
    assert abs(np.argmax(grown) - np.argmax(rest)) <= 3
    assert grown.max() > height + 2
    assert safe_fraction(surface, deform(surface, tools, {"hump": -8}), f) > 0.7
    # Below the knee the tip is set back and turned up and the bridge sinks below the
    # radix-to-tip line, most at the rhinion, slide_mm deep by -8.
    hump = next(t for t in tools if t["id"] == "hump")
    assert hump["knee"] == -3.5 and "knee_basis" in hump
    posed = deform(surface, tools, {"hump": -8})
    slope = _arc(posed, f, surface)
    steps = np.linspace(0, 1, len(slope))
    bridge = steps < 0.8
    rhinion = station[LANDMARKS["rhinion"]]
    assert abs(steps[bridge][np.argmin(slope[bridge])] - rhinion) < 0.2
    assert slope[bridge].min() < -2.5
    assert safe_fraction(surface, posed, f) > 0.95



@pytest.mark.parametrize("value", [2.8, -2])
def test_v9_hump_moves_the_rhinion_more_than_the_dorsum(value):
    from deformation import deform, fields
    from deformation.dorsum import HUMP_V9
    from geometry.surface import subdivide

    v, f, uv = template()
    for _ in range(2):
        v, f, uv, *_ = subdivide(v, f, uv)
    z = frame(v)[2]
    tools = fields(v, f, LANDMARKS)
    travel = (deform(v, tools, {"hump": value}) - v) @ z
    rhinion, dorsum = travel[LANDMARKS["rhinion"]], travel[LANDMARKS["dorsum"]]
    assert np.sign(rhinion) == np.sign(value) == np.sign(dorsum)
    assert abs(dorsum) < abs(rhinion)
    assert abs(dorsum) / abs(rhinion) == pytest.approx(HUMP_V9["dorsum_share"], abs=0.25)
