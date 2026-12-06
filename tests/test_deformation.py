import numpy as np
import pytest
from anatomy import LANDMARKS, frame
from deformation import fields, deform
from measurements import measure
from geometry.surface import template


@pytest.fixture(scope="module")
def face():
    original, faces, _ = template()
    v = original.copy()
    # Known asymmetric calibration geometry in mm, independent of development volunteers.
    v[4, 0] += 2
    return v, faces, fields(v, faces, LANDMARKS)


def test_identity_and_immutable_input(face):
    v, _, tools = face
    before = v.copy()
    assert np.array_equal(deform(v, tools, {}), v)
    positive = deform(v, tools, {"projection": 2})
    assert np.array_equal(deform(v, tools, {"projection": 2}), positive)
    assert np.array_equal(before, v)
    assert np.array_equal(deform(v, tools, {"projection": 0}), v)


@pytest.mark.parametrize(
    "tool_id",
    [
        "hump",
        "projection",
        "tip_width",
        "base_width",
        "bridge_width",
        "root",
        "length",
        "columella",
        "flare",
        "supratip",
    ],
)
@pytest.mark.parametrize("sign", [-1, 1])
def test_one_mm(face, tool_id, sign):
    v, _, tools = face
    tool = next(t for t in tools if t["id"] == tool_id)
    idx = LANDMARKS[tool["region"]]
    change = deform(v, tools, {tool_id: sign}) - v
    if tool_id == "hump":
        # v9 hump: the rhinion travels in proportion to its height on the person's arc
        # (tests/test_dorsum_response.py checks the silhouette), in the slider's direction.
        assert 0.2 < sign * np.dot(change[idx], frame(v)[2]) < 1.6
    else:
        expected = 0.5 if tool["bilateral"] else 1
        assert abs(np.linalg.norm(change[idx]) - expected) < 1e-5
    assert np.max(abs(change[[10, 152, 13, 33, 263]])) == 0
    if tool["bilateral"]:
        assert abs(np.dot(change[idx], frame(v)[0]) + sign * 0.5) < 1e-6


def test_rotation_percent_and_sides(face):
    v, f, tools = face
    center = v[LANDMARKS["subnasale"]]
    point = LANDMARKS["pronasale"]
    # Up to v9 the tip rotation slider is in degrees (old revisions replay with it).
    degrees = fields(v, f, LANDMARKS, version=9)
    axis = np.array(next(t["axis"] for t in degrees if t["id"] == "rotation"))
    for degree in [-1, 1]:
        q = deform(v, degrees, {"rotation": degree})[point]
        a, b = v[point] - center, q - center
        a, b = a - (a @ axis) * axis, b - (b @ axis) * axis
        angle = np.rad2deg(np.arctan2(np.cross(a, b) @ axis, a @ b))
        assert angle == pytest.approx(degree, abs=1e-5)
    x, _, _, origin = frame(v)
    straight = deform(v, tools, {"straighten": 100})
    assert abs((straight[point] - origin) @ x) < 1e-5
    v2 = deform(v, tools, {"base_width": 1}, {"base_width": "left"})
    assert np.linalg.norm(v2[327] - v[327]) == pytest.approx(1)
    assert np.allclose(v2[98], v[98])
    m = measure(v, deform(v, tools, {"base_width": 1}), LANDMARKS)
    assert m["after"]["width"] - m["before"]["width"] == pytest.approx(1, abs=1e-6)


def test_rotation_transports_the_projected_apex_and_replays_prior_revisions(face):
    from scipy.spatial.transform import Rotation

    v, f, tools = face
    apex, pivot = LANDMARKS["pronasale"], LANDMARKS["subnasale"]
    pos = deform(v, tools, {"length": 2, "projection": 3})
    turn = next(t for t in tools if t["id"] == "rotation")
    # v10: the slider is mm of tip travel; the apex turns by value * angle_per_unit.
    rot = Rotation.from_rotvec(2.5 * turn["angle_per_unit"] * turn["weights"][apex] * np.asarray(turn["axis"]))
    # v10 keeps only the vertical part of the turn: the tip keeps its projection.
    lift = np.asarray(turn["lift_axis"])
    expected = pos[apex] + ((rot.apply(pos[apex] - pos[pivot]) - (pos[apex] - pos[pivot])) @ lift) * lift
    params = {"length": 2, "projection": 3, "rotation": 2.5}
    actual = deform(v, tools, params)
    np.testing.assert_allclose(actual[apex], expected, atol=1e-6)
    np.testing.assert_allclose(deform(v, list(reversed(tools)), params), actual, atol=1e-6)
    old = fields(v, f, LANDMARKS, version=2)
    old_params = {**params, "rotation": 12}
    old_rot = deform(v, old, {"rotation": 12})
    old_translation = deform(v, old, {"length": 2, "projection": 3}) - v
    np.testing.assert_allclose(deform(v, old, old_params), old_rot + old_translation, atol=1e-6)


def test_tip_rotation_reads_in_mm_and_a_dropping_tip_brings_a_soft_hump(face):
    v, f, tools = face
    turn = next(t for t in tools if t["id"] == "rotation")
    assert (turn["min"], turn["max"], turn["unit"]) == (-3.8, 3.8, "mm")
    _, y, _, _ = frame(v)
    apex = LANDMARKS["pronasale"]
    for value in (-3.8, 3.8):
        tip = deform(v, tools, {"rotation": value})[apex] - v[apex]
        assert tip @ y == pytest.approx(value, abs=1e-3)
        # Projection is kept: a retreating tip would make the dorsum read as a hump.
        assert abs(tip @ frame(v)[2]) < 1e-6
    # The hump appears only below zero, softly: a quarter at half the drop.
    dorsum = LANDMARKS["rhinion"]
    pure = [{k: val for k, val in t.items() if k != "drop_basis"} for t in tools]

    def hump(value):
        # Dorsal change beyond what the turn of the lobule alone gives.
        turned = deform(v, pure, {"rotation": value})
        return np.linalg.norm(deform(v, tools, {"rotation": value})[dorsum] - turned[dorsum])

    assert hump(1.9) < 1e-6 and hump(3.8) < 1e-6
    assert hump(-3.8) > 0.3
    assert hump(-1.9) == pytest.approx(hump(-3.8) / 4, rel=1e-3)


def test_extremes_and_rejections(face):
    v, f, tools = face
    normal = lambda a: np.cross(a[f[:, 1]] - a[f[:, 0]], a[f[:, 2]] - a[f[:, 0]])
    rest = normal(v)
    for k in ("min", "max"):
        after = deform(v, tools, {t["id"]: t[k] for t in tools})
        assert np.isfinite(after).all()
        assert (np.sum(normal(after) * rest, axis=1) > 0).all()
        assert np.linalg.norm(after - v, axis=1).max() < 22
    for params in ({"projection": np.nan}, {"projection": 4.01}, {"invalid": 1}):
        with pytest.raises(ValueError):
            deform(v, tools, params)


def test_measurements_are_rigid_transform_invariant(face):
    v, _, tools = face
    changed = deform(v, tools, {"projection": 1, "hump": -1})
    m = measure(v, changed, LANDMARKS)
    mat = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    n = measure(v @ mat + 23, changed @ mat + 23, LANDMARKS)
    assert n["after"] == pytest.approx(m["after"], abs=2e-5)
    assert m["after"]["projection"] > m["before"]["projection"]


def test_local_painted_mask(face):
    v, faces, original = face
    minus = {"vertex": 4, "mm": 9, "strength": -1}
    plus = {"vertex": 5, "mm": 5, "strength": 1}
    edited = fields(v, faces, LANDMARKS, brushes={"projection": [minus, plus]})
    base = deform(v, original, {"projection": 1})
    painted = deform(v, edited, {"projection": 1})
    assert np.linalg.norm(base[4] - v[4]) > 0.99
    assert np.allclose(painted[4], v[4], atol=1e-5)
    assert np.linalg.norm(painted[5] - v[5]) == pytest.approx(1)
    assert np.allclose(painted[10], base[10])


def test_manual_brush_preserves_triangle_orientation():
    from deformation import safe_fraction

    rest = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    target = rest.copy()
    target[2, 1] = -2
    faces = np.array([[0, 1, 2]])
    assert safe_fraction(rest, target, faces, version=1) == 0.25
    assert safe_fraction(rest, target, faces) == pytest.approx(0.92 / 3, rel=2e-6)


def test_continuous_bound_does_not_reverse_a_slider_or_tunnel_through_two_flips():
    from deformation import safe_fraction

    rest = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]])
    applied = []
    for value in np.linspace(0.4, 1.6, 120):
        target = rest.copy()
        target[2, 1] -= value
        applied.append(value * safe_fraction(rest, target, faces))
    assert np.min(np.diff(applied)) >= -1e-7 and applied[-1] == pytest.approx(0.92, abs=2e-6)
    target = rest.copy()
    target[1, 0], target[2, 1] = -2.0, -0.5
    factor = safe_fraction(rest, target, faces)
    assert 0 < factor < 1 / 3
    assert (1 - 3 * factor) * (1 - 1.5 * factor) >= 0.08


def test_projection_moves_only_the_tip_and_keeps_the_dorsum(face):
    v, f, tools = face
    _, y, z, _ = frame(v)
    dorsum = LANDMARKS["dorsum"]
    above = (v - v[LANDMARKS["supratip"]]) @ y >= 0
    for value in (-4, 4):
        move = deform(v, tools, {"projection": value}) - v
        assert move[LANDMARKS["pronasale"]] @ z == pytest.approx(value, abs=1e-6)
        assert np.abs(move[above]).max() < 1e-9
        assert np.abs(move[[LANDMARKS["rhinion"], dorsum, LANDMARKS["supratip"], LANDMARKS["nasion"]]]).max() < 1e-9
    # Older revisions keep their own (coupled) projection field.
    old = fields(v, f, LANDMARKS, version=10)
    assert abs((deform(v, old, {"projection": 4}) - v)[dorsum] @ z) > 0.05
