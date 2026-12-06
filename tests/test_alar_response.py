import numpy as np
import pytest

from anatomy import LANDMARKS, frame
from deformation import deform, fields
from geometry.surface import template


@pytest.fixture(scope="module")
def nose():
    vertices, faces, _ = template()
    return vertices, faces, fields(vertices, faces, LANDMARKS, version=3)


def _motion(vertices, tools, key, value):
    return deform(vertices, tools, {key: value}) - vertices


def test_domes_change_projected_shape_while_base_attachment_is_fixed(nose):
    v, _, tools = nose
    x, _, z, _ = frame(v)
    change = _motion(v, tools, "tip_width", -2)
    assert (change[275] - change[45]) @ x == pytest.approx(-2, abs=1e-6)
    assert change[4] @ z > 0.2
    assert 0.10 < change[48] @ x < 0.3
    np.testing.assert_allclose(change[[98, 327, 0, 13, 152]], 0, atol=1e-8)


def test_base_and_flare_move_different_contours(nose):
    v, _, tools = nose
    x, _, z, _ = frame(v)
    base = _motion(v, tools, "base_width", 1)
    flare = _motion(v, tools, "flare", 1)
    assert (base[327] - base[98]) @ x == pytest.approx(1, abs=1e-6)
    assert 0.25 < base[289] @ x < base[278] @ x < base[327] @ x
    assert (flare[289] - flare[59]) @ x == pytest.approx(1, abs=1e-6)
    assert flare[278] @ x > 0.35 and flare[278] @ z > 0.05
    np.testing.assert_allclose(flare[[98, 327, 4, 45, 275, 0, 13]], 0, atol=1e-8)
    np.testing.assert_allclose(base[[4, 45, 275, 0, 13]], 0, atol=1e-8)


def test_straightening_transports_transverse_sections_on_an_s_curve(nose):
    v, faces, _ = nose
    x, y, z, origin = frame(v)
    ids = [LANDMARKS[k] for k in ("nasion", "rhinion", "dorsum", "supratip", "pronasale", "columella")]
    # Both sidewalls of the middle vault share a deviation. The lower ridge
    # bends back across midline so a single rigid lateral shift cannot fix it.
    skew = np.zeros(len(v))
    skew[ids] = [0, 1.6, 2.4, 0.4, -1.5, -0.7]
    skew[[3, 248, 174, 399]] = 2.2
    asymmetric = v + skew[:, None] * x
    tools = fields(asymmetric, faces, LANDMARKS, version=3)
    for value in (25, 100):
        change = _motion(asymmetric, tools, "straighten", value)
        expected = ((asymmetric[ids] - origin) @ x) * (1 - value / 100)
        np.testing.assert_allclose((asymmetric[ids] + change[ids] - origin) @ x, expected, atol=8e-6)
        assert np.all(change[[3, 248]] @ x < -0.08 * value / 25)
        assert np.max(abs(change[[3, 248, 45, 275]] @ np.stack([y, z]).T)) > 0.01 * value / 25
        np.testing.assert_allclose(change[[9, 10, 152, 0, 13, 33, 263]], 0, atol=1e-8)


def test_repositioned_anchor_and_radius_are_used(nose):
    v, faces, _ = nose
    marks = {**LANDMARKS, "tip_left": 274, "tip_right": 44}
    small = fields(v, faces, marks, radii={"tip_width": 0.5}, version=3)
    wide = fields(v, faces, marks, radii={"tip_width": 1.5}, version=3)
    narrow = _motion(v, small, "tip_width", 1)
    broad = _motion(v, wide, "tip_width", 1)
    x = frame(v)[0]
    for change in (narrow, broad):
        assert (change[274] - change[44]) @ x == pytest.approx(1, abs=1e-6)
    assert (np.linalg.norm(broad, axis=1) > 0.01).sum() > (np.linalg.norm(narrow, axis=1) > 0.01).sum()


def test_unilateral_excursion_is_measured_from_the_persons_paired_domes(nose):
    v, f, _ = nose
    x = frame(v)[0]
    off_center = v.copy()
    off_center[[45, 275]] += 3 * x
    tools = fields(off_center, f, LANDMARKS, version=3)
    for side, selected, opposite, sign in (("left", 275, 45, -1), ("right", 45, 275, 1)):
        change = deform(off_center, tools, {"tip_width": -3}, {"tip_width": side}) - off_center
        np.testing.assert_allclose(change[selected], sign * 3 * x, atol=1e-6)
        np.testing.assert_allclose(change[opposite], 0, atol=1e-8)
