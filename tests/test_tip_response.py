"""Check independent intended controls and their coupling on the nasal envelope."""

import numpy as np
import pytest

from anatomy import LANDMARKS, frame
from deformation import deform, fields
from geometry.surface import template
from measurements import measure


@pytest.fixture(scope="module")
def asymmetric_face():
    vertices, faces, _ = template()
    v = vertices.copy()
    v[LANDMARKS["tip_left"]] += [0.7, -0.8, -0.4]
    v[LANDMARKS["pronasale"]] += [-0.8, 0, 1.1]
    return v, fields(v, faces, LANDMARKS, version=3)


@pytest.mark.parametrize("sign", [-1, 1])
def test_projection_moves_lobule_and_shoulders_without_moving_base(asymmetric_face, sign):
    rest, tools = asymmetric_face
    current = deform(rest, tools, {"projection": sign})
    delta = (current - rest) * sign
    x, _, z, _ = frame(rest)
    measured = measure(rest, current, LANDMARKS)
    assert measured["after"]["projection"] - measured["before"]["projection"] == pytest.approx(sign)
    for dome in (45, 275):
        assert 0.9 < delta[dome] @ z < 1
    assert 0 < delta[59] @ z < delta[94] @ z < delta[5] @ z
    assert delta[59] @ x > 0 and delta[289] @ x < 0
    np.testing.assert_allclose(delta[[0, 2, 13, 98, 168, 327]], 0, atol=1e-6)


@pytest.mark.parametrize("degree", [-12, 12])
def test_rotation_turns_tip_and_columella_by_distinct_angles(asymmetric_face, degree):
    rest, tools = asymmetric_face
    tool = next(t for t in tools if t["id"] == "rotation")
    current = deform(rest, tools, {"rotation": degree})
    axis = np.array(tool["axis"])
    pivot = rest[LANDMARKS["subnasale"]]

    def angle(index):
        a = rest[index] - pivot
        b = current[index] - pivot
        a -= (a @ axis) * axis
        b -= (b @ axis) * axis
        return np.rad2deg(np.arctan2(np.cross(a, b) @ axis, a @ b))

    assert angle(4) == pytest.approx(degree, abs=1e-5)
    assert 0 < angle(59) / degree < angle(94) / degree < angle(45) / degree < 1
    m = measure(rest, current, LANDMARKS)
    assert (m["after"]["nasolabial"] - m["before"]["nasolabial"]) / degree > 0.4
    np.testing.assert_allclose(current[[0, 2, 13, 98, 327]], rest[[0, 2, 13, 98, 327]], atol=1e-6)


@pytest.mark.parametrize("length", [-4, 4])
def test_length_changes_measured_length_and_preserves_smooth_dorsal_progression(asymmetric_face, length):
    rest, tools = asymmetric_face
    current = deform(rest, tools, {"length": length})
    measured = measure(rest, current, LANDMARKS)
    assert measured["after"]["length"] - measured["before"]["length"] == pytest.approx(length)
    delta = (current - rest) / length
    magnitudes = np.linalg.norm(delta, axis=1)
    assert magnitudes[168] < magnitudes[197] < magnitudes[195] < magnitudes[5] < magnitudes[4]
    assert magnitudes[98] < magnitudes[59] < magnitudes[94] < magnitudes[45]
    assert not np.allclose(np.cross(delta[94], delta[4]), 0, atol=1e-4)
    np.testing.assert_allclose(delta[[0, 2, 13, 98, 168, 327]], 0, atol=1e-6)


@pytest.mark.parametrize("show", [-2, 2])
def test_columella_show_moves_medial_margins_and_preserves_alar_contours(asymmetric_face, show):
    rest, tools = asymmetric_face
    current = deform(rest, tools, {"columella": show})
    caudal = ((current - rest) @ -frame(rest)[1]) / show
    assert caudal[94] == pytest.approx(1)
    # Medial margins either side of the infratip follow; lateral walls and
    # planted attachments provide the independent outer nostril reference.
    assert 0.30 < caudal[241] < caudal[94]
    assert 0.30 < caudal[461] < caudal[94]
    assert 0 <= caudal[4] < 0.15
    np.testing.assert_allclose(caudal[[0, 2, 13, 48, 98, 278, 327]], 0, atol=1e-6)
