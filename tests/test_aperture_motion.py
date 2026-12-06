import numpy as np
import pytest

from anatomy import LANDMARKS, frame
from deformation import deform, fields, safe_fraction
from geometry.nostrils import ring_samples, shape_vestibules
from geometry.surface import template


@pytest.fixture(scope="module")
def model():
    v, f, uv = template()
    levels = []
    v, f, uv, _, openings = shape_vestibules(v, f, uv, np.full((128, 128, 3), 160, np.uint8), [], [], levels)
    driver = (468, np.vstack(levels), [len(level) for level in levels])
    tools = fields(v, f, LANDMARKS, driver=driver, uv=uv, nostrils=openings)
    old = fields(v, f, LANDMARKS, driver=driver, version=4, uv=uv, nostrils=openings)
    # v5-v7 coupled the lobule and nostril openings to the hump; v8 keeps them still.
    coupled = fields(v, f, LANDMARKS, driver=driver, version=7, uv=uv, nostrils=openings)
    tools = [c if t["id"] == "hump" else t for t, c in zip(tools, coupled)]
    return v, f, uv, openings, driver, tools, old


def spans(rest, posed, indices, weights):
    ring = np.einsum("ij,ijk->ik", weights, rest[indices])
    _, _, axes = np.linalg.svd(ring - ring.mean(axis=0), full_matrices=False)
    moved = np.einsum("ij,ijk->ik", weights, posed[indices])
    return np.ptp(moved @ axes[:2].T, axis=0) / np.ptp(ring @ axes[:2].T, axis=0)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize(("key", "low", "high", "min_extension"), [
    ("projection", -4, 4, 0.18), ("hump", -4, 2, 0.05),
])
def test_forward_motion_stretches_the_actual_opening(model, side, key, low, high, min_extension):
    v, f, uv, openings, _, tools, old = model
    indices, weights = ring_samples(uv, f, openings[side])
    values = [low, low / 2, 0, high / 2, high]
    ratios = []
    for value in values:
        posed = deform(v, tools, {key: value})
        assert safe_fraction(v, posed, f) == 1
        ratios.append(spans(v, posed, indices, weights))
    long, short = np.asarray(ratios).T
    assert np.all(np.diff(long) > 0)
    assert long[-1] - 1 > min_extension
    assert 0.85 < short[-1] < 1
    legacy = spans(v, deform(v, old, {key: high}), indices, weights)
    assert long[-1] - 1 > 1.7 * (legacy[0] - 1)


def test_fixed_foot_free_bridge_and_legacy_replay(model):
    v, f, _, _, driver, tools, old = model
    historical = fields(v, f, LANDMARKS, version=4, driver=driver)
    assert old == historical
    for key, amount in (("hump", 2), ("projection", 4)):
        motion = deform(v, tools, {key: amount}) - v
        np.testing.assert_allclose(motion[[2, 98, 327, 0]], 0, atol=1e-6)
        forward = motion @ frame(v)[2]
        assert 0 < forward[94] < forward[4]
        if key == "hump":
            past = deform(v, old, {key: amount}) - v
            # v8 cancels the basal pitch of the hump, so the columella gains a little less.
            assert np.linalg.norm(motion[94]) > 1.1 * np.linalg.norm(past[94])
    params = {"projection": 2, "hump": 1, "rotation": 2.5, "flare": 1}
    combined = deform(v, tools, params)
    np.testing.assert_allclose(combined, deform(v, tools[::-1], params), atol=1e-7)
    assert safe_fraction(v, combined, f) == 1


def test_off_mesh_ring_is_detected(model):
    _, f, uv, openings, *_ = model
    with pytest.raises(ValueError, match="outside"):
        ring_samples(uv, f, {**openings["right"], "center_uv": [-2, -2]})


def test_round_opening_uses_anterior_tangent_under_head_rotation():
    from scipy.spatial.transform import Rotation
    from deformation.aperture import _rim_axes

    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    ring = np.column_stack((np.sin(angles), np.zeros(72), np.cos(angles)))
    forward = np.array([0, 0.2, 1])
    direction = np.array([0, 0, 1])
    for transform in (np.eye(3), Rotation.from_rotvec([0.7, -0.8, 0.9]).as_matrix()):
        _, long, short = _rim_axes(ring @ transform.T, forward @ transform.T)
        np.testing.assert_allclose(long, direction @ transform.T, atol=1e-8)
        assert abs(long @ short) < 1e-8


def test_close_folded_walls_keep_clearance_and_follow_affine_stretch():
    from deformation.aperture import transport_wall_fields

    x, y = np.meshgrid(np.linspace(-3, 3, 13), np.linspace(-3, 3, 13))
    lower = np.column_stack((x.ravel(), y.ravel(), (0.16 * (x**2 + y**2)).ravel()))
    upper = lower + [0, 0, 0.06]
    rest = np.vstack((lower, upper, [[25, 25, 0]]))
    radii = np.r_[np.ones(len(rest) - 1), 10]
    center = len(lower) // 2
    opposite = len(lower) + center
    stretch = rest @ np.array([[0.3, -0.1, 0.2], [0.05, 0.1, -0.1], [0.2, 0, 0.05]]) + [0.4, 0.1, 0.35]
    # One mismatched subdivision velocity pushes a lower wall sample through the lip.
    mismatch = stretch.copy()
    mismatch[center, 2] += 0.12
    assert (rest + mismatch)[center, 2] > (rest + mismatch)[opposite, 2]
    tools = [{"basis": stretch.tolist()}, {"basis": mismatch.tolist()}]
    transport_wall_fields(rest, radii, {len(rest) - 1}, 1, tools)
    np.testing.assert_allclose(tools[0]["basis"], stretch, atol=1e-7)
    posed = rest + tools[1]["basis"]
    assert posed[opposite, 2] - posed[center, 2] > 0.055
