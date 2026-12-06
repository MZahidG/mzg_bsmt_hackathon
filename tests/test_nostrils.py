import cv2
import numpy as np
import pytest

from geometry.nostrils import (
    SIDES,
    chart,
    fit_opening,
    sample_patch,
    shape_vestibules,
    split_near_openings,
)
from geometry.quality import inspect
from geometry.surface import complete_cranium, template
from deformation import detail_driver, fields, deform
from anatomy import LANDMARKS


def test_independent_alar_footprints_use_visible_rgb_only():
    _, _, uv = template()
    rgb = np.full((1024, 1024, 3), 165, np.uint8)
    right = sample_patch("right")[-1]
    shifted = np.rint(right + [5, -3]).astype(int)
    cv2.ellipse(rgb, tuple(shifted), (11, 5), -25, 0, 360, (35, 30, 25), -1, cv2.LINE_AA)
    source = {
        "xy": chart(uv),
        "rgb": rgb,
        "depth": np.full(468, 90),
        "zbuf": np.full((1024, 1024), 91),
        "scale": 1.0,
        "visible": np.ones(468),
    }
    found = fit_opening("right", [source], ["bottom"])
    assert found.views == ["bottom"]
    assert np.linalg.norm(found.center - shifted) < np.linalg.norm(right - shifted)
    assert fit_opening("left", [source], ["bottom"]).views == []
    source["zbuf"].fill(60)
    assert fit_opening("right", [source], ["bottom"]).views == []


def test_only_unshaded_nostril_needs_extra_interior_shading():
    v, f, uv = template()
    atlas = np.full((1024, 1024, 3), 180, np.uint8)
    opening = fit_opening("left", [], [])
    y, x = np.indices(atlas.shape[:2])
    coords = chart(np.stack([x / 1023, 1 - y / 1023], axis=-1).reshape(-1, 2))
    distance = np.linalg.norm((coords - opening.center) @ opening.axes / opening.radii, axis=1)
    dark = (distance < 0.65).reshape(atlas.shape[:2])
    atlas[dark] = [48, 39, 33]
    *_, info = shape_vestibules(v, f, uv, atlas, [], [])
    assert info["left"]["interior_shading_fraction"] == 0
    assert np.all(atlas[dark] == [48, 39, 33])
    assert info["right"]["interior_shading_fraction"] > 0


def test_recessed_alars_have_rims_closed_mesh_and_fixed_exterior():
    v, f, uv = template()
    original, _, _ = split_near_openings(v, f, uv)
    image = np.full((1024, 1024, 3), 170, np.uint8)
    levels = []
    changed, tri, tex, conf, info = shape_vestibules(v, f, uv, image, [], [], levels)
    disp = changed - original
    coord = chart(tex)
    unaffected = np.ones(len(changed), bool)
    for key in SIDES:
        opening = fit_opening(key, [], [])
        radius = np.linalg.norm((coord - opening.center) @ opening.axes / opening.radii, axis=1)
        motion = disp @ info[key]["modeling_axis"]
        assert motion[radius < 0.35].mean() < -2.6
        assert np.max(motion[(radius > 1.0) & (radius < 1.2)]) > 0.2
        assert conf[radius < 0.4].max() < 0.20
        assert info[key]["depth_source"] == "bounded_anatomical_prior"
        assert info[key]["opening_source"] == "anatomical_prior"
        unaffected &= radius > 1.56
    assert np.array_equal(changed[unaffected], original[unaffected])
    assert np.array_equal(image[:500], np.full_like(image[:500], 170))
    full, faces, all_uv, _, _ = complete_cranium(changed, tri, tex, conf)
    quality = inspect(full, faces, all_uv)
    assert all(
        quality[k] == 0
        for k in [
            "boundary_edges",
            "nonmanifold_edges",
            "inconsistent_winding_edges",
            "self_intersecting_pairs",
            "degenerate_triangles",
        ]
    )
    detail = {
        "detail_driver_count": 468,
        "detail_parents": np.vstack(levels),
        "detail_level_counts": [len(x) for x in levels],
    }
    tools = fields(full, faces, LANDMARKS, driver=detail_driver(detail))
    edited = deform(full, tools, {"projection": 1, "hump": -1, "flare": 0.5})
    # The coupled hump reduction partially retracts the apex. The projection
    # control still adds exactly one model mm to that basally coupled shape.
    lowered = deform(full, tools, {"hump": -1, "flare": 0.5})
    assert np.linalg.norm(edited[4] - lowered[4]) == pytest.approx(1.0)
    # v8: a reduced hump also lowers the tip (smaller nasolabial angle), so the apex travels further.
    assert 0.4 < np.linalg.norm(edited[4] - full[4]) < 1.6
    assert np.isfinite(edited).all()
