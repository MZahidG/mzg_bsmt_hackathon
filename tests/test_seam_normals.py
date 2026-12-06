from io import BytesIO

import numpy as np
import cv2
from PIL import Image
import trimesh

from export import glb
from geometry.surface import complete_cranium, normals, shading_normals, template, uv_seam_pairs
from texture.scalp import match_chart_border


def test_shared_uv_boundary_keeps_smooth_unit_normals_in_glb(tmp_path):
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [1, 0, 0], [0, -1, 1.0]])
    faces = np.array([[0, 1, 2], [4, 3, 5]])
    uv = np.array([[0.1, 0], [0.2, 0], [0.1, 0.5], [0.8, 0], [0.9, 0], [0.8, 0.7]])
    a, b = uv_seam_pairs(v, uv).T
    assert len(a) == 2
    assert np.max(np.linalg.norm(normals(v, faces)[a] - normals(v, faces)[b], axis=1)) > 0.5
    image = tmp_path / "texture.png"
    Image.new("RGB", (16, 16)).save(image)
    packed = glb(v, faces, uv, image)
    scene = trimesh.load_scene(BytesIO(packed), file_type="glb", process=False)
    mesh = next(iter(scene.geometry.values()))
    assert np.allclose(mesh.vertices, v * 0.001) and np.allclose(mesh.visual.uv, uv)
    assert np.allclose(mesh.vertex_normals, shading_normals(v, faces, uv))
    assert np.allclose(mesh.vertex_normals[a], mesh.vertex_normals[b])
    assert np.allclose(np.linalg.norm(mesh.vertex_normals, axis=1), 1)

    # When one UV copy actually moves, render both independent surface normals.
    v[3, 0] += 0.01
    separated = shading_normals(v, faces, uv)
    assert len(uv_seam_pairs(v, uv)) == 1
    assert np.allclose(separated[[0, 3]], normals(v, faces)[[0, 3]])


def test_chart_border_corrects_skin_offset_locally_and_preserves_hairline():
    v, faces, facial_uv = template()
    _, _, uv, _, a = complete_cranium(v, faces, facial_uv, np.ones(len(v)))
    b = np.arange(len(v), len(v) + len(a))
    coords = ((uv * [1, -1] + [0, 1]) * 1023).astype(np.float32)
    atlas = np.full((1024, 1024, 3), [180, 128, 96], dtype=np.uint8)
    atlas[:, 790:] = [150, 108, 80]
    # Dark hair in the upper half and a fine neutral texture in the lower half.
    atlas[:500, 790:] = [38, 30, 26]
    atlas[500::2, 790:] += 6
    original = atlas.copy()
    match_chart_border(atlas, uv[a], uv[b])
    assert np.array_equal(original[:, :790], atlas[:, :790])
    assert np.array_equal(original[:480], atlas[:480])
    assert np.array_equal(original[600:700, 880:925], atlas[600:700, 880:925])
    sample = cv2.remap(atlas, coords[:, None, :], None, cv2.INTER_LINEAR)[:, 0].astype(float)
    lower = coords[b, 1] > 550
    assert np.median(np.abs(sample[a[lower]] - sample[b[lower]])) < 5
    # The direct dark/light alternation remains while the low-frequency offset fades.
    change = atlas.astype(float) - original
    y, x = np.where(change[550:-2, :, 0] > 10)
    y += 550
    assert np.median(np.abs(change[y, x, 0] - change[y + 1, x, 0])) < 2
