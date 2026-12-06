import numpy as np
from PIL import Image

from geometry.surface import template
from texture.relight import edited_texture, fit_light


def test_photographic_light_preserves_rest_pixels_and_responds_to_surface_rotation():
    v, f, uv = template()
    rgb = np.full((256, 256, 3), [184, 133, 103], dtype=np.uint8)
    light = [0.6, 0.4, 0.2]
    np.testing.assert_array_equal(edited_texture(v, v.copy(), f, uv, rgb, light), rgb)
    np.testing.assert_allclose(fit_light(v, f, uv, rgb), 0, atol=1e-6)
    moved = v.copy()
    moved[4, 2] += 1.5
    result = edited_texture(v, moved, f, uv, rgb, light)
    delta = np.asarray(result, dtype=float) - rgb
    assert delta.min() < -1 and delta.max() > 1
    assert np.count_nonzero(np.any(delta, axis=2)) < 0.075 * rgb.shape[0] * rgb.shape[1]
    np.testing.assert_array_equal(edited_texture(v, moved, f, uv, rgb, [0, 0, 0]), rgb)


def test_upgrading_an_old_model_copies_labels_and_preserves_the_original(tmp_path, monkeypatch):
    import json
    from backend import storage
    from backend.app import upgrade_tools
    from uuid import uuid4

    monkeypatch.setattr(storage, "ROOT", tmp_path)
    sid, ident = uuid4().hex, uuid4().hex
    mid = sid + "-" + ident
    old = tmp_path / sid / "models" / ident
    (old / "sources").mkdir(parents=True)
    v, f, uv = template()
    np.savez(old / "model.npz", vertices=v, faces=f, uv=uv)
    Image.new("RGB", (128, 128), (143, 101, 88)).save(old / "texture.png")
    (old / "original.glb").write_bytes(b"prior immutable model")
    storage.write_json(old / "manifest.json", {"id": mid, "deformation_version": 2})
    storage.write_json(old / "labels.json", {"radii": {"hump": 1.3}})
    storage.write_json(tmp_path / sid / "session.json", {"model_id": mid})
    next_id = upgrade_tools(mid)["id"]
    assert next_id != mid and upgrade_tools(mid)["id"] == next_id
    new = storage.model(next_id)
    assert json.loads((new / "manifest.json").read_text())["tool_parent"] == mid
    assert (new / "labels.json").read_bytes() == (old / "labels.json").read_bytes()
    assert storage.read_json(tmp_path / sid / "session.json")["model_id"] == next_id
    assert (old / "original.glb").read_bytes() == b"prior immutable model"
    assert (new / "original.glb").read_bytes()[:4] == b"glTF"
