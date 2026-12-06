from functools import lru_cache
import numpy as np
from anatomy import LANDMARKS, anchors
from deformation import fields, deform, safe_fraction, detail_driver
from geometry.surface import uv_seam_pairs
from geometry.nostrils import ring_samples
from .storage import read_json, sources


@lru_cache(maxsize=6)
def _components(directory, label_version):
    with np.load(directory / "model.npz", allow_pickle=False) as data:
        vertices, faces, uv = (data[k] for k in ("vertices", "faces", "uv"))
        confidence = data.get("confidence", np.ones(len(vertices)))
        driver = detail_driver(data)
    edits = read_json(directory / "labels.json") if label_version else {}
    meta = read_json(directory / "manifest.json")
    marks = anchors(edits.get("landmarks"), len(vertices))
    return (
        vertices,
        faces,
        uv,
        confidence,
        marks,
        fields(
            vertices,
            faces,
            marks,
            edits.get("radii"),
            edits.get("ridge"),
            edits.get("brushes"),
            driver,
            version=meta.get("deformation_version", 1),
            uv=uv,
            nostrils=meta.get("nostrils"),
        ),
    )


def components(directory):
    path = directory / "labels.json"
    return _components(directory, path.stat().st_mtime_ns if path.exists() else 0)


@lru_cache(maxsize=12)
def aperture_endpoints(directory):
    """Track the same two ends of each resting rim through every edit."""
    meta = read_json(directory / "manifest.json")
    if meta.get("deformation_version", 1) < 5 or not meta.get("nostrils"):
        return {}
    v, f, uv, *_ = components(directory)
    facial = f[f.max(axis=1) < meta.get("geometry_counts", {}).get("face_vertices", len(v))]
    endpoints = {}
    for side, opening in meta["nostrils"].items():
        if not all(k in opening for k in ("center_uv", "footprint_axes", "radii_reference_texels")):
            continue
        try:
            ids, bary = ring_samples(uv, facial, opening)
        except ValueError:
            continue
        rim = np.einsum("ki,kij->kj", bary, v[ids])
        squared_distance = np.sum((rim[:, None] - rim[None, :]) ** 2, axis=2)
        pair = list(np.unravel_index(squared_distance.argmax(), squared_distance.shape))
        endpoints[side] = ids[pair], bary[pair]
    return endpoints


def payload(directory, mid):
    from deformation import DEFORMATION_VERSION
    from reconstruction.capture import CAPTURE_VERSION
    from texture.views import PHOTO_TEXTURE_VERSION

    v, f, uv, conf, marks, tools = components(directory)
    meta = read_json(directory / "manifest.json")
    meta["capture_update_available"] = (
        (meta.get("capture_fit") or {}).get("version", 0) < CAPTURE_VERSION
        or meta.get("photo_texture_version", 0) < PHOTO_TEXTURE_VERSION
        or meta.get("deformation_version", 1) < DEFORMATION_VERSION
    )
    base = "/api/models/" + mid
    if meta.get("photo_views"):
        meta["photo_views"] = [{**view, "url": base + "/appearance/" + view["slot"]} for view in meta["photo_views"]]
    if meta.get("photo_views") and (directory / "view-coverage.png").is_file():
        meta["photo_view_coverage"] = base + "/appearance/coverage"
    if (directory / "view-lining.png").is_file():
        meta["lining_mask_url"] = base + "/appearance/lining"
    items = sources(directory / "sources", base + "/sources")
    for item in items:
        path = directory / "sources" / item["slot"] / "observation.npz"
        if path.exists():
            with np.load(path) as data:
                item["landmarks"] = data["landmarks"][:468, :2].round(6).tolist()
    edits = read_json(directory / "labels.json") if (directory / "labels.json").exists() else {}
    return dict(
        id=mid,
        manual_mask=(directory / "labels.json").exists(),
        geometry_guard=bool(meta.get("nostrils")) or (directory / "labels.json").exists(),
        vertices=v.tolist(),
        faces=f.tolist(),
        uv=uv.tolist(),
        uv_seam_pairs=uv_seam_pairs(v, uv).tolist(),
        confidence=conf.tolist(),
        texture_url=base + "/texture",
        landmarks=marks,
        default_landmarks=LANDMARKS,
        tools=tools,
        sources=items,
        meta=meta,
        brushes=edits.get("brushes", {}),
        radii=edits.get("radii", {}),
        ridge=edits.get("ridge", []),
        photo_points=edits.get("photo_points", []),
    )


def edited_surface(directory, parameters, sides):
    v, f, uv, _, marks, tools = components(directory)
    edited = deform(v, tools, parameters, sides)
    meta = read_json(directory / "manifest.json")
    guarded = (directory / "labels.json").exists() or bool(meta.get("nostrils"))
    factor = safe_fraction(v, edited, f, version=meta.get("deformation_version", 1)) if guarded else 1.0
    if factor < 1:
        edited = v + (edited - v) * factor
    return v, f, uv, marks, tools, edited, factor
