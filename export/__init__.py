import csv
import io
import json
import zipfile
import numpy as np
from PIL import Image
import trimesh
from trimesh.visual.texture import TextureVisuals
from trimesh.visual.material import PBRMaterial
from geometry.surface import shading_normals


def glb(vertices, faces, uv, texture, *, photographic=False):
    vertices, faces, uv = np.asarray(vertices), np.asarray(faces), np.asarray(uv)
    if isinstance(texture, np.ndarray):
        image = Image.fromarray(texture)
    else:
        with Image.open(texture) as img:
            image = img.copy()
    material = PBRMaterial(
        name="Fotoğraf dokusu",
        baseColorTexture=image,
        metallicFactor=0.0,
        roughnessFactor=1.0,
        doubleSided=True,
    )
    mesh = trimesh.Trimesh(
        vertices=vertices * 0.001,
        faces=faces,
        vertex_normals=shading_normals(vertices, faces, uv),
        visual=TextureVisuals(uv=uv, material=material),
        process=False,
    )

    def use_photographic_material(tree):
        tree.setdefault("extensionsUsed", []).append("KHR_materials_unlit")
        tree["materials"][0].setdefault("extensions", {})["KHR_materials_unlit"] = {}

    return mesh.export(
        file_type="glb",
        include_normals=True,
        tree_postprocessor=use_photographic_material if photographic else None,
    )


def export_data(fmt, directory, base, edited, faces, uv, report, measures):
    photographic = report.get("deformation_version", 1) >= 3 or report.get("photo_texture_version", 0) > 0
    source_texture = directory / "texture.png"
    revised = None
    if (
        photographic
        and fmt in ("glb", "obj", "board", "png", "pdf")
        and not np.array_equal(base, edited)
    ):
        from texture.relight import edited_texture

        light = json.loads((directory / "manifest.json").read_text()).get("photo_light")
        with Image.open(source_texture) as texture:
            revised = edited_texture(base, edited, faces, uv, np.asarray(texture.convert("RGB")), light)
    if fmt in ("glb", "original_glb"):
        data = (
            (directory / "original.glb").read_bytes()
            if fmt == "original_glb"
            else glb(
                edited,
                faces,
                uv,
                source_texture if revised is None else revised,
                photographic=photographic,
            )
        )
        return data, "model/gltf-binary", "glb"
    if fmt == "json":
        return (
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False).encode(),
            "application/json",
            "json",
        )
    if fmt == "csv":
        output = io.StringIO()
        w = csv.writer(output)
        w.writerow(["ölçüm", "birim", "önce", "sonra", "ölçek"])
        for item in measures["definitions"]:
            k = item["key"]
            w.writerow(
                [
                    item["label"],
                    item["unit"],
                    round(measures["before"][k], 4),
                    round(measures["after"][k], 4),
                    report["calibration"]["label"],
                ]
            )
        return output.getvalue().encode("utf-8-sig"), "text/csv", "csv"
    if fmt == "obj":
        output = io.StringIO()
        output.write("# RHINOVA AI | units: mm\nmtllib face.mtl\no Head\n")
        np.savetxt(output, edited, fmt="v %.7f %.7f %.7f")
        np.savetxt(output, uv, fmt="vt %.7f %.7f")
        output.write("usemtl Photo\n")
        for a, b, c in faces + 1:
            output.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("face.obj", output.getvalue())
            z.writestr(
                "face.mtl", "newmtl Photo\nKd 1 1 1\nKa 0 0 0\nKs 0 0 0\nd 1\nmap_Kd texture.png\n"
            )
            if revised is None:
                z.write(source_texture, "texture.png")
            else:
                with z.open("texture.png", "w") as png:
                    Image.fromarray(revised).save(png, format="PNG")
        return data.getvalue(), "application/zip", "zip"
    if fmt in ("board", "png"):
        from .report import board, render

        if fmt == "board":
            image = board(base, edited, faces, uv, source_texture, revised)
        else:
            if revised is None:
                with Image.open(source_texture) as texture:
                    revised = np.array(texture)
            image = render(base, edited, faces, uv, revised, 0, 0, (680, 720))
        data = io.BytesIO()
        image.save(data, format="PNG")
        return data.getvalue(), "image/png", "png"
    if fmt == "pdf":
        from .report import pdf

        return (
            pdf(report, measures, directory, base, edited, faces, uv, revised),
            "application/pdf",
            "pdf",
        )
    raise ValueError("Desteklenmeyen dosya biçimi.")
