"""Portable, offscreen six-angle renders from the same registered textured meshes."""

import io
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFont, ImageDraw
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from texture.atlas import raster_fragments

ANGLES = [
    ("Ön", 0, 0),
    ("Sağ çapraz", -45, 0),
    ("Sağ profil", -90, 0),
    ("Sol çapraz", 45, 0),
    ("Sol profil", 90, 0),
    ("Alt", 0, np.rad2deg(np.arctan2(-0.935, 0.355))),
]
DISCLAIMER = "Bu uygulama görsel simülasyon amacıyla geliştirilmiştir. Tıbbi teşhis, cerrahi planlama doğruluğu veya ameliyat sonucu garantisi sağlamaz."


@lru_cache(maxsize=1)
def fonts():
    paths = [
        (
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        ),
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ),
        ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ]
    for regular, bold in paths:
        if Path(regular).exists() and Path(bold).exists():
            pdfmetrics.registerFont(TTFont("RhinoText", regular))
            pdfmetrics.registerFont(TTFont("RhinoBold", bold))
            return regular, bold
    from reportlab import __file__ as rlfile

    folder = Path(rlfile).parent / "fonts"
    pdfmetrics.registerFont(TTFont("RhinoText", folder / "Vera.ttf"))
    pdfmetrics.registerFont(TTFont("RhinoBold", folder / "VeraBd.ttf"))
    return str(folder / "Vera.ttf"), str(folder / "VeraBd.ttf")


def render(base, v, faces, uv, atlas, yaw, pitch, size=(240, 252)):
    w, h = size[0] * 2, size[1] * 2
    # Orthographic cameras share the original subject bounds for identical framing.
    a, b = np.deg2rad([yaw, pitch])
    direction = np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
    right = np.array([np.cos(a), 0.0, -np.sin(a)])
    up = np.cross(direction, right)
    rest = base @ np.array([right, up]).T
    extent = np.ptp(rest, axis=0)
    scale = 0.90 * min(w / max(extent[0], 1), h / max(extent[1], 1))
    origin = (rest.max(axis=0) + rest.min(axis=0)) / 2
    screen = (v @ np.array([right, up]).T - origin) * [scale, -scale] + [w / 2, h / 2]
    depth = v @ direction
    buf = np.full((h, w), -np.inf, dtype=np.float32)
    texture_xy = np.full((h, w, 2), -1, dtype=np.float32)
    coords = uv * [atlas.shape[1] - 1, -(atlas.shape[0] - 1)] + [0, atlas.shape[0] - 1]
    for ids in faces:
        px = screen[ids]
        # Consistent outward winding, back triangles cannot be first visible.
        if (px[1, 0] - px[0, 0]) * (px[2, 1] - px[0, 1]) - (px[2, 0] - px[0, 0]) * (
            px[1, 1] - px[0, 1]
        ) >= 0:
            continue
        frag = raster_fragments(px, buf.shape)
        if frag is None:
            continue
        box, q, r, mask = frag
        z0, z1, z2 = depth[ids]
        z = z0 + (z1 - z0) * q + (z2 - z0) * r
        valid = mask & (z > buf[box])
        if not valid.any():
            continue
        a, b, c = coords[ids]
        texture_xy[box][valid] = a + q[valid, None] * (b - a) + r[valid, None] * (c - a)
        buf[box][valid] = z[valid]
    shaded = cv2.remap(atlas, texture_xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    shaded[~np.isfinite(buf)] = [32, 39, 47]
    return Image.fromarray(cv2.resize(shaded, size, interpolation=cv2.INTER_AREA))


def board(base, edited, faces, uv, texture, edited_atlas=None):
    regular, bold = fonts()
    with Image.open(texture) as source:
        atlas = np.array(source.convert("RGB"))
    result = Image.new("RGB", (6 * 240, 570), "#151c23")
    draw = ImageDraw.Draw(result)
    title = ImageFont.truetype(bold, 18)
    small = ImageFont.truetype(regular, 14)
    for i, (label, yaw, pitch) in enumerate(ANGLES):
        draw.text((i * 240 + 8, 7), label, font=title, fill="white")
        for n, mesh in enumerate((base, edited)):
            y = 32 + n * 269
            photo = edited_atlas if n == 1 and edited_atlas is not None else atlas
            result.paste(render(base, mesh, faces, uv, photo, yaw, pitch), (i * 240, y))
            draw.text(
                (i * 240 + 8, y + 232),
                "ÖNCE" if n == 0 else "SONRA",
                fill="white",
                font=small,
                stroke_width=2,
                stroke_fill="#263039",
            )
    return result


def pdf(report, measures, directory, base, edited, faces, uv, edited_atlas=None):
    image = board(base, edited, faces, uv, directory / "texture.png", edited_atlas)
    data = io.BytesIO()
    c = Canvas(data, pagesize=landscape(A4))
    w, h = landscape(A4)
    c.setTitle("RHINOVA AI | Simülasyon değerlendirmesi")
    c.setFillColor(colors.HexColor("#18393c"))
    c.setFont("RhinoBold", 21)
    c.drawString(34, h - 41, "RHINOVA AI   /   Simülasyon değerlendirmesi")
    c.setFont("RhinoText", 10)
    c.drawString(
        35,
        h - 63,
        f"{report['scenario'][:44]}    ·    {report['engine']}    ·    {report['calibration']['label']}    ·    {report['seconds']:.2f} sn",
    )
    bw = w - 70
    bh = bw * image.height / image.width
    c.drawImage(ImageReader(image), 35, h - 80 - bh, bw, bh)
    y = h - 105 - bh
    rows_per_column = (len(measures["definitions"]) + 1) // 2
    for i, item in enumerate(measures["definitions"]):
        col, row = divmod(i, rows_per_column)
        x = 35 + col * 385
        val = f"{measures['before'][item['key']]:.1f}  →  {measures['after'][item['key']]:.1f} {item['unit']}"
        c.setFont("RhinoText", 9)
        c.drawString(x, y - 18 * row, item["label"])
        c.drawRightString(x + 345, y - 18 * row, val)
    c.setFont("RhinoText", 8)
    c.drawString(
        35, 50, "Kafa arkası ve saç örtüsü tahminidir. Biyometrik doğruluk için referans tarama gerekir."
    )
    c.drawString(35, 35, DISCLAIMER)
    c.showPage()
    c.save()
    return data.getvalue()
