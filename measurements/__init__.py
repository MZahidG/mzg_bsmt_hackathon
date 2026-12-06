"""Distances and angles in the rest face's anatomical frame."""

import numpy as np
from anatomy import frame, unit


def measure(rest, vertices, marks, *, apertures=None):
    x, y, z, origin = frame(rest)
    definitions = [
        ("nasofrontal", "Alın–burun açısı", "°", ["glabella", "nasion", "dorsum"]),
        ("nasolabial", "Burun–dudak açısı", "°", ["columella", "subnasale", "upper_lip"]),
        ("projection", "Uç projeksiyonu", "mm", ["subnasale", "pronasale"]),
        ("length", "Burun uzunluğu", "mm", ["nasion", "pronasale"]),
        ("width", "Kanat tabanı genişliği", "mm", ["alare_right", "alare_left"]),
        ("columella_segment", "Kolumella · taban–orta nokta", "mm", ["subnasale", "columella"]),
        ("bridge", "Burun sırtı genişliği", "mm", ["sidewall_right", "sidewall_left"]),
        ("asymmetry", "Kanatlar arası simetri farkı", "mm", ["alare_right", "alare_left"]),
        ("tip_lateral", "Uç konumu · orta çizgiden sapma", "mm", ["pronasale"]),
        ("tip_vertical", "Uç konumu · göz düzleminden yükseklik", "mm", ["pronasale"]),
        ("midline", "Yüz orta çizgisi uzunluğu", "mm", ["forehead", "chin"]),
    ]

    reference_views = {
        "nasofrontal": "right90",
        "nasolabial": "right90",
        "projection": "right90",
        "length": "right90",
        "columella_segment": "bottom",
        "width": "bottom",
    }

    def values(v):
        result = {}
        for key, label, unit_name, names in definitions:
            pts = [v[marks[n]] for n in names]
            if unit_name == "°":
                a, b, c = pts
                u, t = a - b, c - b
                u, t = u - x * (u @ x), t - x * (t @ x)
                value = np.rad2deg(np.arccos(np.clip(unit(u) @ unit(t), -1, 1)))
            elif key == "projection":
                value = (pts[1] - pts[0]) @ z
            elif key in ("width", "bridge"):
                value = abs((pts[1] - pts[0]) @ x)
            elif key == "asymmetry":
                value = abs(abs((pts[0] - origin) @ x) - abs((pts[1] - origin) @ x))
            elif key in ("tip_lateral", "tip_vertical"):
                value = (pts[0] - origin) @ (x if key == "tip_lateral" else y)
            else:
                value = np.linalg.norm(pts[1] - pts[0])
            result[key] = float(value)
        return result

    result = dict(
        before=values(rest),
        after=values(vertices),
        definitions=[
            dict(key=k, label=l, unit=u, vertices=[marks[n] for n in ns], view=reference_views.get(k, "front"))
            for k, l, u, ns in definitions
        ],
    )
    for side, (ids, bary) in (apertures or {}).items():
        key = f"nostril_length_{side}"
        label = "Sağ" if side == "right" else "Sol"
        result["definitions"].append(dict(
            key=key, label=f"{label} burun deliği uzunluğu", unit="mm", view="bottom", vertices=[],
            samples=[dict(vertices=i.tolist(), weights=b.tolist()) for i, b in zip(ids, bary)],
        ))
        for name, surface in (("before", rest), ("after", vertices)):
            a, b = np.einsum("ki,kij->kj", bary, surface[ids])
            result[name][key] = float(np.linalg.norm(b - a))
    return result
