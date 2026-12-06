"""Finite-support geodesic deformations in model millimetres. Each pass starts at rest."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from anatomy import frame, unit

# id, title, min/max, unit, camera, centre(s), support radius in template mm
TOOLS = [
    ("hump", "Burun sırtı kemeri", -8, 2.8, "mm", "right90", ("rhinion", "dorsum"), 21),
    ("projection", "Burun ucu çıkıklığı", -4, 4, "mm", "right90", ("pronasale",), 26),
    ("rotation", "Burun ucu kalkıklığı", -15, 15, "°", "right90", ("pronasale",), 33),
    ("tip_width", "Burun ucu genişliği", -3, 1, "mm", "front", ("tip_right", "tip_left"), 16),
    ("base_width", "Kanat tabanı genişliği", -4, 2, "mm", "bottom", ("alare_right", "alare_left"), 21),
    (
        "bridge_width",
        "Burun sırtı genişliği",
        -2,
        2,
        "mm",
        "front",
        ("sidewall_right", "sidewall_left"),
        22,
    ),
    ("root", "Burun kökü", -3, 3, "mm", "right90", ("nasion",), 23),
    ("length", "Burun uzunluğu", -5, 5, "mm", "right90", ("pronasale",), 35),
    ("columella", "Delikler arası köprü", -3, 3, "mm", "bottom", ("columella",), 17),
    ("flare", "Kanat açıklığı", -2, 2, "mm", "bottom", ("nostril_right", "nostril_left"), 16),
    (
        "straighten",
        "Eğrilik düzeltme",
        0,
        100,
        "%",
        "front",
        ("nasion", "rhinion", "dorsum", "supratip", "pronasale", "columella"),
        21,
    ),
    ("supratip", "Uç üstü çukurluğu", -2, 2, "mm", "right45", ("supratip",), 18),
]
TOOL_IDS = {row[0] for row in TOOLS}
DEFORMATION_VERSION = 11


def falloff(distance, radius):
    t = np.clip(distance / radius, 0, 1)
    return (1 - t) ** 2 * (1 + 2 * t)


def paint(weights, strokes, graph):
    values = weights.copy()
    for stroke in strokes:
        # Dijkstra stops outside the brush radius, including at UV-island boundaries.
        d = dijkstra(graph, directed=False, indices=stroke["vertex"], limit=stroke["mm"])
        alpha = abs(stroke["strength"]) * falloff(d, stroke["mm"])
        target = 1.0 if stroke["strength"] > 0 else 0.0
        values += (target - values) * alpha
    return values


def detail_driver(data):
    if "detail_parents" in data:
        return int(data["detail_driver_count"]), data["detail_parents"], data["detail_level_counts"]
    return None


def _coupled_field(key, vertices, marks, distances, radius, ridge, version):
    if key in ("projection", "rotation", "length", "columella"):
        from .tip import tip_field

        # v11: projection moves the tip only; the dorsum and its hump stay where they are.
        return tip_field(key, vertices, marks, distances, radius, still_dorsum=key == "projection" and version >= 11)
    if key in ("hump", "root", "bridge_width", "supratip"):
        from .dorsum import dorsal_basis

        basis = dorsal_basis(
            key, vertices, marks, distances, radius, ridge, basal_coupling=version >= 4,
            mobile_strut=version >= 5, version=version,
        )
        return {"basis": basis}
    from .alar import alar_basis

    return {"basis": alar_basis(key, vertices, marks, distances, radius, ridge)}


def _paint_basis(basis, strokes, graph, ids, distances, bilateral):
    # Retain each vertex's anatomical travel direction while painting amplitude.
    # Outside the natural support, extend the closest primary handle's direction.
    magnitude = np.linalg.norm(basis, axis=1)
    scale = 0.5 if bilateral else np.max(magnitude)
    if scale < 1e-9:
        return basis
    direction = basis / np.maximum(magnitude[:, None], 1e-12)
    empty = magnitude < 1e-9
    nearest = np.asarray(ids)[np.argmin([distances[i][empty] for i in ids], axis=0)]
    direction[empty] = direction[nearest]
    return direction * (scale * paint(magnitude / scale, strokes, graph))[:, None]


def fields(
    vertices, faces, marks, radii=None, ridge=None, brushes=None, driver=None, *,
    version=DEFORMATION_VERSION, uv=None, nostrils=None,
):
    v = np.asarray(vertices, dtype=float)
    x, y, z, origin = frame(v)
    edges = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    lengths = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
    graph = coo_matrix((lengths, (edges[:, 0], edges[:, 1])), shape=(len(v), len(v))).tocsr()
    centers = sorted(set(marks.values()) | set(ridge or []))
    table = dijkstra(graph, directed=False, indices=centers)
    distances = dict(zip(centers, table))
    size = np.clip(np.linalg.norm(v[263] - v[33]) / 89.0, 0.55, 1.7)
    lateral = (v - origin) @ x
    side_weights = np.clip(0.5 + lateral / (8 * size), 0, 1)
    if version >= 2:
        side_weights = side_weights**2 * (3 - 2 * side_weights)
    modes = None
    fine_motion = {}
    if version >= 5 and nostrils and uv is not None:
        from .aperture import aperture_modes, aperture_response

        face_count = driver[0] + len(driver[1]) if driver else len(v)
        modes, footprint_radius = aperture_modes(v, faces, uv, nostrils, face_count, z)
    result = []
    for key, label, low, high, units, view, names, radius in TOOLS:
        ids = [marks[name] for name in names]
        if ridge and key in ("hump", "straighten"):
            ids = ridge
        rad = radius * size * (radii or {}).get(key, 1)
        d = np.array([distances[i] for i in ids])
        supports = falloff(d, rad)
        w = supports.max(axis=0)
        if version >= 2 and key in ("hump", "straighten"):
            # Smooth union retains full motion at every anchor and zero outside the region.
            w = 1 - np.prod(1 - supports, axis=0)
        item = dict(
            id=key,
            label=label,
            min=low,
            max=high,
            step=1 if units in ("%", "°") else 0.1,
            unit=units,
            view=view,
            region=names[0],
            bilateral=len(names) == 2 and key != "hump",
            side_weights=side_weights.round(6).tolist(),
        )
        strokes = (brushes or {}).get(key, [])
        if version >= 3:
            if item["bilateral"]:
                width = lateral[ids[1]] - lateral[ids[0]]
                if abs(width) > 1e-6:
                    t = np.clip(2 * (lateral - lateral[ids].mean()) / width + 0.5, 0, 1)
                    item["side_weights"] = (t * t * (3 - 2 * t)).round(7).tolist()
            response = _coupled_field(key, v, marks, distances, rad, ridge, version)
            if key == "hump" and version >= 7 and not ridge:
                from anatomy import LANDMARKS
                from .dorsum import fit_hump_field

                if all(marks[name] == LANDMARKS[name] for name in ("rhinion", "dorsum")):
                    tip_move = None
                    if version >= 9:
                        # The vertical lobule turn fields() adds below (abs_basis, knee lift),
                        # at slide_end, so the slope is fitted against the final tip pose.
                        from .dorsum import HUMP_V8, HUMP_V9
                        from .tip import tip_field

                        rot_rad = 33 * size * (radii or {}).get("rotation", 1)
                        weights = tip_field("rotation", v, marks, distances, rot_rad)["weights"]
                        lever = np.cross(-x, v - v[marks["subnasale"]]) @ y
                        turn = HUMP_V8["tilt_per_abs_mm"] * abs(HUMP_V9["slide_end"])
                        turn += HUMP_V9["slide_tip_deg"] * (HUMP_V9["knee"] - HUMP_V9["slide_end"])
                        tip_move = (np.deg2rad(turn) * weights * lever)[:, None] * y
                        # Below the knee the tip also loses projection, along the projection
                        # tool's own field, reaching slide_deproject mm at slide_end.
                        proj_rad = 26 * size * (radii or {}).get("projection", 1)
                        deproject = tip_field("projection", v, marks, distances, proj_rad)["basis"]
                        deproject = deproject * HUMP_V9["slide_deproject"]
                        tip_move = tip_move - deproject
                    fitted = fit_hump_field(response["basis"], v, edges, marks, rad, version, tip_move)
                    if isinstance(fitted, tuple):
                        # v9: straight bridge at the knee, then the ski-slope field below it.
                        from .dorsum import HUMP_V9

                        response["basis"], response["knee_basis"] = fitted
                        span = HUMP_V9["knee"] - HUMP_V9["slide_end"]
                        response["knee_basis"] = response["knee_basis"] + deproject / span
                        item["knee"] = HUMP_V9["knee"]
                    else:
                        response["basis"] = fitted
            if modes is not None:
                gain = min(1, (radii or {}).get(key, 1))
                if key == "hump":
                    reach = min(distances[i][marks["pronasale"]] for i in ids)
                    gain *= falloff(max(0, reach / rad - 1.30), 1.15)
                    if version >= 8:
                        from .dorsum import HUMP_V8

                        gain *= HUMP_V8["aperture"]
                addition = aperture_response(modes, key, gain)
                if addition is not None:
                    # Preserve explicit dimensions and pinned basal insertions, including
                    # edited landmarks which may lie inside the fitted opening.
                    fixed = set(ids) | {marks[n] for n in ("subnasale", "alare_left", "alare_right", "upper_lip")}
                    clearance = np.minimum.reduce([np.linalg.norm(v - v[i], axis=1) for i in fixed])
                    addition *= (1 - falloff(clearance, 2.5 * size))[:, None]
                    if key == "projection" and version >= 11:
                        # v11: the rim strain follows the moving lobule only. Where the tip
                        # field is still (alar base, cheek) nothing moves, so thin alar-base
                        # triangles are not sheared and the full slider range stays usable.
                        reach = np.clip(np.linalg.norm(response["basis"], axis=1) / 0.1, 0, 1)
                        addition *= (reach * reach * (3 - 2 * reach))[:, None]
                    if strokes:
                        response["basis"] += addition
                    else:
                        fine_motion[key] = addition
            if key == "rotation":
                # Rotate the already edited lobule around its current attachment.
                # A projected or lengthened tip travels on a correspondingly larger arc.
                item["pivot_index"] = marks["subnasale"]
            if strokes:
                if "weights" in response:
                    response["weights"] = paint(response["weights"], strokes, graph)
                else:
                    response["basis"] = _paint_basis(
                        response["basis"], strokes, graph, ids, distances, item["bilateral"]
                    )
            item.update({k: np.asarray(val).round(7).tolist() for k, val in response.items()})
            result.append(item)
            continue
        if strokes and not item["bilateral"]:
            w = paint(w, strokes, graph)
        direction = z
        if item["bilateral"]:
            # Smoothly separates opposite influences; the two anchors share the total requested width change.
            delta = falloff(d[1], rad) - falloff(d[0], rad)
            magnitude = max(float(abs(delta[ids[1]])), 1e-6)
            signed = delta / magnitude
            if strokes:
                midpoint = lateral[ids].mean()
                sign = np.where(
                    abs(signed) > 1e-7,
                    np.sign(signed),
                    np.clip((lateral - midpoint) / (3 * size), -1, 1),
                )
                signed = sign * paint(abs(signed), strokes, graph)
            basis = 0.5 * signed[:, None] * x
        elif key == "rotation":
            item.update(
                axis=(-x).tolist(), pivot=v[marks["subnasale"]].tolist(), weights=w.round(7).tolist()
            )
        elif key == "straighten":
            # Near each centreline point, translate its neighbours by that ridge's offset.
            if version >= 2:
                # Interpolate along the patient's own ridge instead of snapping
                # neighbouring vertices to a different anchor's lateral offset.
                influence = supports / np.maximum(d, 1e-7) ** 2
                offset = lateral[ids] @ influence / np.maximum(influence.sum(axis=0), 1e-30)
            else:
                nearest = np.argmin(d, axis=0)
                offset = lateral[np.asarray(ids)[nearest]]
            basis = (-w * offset / 100.0)[:, None] * x
        else:
            if key == "length":
                direction = unit(v[marks["pronasale"]] - v[marks["nasion"]])
            elif key == "columella":
                direction = -y
            elif key == "supratip":
                direction = -z
            basis = w[:, None] * direction
        if key != "rotation":
            item["basis"] = basis.round(7).tolist()
        result.append(item)
    if version >= 8:
        # A larger or a reduced hump both lower the lobule (smaller nasolabial angle). Only the
        # vertical part of a small turn about the subnasale is used, so the tip's projection is
        # kept and the dorsum runs into the tip without a forward kick. Applied per |hump mm|.
        from .dorsum import HUMP_V8

        hump = next(t for t in result if t["id"] == "hump")
        turn = next(t for t in result if t["id"] == "rotation")
        pivot = v[turn["pivot_index"]] if "pivot_index" in turn else np.asarray(turn["pivot"])
        lever = np.cross(np.asarray(turn["axis"]), v - pivot) @ y
        drop = np.deg2rad(HUMP_V8["tilt_per_abs_mm"]) * np.asarray(turn["weights"]) * lever
        hump["abs_basis"] = (drop[:, None] * y).round(7).tolist()
        if "knee_basis" in hump:
            # v9 ski slope: below the knee the lobule turns up (larger nasolabial angle), the
            # same vertical-only turn, so projection is still kept. Per slider mm below the knee.
            from .dorsum import HUMP_V9

            lift = np.deg2rad(HUMP_V9["slide_tip_deg"]) * np.asarray(turn["weights"]) * lever
            hump["knee_basis"] = (np.asarray(hump["knee_basis"]) - lift[:, None] * y).round(7).tolist()
    if version >= 10:
        # The tip rotation slider reads in mm of vertical tip travel instead of degrees,
        # and below zero adds a soft hump that grows with the drop of the tip.
        from .tip import ROTATION_V10

        turn = next(t for t in result if t["id"] == "rotation")
        hump = next(t for t in result if t["id"] == "hump")
        apex = marks["pronasale"]
        axis = np.asarray(turn["axis"])
        rel = v[apex] - v[turn["pivot_index"]]
        weight = float(np.asarray(turn["weights"])[apex])
        limit = ROTATION_V10["range_mm"]
        turn.update(min=-limit, max=limit, unit="mm", step=0.1)

        def rise(angle):
            turned = rel * np.cos(angle) + np.cross(axis, rel) * np.sin(angle)
            turned = turned + axis * (axis @ rel) * (1 - np.cos(angle))
            return (turned - rel) @ y

        # The tip travels on an arc: calibrate each half so the slider ends are exactly
        # +-limit mm of vertical pronasale travel (linear in between, as before).
        per_unit = []
        for target in (-limit, limit):
            lo, hi = sorted((0.0, np.sign(target * rise(0.05)) * np.deg2rad(60)))
            ok = weight > 1e-3 and abs(rise(0.05)) > 1e-6 and (rise(lo) - target) * (rise(hi) - target) < 0
            for _ in range(60 if ok else 0):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if (rise(lo) - target) * (rise(mid) - target) > 0 else (lo, mid)
            per_unit.append(0.5 * (lo + hi) / (weight * target) if ok else np.deg2rad(1.0))
        turn["angle_per_unit"] = float(per_unit[1])
        turn["angle_per_unit_low"] = float(per_unit[0])
        turn["lift_axis"] = y.tolist()
        power = ROTATION_V10["hump_power"]
        turn["drop_power"] = power
        scale = ROTATION_V10["hump_mm"] / limit**power
        turn["drop_basis"] = (np.asarray(hump["basis"]) * scale).round(7).tolist()
    if driver is not None and (version >= 2 or not brushes):
        first, parents, levels = driver
        end = first + len(parents)
        manual_centers = set(marks.values()) | set(ridge or [])
        if not any(first <= i < end for i in manual_centers):
            # The extra alar triangles subdivide the original deformation field.
            # Interpolating each layer avoids abrupt geodesic weights on tiny
            # rim triangles while preserving exact motions at semantic points.
            for tool in result:
                if (brushes or {}).get(tool["id"]):
                    continue
                for key in ("basis", "weights", "side_weights", "abs_basis", "knee_basis", "drop_basis"):
                    if key not in tool:
                        continue
                    values = np.asarray(tool[key])
                    pos = 0
                    for count in levels:
                        after = pos + count
                        values[first + pos : first + after] = values[parents[pos:after]].mean(axis=1)
                        pos = after
                    tool[key] = values.round(7).tolist()
    for tool in result:
        if tool["id"] in fine_motion:
            # Subdivision transports the broad facial field. The local strain uses
            # each final vertex's recessed rest position, including the deepest cap.
            tool["basis"] = (np.asarray(tool["basis"]) + fine_motion[tool["id"]]).round(7).tolist()
    if version >= 6 and modes is not None:
        from .aperture import transport_wall_fields

        transport_wall_fields(v, footprint_radius, centers, size, result, brushes)
    return result


def deform(vertices, tools, parameters=None, sides=None):
    p, sides = parameters or {}, sides or {}
    if (
        set(p) - TOOL_IDS
        or set(sides) - TOOL_IDS
        or any(s not in ("both", "left", "right") for s in sides.values())
    ):
        raise ValueError("Geçersiz düzenleme aracı veya taraf.")
    v = np.asarray(vertices, dtype=float)
    out = v.copy()
    # Composing translations before rotation keeps the result independent of slider order.
    ordered_tools = sorted(tools, key=lambda t: "pivot_index" in t)
    for tool in ordered_tools:
        key = tool["id"]
        value = float(p.get(key, 0))
        if not np.isfinite(value) or not tool["min"] <= value <= tool["max"]:
            raise ValueError("Araç değeri izin verilen aralık dışında: " + tool["label"])
        if not value:
            continue
        side = sides.get(key, "both")
        factor = np.ones(len(v)) if side == "both" else np.array(tool["side_weights"])
        if side == "right":
            factor = 1 - factor
        if tool["bilateral"] and side != "both":
            factor *= 2
        if key == "rotation":
            axis = np.array(tool["axis"])
            relative = out - out[tool["pivot_index"]] if "pivot_index" in tool else v - np.array(tool["pivot"])
            per_unit = tool.get("angle_per_unit", np.deg2rad(1.0))
            if value < 0:
                per_unit = tool.get("angle_per_unit_low", per_unit)
            angle = value * per_unit * np.asarray(tool["weights"]) * factor
            radial = relative - np.outer(relative @ axis, axis)
            turn = radial * (np.cos(angle) - 1)[:, None] + np.cross(axis, relative) * np.sin(angle)[:, None]
            if "lift_axis" in tool:
                # v10: only the vertical part of the turn, so the tip keeps its projection. A tip
                # retreating as it lifts would leave the dorsum standing out as a hump.
                lift = np.array(tool["lift_axis"])
                turn = np.outer(turn @ lift, lift)
            out += turn
            if "drop_basis" in tool and value < 0:
                # v10: a dropping tip brings out a soft hump, growing as (-value)^drop_power.
                out += np.array(tool["drop_basis"]) * ((-value) ** tool["drop_power"] * factor)[:, None]
        else:
            if "knee_basis" in tool:
                # v9 hump: the arc field stops at the straight bridge, the slope field continues.
                knee = tool["knee"]
                out += np.array(tool["basis"]) * (max(value, knee) * factor)[:, None]
                out += np.array(tool["knee_basis"]) * (min(value - knee, 0) * factor)[:, None]
            else:
                out += np.array(tool["basis"]) * (value * factor)[:, None]
            if "abs_basis" in tool:
                out += np.array(tool["abs_basis"]) * (abs(value) * factor)[:, None]
    return out


def safe_fraction(rest, target, faces, *, version=2):
    """Limit displacement along its full path to eight percent of rest signed triangle area."""
    if version >= 2:
        rest = np.asarray(rest, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        moving = np.any(target != rest, axis=1)
        faces = faces[moving[faces].any(axis=1)]
        if not len(faces):
            return 1.0
    original = rest[faces]
    delta = (target - rest)[faces]
    a = original[:, 1] - original[:, 0]
    b = original[:, 2] - original[:, 0]
    da = delta[:, 1] - delta[:, 0]
    db = delta[:, 2] - delta[:, 0]
    n = np.cross(a, b)
    minimum = 0.08 * np.sum(n * n, axis=1)
    if version >= 2:
        # c + b*t + a*t² is signed projected area above the threshold.
        # 2c/(sqrt(discriminant)-b) is its downward-crossing root. This
        # also catches a triangle which flips twice before the endpoint.
        constant = 0.92 * np.sum(n * n, axis=1)
        linear = np.sum(n * (np.cross(da, b) + np.cross(a, db)), axis=1)
        quadratic = np.sum(n * np.cross(da, db), axis=1)
        discriminant = linear * linear - 4 * quadratic * constant
        denominator = np.sqrt(np.maximum(discriminant, 0)) - linear
        limited = (discriminant > 0) & (denominator > 2 * constant)
        if np.any(limited):
            return float(np.min(2 * constant[limited] / denominator[limited])) * (1 - 1e-6)
        return 1.0
    for step in range(9):
        factor = 2.0 ** (-step)
        current = np.cross(a + factor * da, b + factor * db)
        if np.all(np.sum(n * current, axis=1) >= minimum):
            return factor
    return 0.0
