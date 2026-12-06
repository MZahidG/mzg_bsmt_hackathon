import type { Model, Params, Sides, V3 } from "./types";

/** Each basis is evaluated against the immutable source vertices, exactly as in the exporter. */
type DeformationInput = Pick<Model, "vertices" | "tools"> &
  Partial<Pick<Model, "faces" | "manual_mask" | "geometry_guard">> & {
    meta?: { deformation_version?: number };
  };
const packedRest = new WeakMap<V3[], Float64Array>();
function restPositions(vertices: V3[]) {
  let packed = packedRest.get(vertices);
  if (!packed) {
    packed = new Float64Array(vertices.length * 3);
    vertices.forEach((point, i) => packed!.set(point, 3 * i));
    packedRest.set(vertices, packed);
  }
  return packed;
}
export function deformWithLimit(
  model: DeformationInput,
  params: Params,
  sides: Sides = {},
) {
  const guarded = model.geometry_guard ?? model.manual_mask;
  const rest = restPositions(model.vertices);
  const result = guarded ? rest.slice() : new Float32Array(rest);
  const ordered = model.tools.some((t) => t.pivot_index !== undefined)
    ? [...model.tools].sort((a, b) => Number(a.pivot_index !== undefined) - Number(b.pivot_index !== undefined))
    : model.tools;
  for (const tool of ordered) {
    const raw = params[tool.id] ?? 0;
    if (!Number.isFinite(raw) || raw === 0) continue;
    const value = Math.max(tool.min, Math.min(tool.max, raw));
    const side = sides[tool.id] ?? "both";
    const factor = (i: number) =>
      !tool.side_weights || side === "both"
        ? 1
        : side === "left"
          ? tool.side_weights[i]
          : 1 - tool.side_weights[i];
    if (tool.axis && tool.weights && tool.pivot) {
      const [a, b, c] = tool.axis;
      const pivot = tool.pivot_index === undefined ? tool.pivot : result.subarray(3 * tool.pivot_index, 3 * tool.pivot_index + 3);
      const [px, py, pz] = pivot;
      // v10: the slider is mm of vertical tip travel, each half calibrated on the arc.
      const perUnit = value < 0
        ? tool.angle_per_unit_low ?? tool.angle_per_unit ?? Math.PI / 180
        : tool.angle_per_unit ?? Math.PI / 180;
      model.vertices.forEach(([x, y, z], i) => {
        const angle = value * perUnit * tool.weights![i] * factor(i);
        if (!angle) return;
        const j = 3 * i;
        const composed = tool.pivot_index !== undefined;
        const u = (composed ? result[j] : x) - px,
          v = (composed ? result[j + 1] : y) - py,
          w = (composed ? result[j + 2] : z) - pz,
          cos = Math.cos(angle),
          sin = Math.sin(angle),
          dot = a * u + b * v + c * w;
        let dx = (cos - 1) * u + (b * w - c * v) * sin + a * dot * (1 - cos),
          dy = (cos - 1) * v + (c * u - a * w) * sin + b * dot * (1 - cos),
          dz = (cos - 1) * w + (a * v - b * u) * sin + c * dot * (1 - cos);
        if (tool.lift_axis) {
          // v10: only the vertical part of the turn, so the tip keeps its projection.
          const [lx, ly, lz] = tool.lift_axis,
            along = dx * lx + dy * ly + dz * lz;
          [dx, dy, dz] = [along * lx, along * ly, along * lz];
        }
        result[j] += dx;
        result[j + 1] += dy;
        result[j + 2] += dz;
      });
      if (tool.drop_basis && value < 0) {
        // v10: a dropping tip brings out a soft hump, same as deform() in Python.
        const amount = (-value) ** (tool.drop_power ?? 2);
        tool.drop_basis.forEach(([x, y, z], i) => {
          const j = i * 3,
            v = amount * factor(i);
          result[j] += v * x;
          result[j + 1] += v * y;
          result[j + 2] += v * z;
        });
      }
    } else if (tool.basis) {
      // v9 hump: same as deform() in Python, the arc field stops at the knee.
      const knee = tool.knee_basis && tool.knee !== undefined ? tool.knee : -Infinity;
      const main = Math.max(value, knee);
      tool.basis.forEach(([x, y, z], i) => {
        const j = i * 3,
          v = main * factor(i) * (tool.bilateral && side !== "both" ? 2 : 1);
        result[j] += v * x;
        result[j + 1] += v * y;
        result[j + 2] += v * z;
      });
      if (value < knee) {
        tool.knee_basis!.forEach(([x, y, z], i) => {
          const j = i * 3,
            v = (value - knee) * factor(i) * (tool.bilateral && side !== "both" ? 2 : 1);
          result[j] += v * x;
          result[j + 1] += v * y;
          result[j + 2] += v * z;
        });
      }
      // v8 hump: same as deform() in Python, applied per |value|.
      tool.abs_basis?.forEach(([x, y, z], i) => {
        const j = i * 3,
          v = Math.abs(value) * factor(i) * (tool.bilateral && side !== "both" ? 2 : 1);
        result[j] += v * x;
        result[j + 1] += v * y;
        result[j + 2] += v * z;
      });
    }
  }
  const factor =
    guarded && model.faces
      ? safeFraction(
          model.vertices,
          result,
          model.faces,
          model.meta?.deformation_version ?? 1,
        )
      : 1;
  if (factor < 1) {
    for (let i = 0; i < model.vertices.length; i++) {
      for (let j = 0; j < 3; j++) {
        const rest = model.vertices[i][j];
        result[i * 3 + j] = rest + (result[i * 3 + j] - rest) * factor;
      }
    }
  }
  return {
    positions:
      result instanceof Float32Array ? result : new Float32Array(result),
    factor,
  };
}
export function deform(
  model: DeformationInput,
  params: Params,
  sides: Sides = {},
) {
  return deformWithLimit(model, params, sides).positions;
}

/** Match the exporter's signed triangle-area test on guarded geometry. */
export function safeFraction(
  rest: V3[],
  target: Float32Array | Float64Array,
  faces: V3[],
  version = 2,
) {
  const legacy = version < 2 ? new Float64Array(faces.length * 3) : null;
  let limit = 1;
  for (let j = 0; j < faces.length; j++) {
    const [i0, i1, i2] = faces[j],
      [p, q, r] = [rest[i0], rest[i1], rest[i2]];
    if (
      target[i0 * 3] === p[0] &&
      target[i0 * 3 + 1] === p[1] &&
      target[i0 * 3 + 2] === p[2] &&
      target[i1 * 3] === q[0] &&
      target[i1 * 3 + 1] === q[1] &&
      target[i1 * 3 + 2] === q[2] &&
      target[i2 * 3] === r[0] &&
      target[i2 * 3 + 1] === r[1] &&
      target[i2 * 3 + 2] === r[2]
    )
      continue;
    const ax = q[0] - p[0],
      ay = q[1] - p[1],
      az = q[2] - p[2],
      bx = r[0] - p[0],
      by = r[1] - p[1],
      bz = r[2] - p[2];
    const dax = target[i1 * 3] - target[i0 * 3] - ax,
      day = target[i1 * 3 + 1] - target[i0 * 3 + 1] - ay,
      daz = target[i1 * 3 + 2] - target[i0 * 3 + 2] - az;
    const dbx = target[i2 * 3] - target[i0 * 3] - bx,
      dby = target[i2 * 3 + 1] - target[i0 * 3 + 1] - by,
      dbz = target[i2 * 3 + 2] - target[i0 * 3 + 2] - bz;
    const nx = ay * bz - az * by,
      ny = az * bx - ax * bz,
      nz = ax * by - ay * bx;
    // The projected area of (a + t da) × (b + t db) is quadratic in t.
    const constant = 0.92 * (nx * nx + ny * ny + nz * nz);
    const linear =
      nx * (day * bz - daz * by + ay * dbz - az * dby) +
      ny * (daz * bx - dax * bz + az * dbx - ax * dbz) +
      nz * (dax * by - day * bx + ax * dby - ay * dbx);
    const quadratic =
      nx * (day * dbz - daz * dby) +
      ny * (daz * dbx - dax * dbz) +
      nz * (dax * dby - day * dbx);
    if (legacy) {
      legacy[j * 3] = constant;
      legacy[j * 3 + 1] = linear;
      legacy[j * 3 + 2] = quadratic;
    } else {
      const disc = linear * linear - 4 * quadratic * constant;
      if (disc > 0) {
        const denominator = Math.sqrt(disc) - linear;
        if (denominator > 2 * constant)
          limit = Math.min(limit, (2 * constant) / denominator);
      }
    }
  }
  if (!legacy) return limit === 1 ? 1 : limit * (1 - 1e-6);
  for (let step = 0; step <= 8; step++) {
    const f = 2 ** -step;
    let valid = true;
    for (let k = 0; k < legacy.length; k += 3) {
      if (legacy[k] + f * (legacy[k + 1] + f * legacy[k + 2]) < 0) {
        valid = false;
        break;
      }
    }
    if (valid) return f;
  }
  return 0;
}
export function displacement(original: V3[], result: Float32Array) {
  return original.map(([x, y, z], i) =>
    Math.hypot(result[i * 3] - x, result[i * 3 + 1] - y, result[i * 3 + 2] - z),
  );
}
export interface History {
  past: Params[];
  value: Params;
  future: Params[];
  label: string;
}
export function updateHistory(h: History, next: Params): History {
  const keys = new Set([...Object.keys(next), ...Object.keys(h.value)]);
  if ([...keys].every((k) => (h.value[k] ?? 0) === (next[k] ?? 0))) return h;
  return {
    ...h,
    past: [...h.past.slice(-59), h.value],
    value: { ...next },
    future: [],
  };
}
export function stepHistory(h: History, redo: boolean): History {
  if (redo && h.future.length)
    return {
      ...h,
      past: [...h.past, h.value],
      value: h.future[0],
      future: h.future.slice(1),
    };
  if (!redo && h.past.length)
    return {
      ...h,
      past: h.past.slice(0, -1),
      value: h.past[h.past.length - 1],
      future: [h.value, ...h.future],
    };
  return h;
}

/** Find the closest homologous face vertex across the individual's eye-centred sagittal plane. */
export function pairedVertex(vertices: V3[], index: number) {
  const right = vertices[33],
    left = vertices[263],
    point = vertices[index];
  if (!right || !left || !point) return index;
  const axis = left.map((v, i) => v - right[i]),
    norm = Math.hypot(...axis);
  if (norm < 1e-7) return index;
  const normal = axis.map((v) => v / norm),
    origin = right.map((v, i) => (v + left[i]) / 2);
  const offset = normal.reduce((s, v, i) => s + v * (point[i] - origin[i]), 0);
  const opposite = point.map((v, i) => v - 2 * offset * normal[i]);
  let best = index,
    distance = Infinity;
  vertices.slice(0, 468).forEach((v, i) => {
    const squared = v.reduce((s, x, j) => s + (x - opposite[j]) ** 2, 0);
    if (squared < distance) {
      distance = squared;
      best = i;
    }
  });
  return best;
}
