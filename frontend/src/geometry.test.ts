import { expect, it } from "vitest";
import {
  deform,
  deformWithLimit,
  safeFraction,
  displacement,
  stepHistory,
  updateHistory,
} from "./geometry";
import type { Model } from "./types";
it("combines bounded offset and rigid local rotation on immutable geometry", () => {
  const model: Pick<Model, "vertices" | "tools"> = {
    vertices: [
      [1, 0, 0],
      [0, 2, 0],
    ],
    tools: [
      {
        id: "a",
        unit: "mm",
        label: "a",
        min: -1,
        max: 2,
        step: 0.1,
        view: "front",
        basis: [
          [0, 0, 1],
          [0, 0, 0],
        ],
      },
      {
        id: "b",
        unit: "°",
        label: "b",
        min: -90,
        max: 90,
        step: 1,
        view: "front",
        axis: [0, 0, 1],
        weights: [1, 0],
        pivot: [0, 0, 0],
      },
    ],
  };
  const output = deform(model, { a: 10, b: 90 });
  expect(output[0]).toBeCloseTo(0);
  expect(Array.from(output.slice(1))).toEqual([1, 2, 0, 2, 0]);
  expect(displacement(model.vertices, output)[0]).toBeCloseTo(Math.sqrt(6));
  expect(Array.from(deform(model, {}))).toEqual(model.vertices.flat());
});
it("branches history correctly after undo", () => {
  let h = updateHistory(
    { past: [], future: [], value: {}, label: "A" },
    { a: 1 },
  );
  h = stepHistory(h, false);
  expect(h.value).toEqual({});
  expect(stepHistory(h, true).value).toEqual({ a: 1 });
  h = updateHistory(h, { b: 2 });
  expect(h.future).toHaveLength(0);
});

it("changes total bilateral width by 1 mm or one selected side by 1 mm", () => {
  const model: Pick<Model, "vertices" | "tools"> = {
    vertices: [
      [-8, 0, 0],
      [8, 0, 0],
    ],
    tools: [
      {
        id: "width",
        label: "Width",
        min: -2,
        max: 2,
        step: 0.1,
        unit: "mm",
        view: "front",
        bilateral: true,
        side_weights: [0, 1],
        basis: [
          [-0.5, 0, 0],
          [0.5, 0, 0],
        ],
      },
    ],
  };
  const both = deform(model, { width: 1 }),
    left = deform(model, { width: 1 }, { width: "left" });
  expect(both[3] - both[0]).toEqual(17);
  expect(left[0]).toEqual(-8);
  expect(left[3]).toEqual(9);
});

it("backtracks a custom mask that would invert a triangle", () => {
  const model: Pick<Model, "vertices" | "faces" | "tools" | "manual_mask"> = {
    vertices: [
      [0, 0, 0],
      [1, 0, 0],
      [0, 1, 0],
    ],
    faces: [[0, 1, 2]],
    manual_mask: true,
    tools: [
      {
        id: "edit",
        label: "Test",
        unit: "mm",
        view: "front",
        min: -1,
        max: 1,
        step: 1,
        basis: [
          [0, 0, 0],
          [0, 0, 0],
          [0, -2, 0],
        ],
      },
    ],
  };
  const { positions, factor } = deformWithLimit(model, { edit: 1 });
  expect(factor).toBe(0.25);
  expect(positions[7]).toBe(0.5);
});

it("stops smoothly at the first signed-area boundary, including double flips", () => {
  const rest: Model["vertices"] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
  ];
  const faces: Model["faces"] = [[0, 1, 2]];
  const target = new Float64Array(rest.flat());
  target[7] = -2;
  expect(safeFraction(rest, target, faces)).toBeCloseTo(0.92 / 3, 6);
  expect(safeFraction(rest, target, faces, 1)).toEqual(0.25);
  target[3] = -2;
  target[7] = -0.5;
  const t = safeFraction(rest, target, faces);
  expect(t).toBeLessThan(1 / 3);
  expect((1 - 3 * t) * (1 - 1.5 * t)).toBeGreaterThanOrEqual(0.08);
});
