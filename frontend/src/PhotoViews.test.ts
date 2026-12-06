import { describe, expect, it } from "vitest";
import { measuredColorFraction, measuredCoverageFraction, photoViewWeights } from "./PhotoViews";

function weights(angles: number[], loaded = angles.map(() => true)) {
  const result = new Float32Array(angles.length);
  photoViewWeights(angles.map((degrees) => Math.cos(degrees * Math.PI / 180)), loaded, result);
  return Array.from(result);
}

describe("photographic view interpolation", () => {
  it("prefers the measured camera and falls back completely beyond coverage", () => {
    expect(weights([0, 42, 46])[0]).toBeGreaterThan(0.999);
    expect(weights([51, 90, 170])).toEqual([0, 0, 0]);
    expect(weights([40, 90])[0]).toBeGreaterThan(0);
    expect(weights([40, 90])[0]).toBeLessThan(1);
  });

  it("crosses adjacent views continuously and independently of layer order", () => {
    expect(weights([20, 20])).toEqual([0.5, 0.5]);
    const [left, right] = weights([19.99, 20.01]);
    expect(left).toBeGreaterThan(right);
    expect(left - right).toBeLessThan(0.01);
    expect(weights([20.01, 19.99])).toEqual([right, left]);
  });

  it("only assigns visibility to successfully loaded layers", () => {
    expect(weights([0, 20, 40], [false, true, false])).toEqual([0, 1, 0]);
    expect(weights([0, 10, 20], [false, false, false])).toEqual([0, 0, 0]);
  });

  it("preserves photographic exposure near the measured angle and fades it between views", () => {
    const atAngle = (degrees: number) => measuredColorFraction(degrees * Math.PI / 180);
    expect(atAngle(0)).toBe(1);
    expect(atAngle(6)).toBe(1);
    expect(atAngle(16)).toBeLessThan(atAngle(9));
    expect(atAngle(22)).toBeCloseTo(0.05);
  });
  it("uses full visibility at the measured camera and feathers adjacent angles", () => {
    const atAngle = (degrees: number) => measuredCoverageFraction(degrees * Math.PI / 180);
    expect(atAngle(0)).toBe(1);
    expect(atAngle(2)).toBe(1);
    expect(atAngle(5.5)).toBeCloseTo(0.5);
    expect(atAngle(9)).toBe(0);
    expect(atAngle(22.5)).toBe(0);
  });
});
