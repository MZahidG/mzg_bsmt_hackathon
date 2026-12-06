// Run against an isolated local studio and a prepared model; writes no source imagery.
import { chromium } from "@playwright/test";
import { readFile } from "node:fs/promises";
import assert from "node:assert/strict";
import ts from "typescript";

const [url, id, baseline] = process.argv.slice(2);
assert.ok(["127.0.0.1", "localhost"].includes(new URL(url).hostname));
const browser = await chromium.launch({
  channel: "chrome",
  args: ["--use-angle=metal"],
});
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
    deviceScaleFactor: 1,
  });
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.addInitScript(() => {
    const gl = WebGL2RenderingContext.prototype,
      original = gl.createBuffer;
    window.bufferAllocations = 0;
    gl.createBuffer = function () {
      window.bufferAllocations++;
      return original.call(this);
    };
  });
  await page.goto(url + "/#model/" + id);
  await page.getByRole("button", { name: "Modeli 360° döndür" }).waitFor();
  await page.getByLabel("Karşılaştırma modu").selectOption("side");
  const field = page.getByLabel("Burun ucu çıkıklığı", { exact: true });
  const focus = page.getByRole("button", { name: "Buruna odaklan" });
  const snap = () =>
    page.locator(".canvas-host canvas").evaluate((canvas) => {
      const copy = document.createElement("canvas");
      copy.width = 240;
      copy.height = 140;
      const ctx = copy.getContext("2d");
      ctx.drawImage(canvas, 0, 0, copy.width, copy.height);
      return Array.from(ctx.getImageData(0, 0, copy.width, copy.height).data);
    });
  const coverage = (image) =>
    image.reduce(
      (count, value, i) =>
        count + Number(i % 4 === 0 && Math.abs(value - 21) > 15),
      0,
    ) /
    (image.length / 4);
  const changed = (a, b, half) =>
    a.reduce(
      (count, value, i) =>
        count +
        Number(
          i % 4 === 0 &&
            Math.floor(i / 4) % 240 >= half * 120 &&
            Math.floor(i / 4) % 240 < (half + 1) * 120 &&
            Math.abs(value - b[i]) > 10,
        ),
      0,
    ) /
    (120 * 140);
  const stats = {};
  if (!baseline) {
    await page.waitForTimeout(420);
    stats.focused_coverage = coverage(await snap());
    await focus.click();
    await page.waitForTimeout(420);
    stats.full_head_coverage = coverage(await snap());
    assert.ok(stats.focused_coverage > stats.full_head_coverage * 1.45);
  }
  await field.focus();
  await page.waitForTimeout(450);
  // Native HTML range events over one animation frame per value. The app uses
  // its actual React handler, signed-area guard, vertex upload and WebGL render.
  const before = await snap();
  const motion = await field.evaluate(async (slider) => {
    const set = Object.getOwnPropertyDescriptor(
      HTMLInputElement.prototype,
      "value",
    ).set;
    let last;
    const times = [],
      startAllocations = window.bufferAllocations;
    for (let i = 0; i <= 80; i++) {
      const t = await new Promise((resolve) => requestAnimationFrame(resolve));
      if (last !== undefined) times.push(t - last);
      last = t;
      set.call(slider, (i - 40) / 10);
      slider.dispatchEvent(new Event("input", { bubbles: true }));
    }
    await new Promise((resolve) => requestAnimationFrame(resolve));
    await new Promise((resolve) => requestAnimationFrame(resolve));
    times.sort((a, b) => a - b);
    return {
      updated_frames: times.length,
      median_frame_ms: times[40],
      p95_frame_ms: times[75],
      worst_frame_ms: times.at(-1),
      frames_over_33ms: times.filter((x) => x > 33.5).length,
      webgl_buffer_allocations: window.bufferAllocations - startAllocations,
    };
  });
  const after = await snap();
  assert.equal(
    await page
      .getByLabel("Burun ucu çıkıklığı değeri", { exact: true })
      .inputValue(),
    "4",
  );
  stats.original_changed_fraction = changed(before, after, 0);
  stats.edited_changed_fraction = changed(before, after, 1);
  assert.equal(stats.original_changed_fraction, 0);
  assert.ok(stats.edited_changed_fraction > 0.00025);
  if (!baseline) {
    assert.equal(motion.webgl_buffer_allocations, 0);
    await focus.click();
    await page
      .getByRole("button", { name: "Burun ucu genişliği", exact: true })
      .click();
    assert.equal(
      await page.locator(".camera-tabs button.active").innerText(),
      "Ön",
    );
    // Jump to a new preset before the side-by-side nose close-up has finished
    // returning to a full-head frame. Its final composition must match a reset.
    await page.waitForTimeout(360);
    const profile = page.locator(".camera-tabs").getByRole("button", {
      name: "Sağ profil",
      exact: true,
    });
    await page.getByLabel("Karşılaştırma modu").selectOption("single");
    await profile.click();
    await page.waitForTimeout(360);
    const interruptedCoverage = coverage(await snap());
    await page.getByRole("button", { name: "Kadrajı sıfırla" }).click();
    await profile.click();
    await page.waitForTimeout(360);
    const resetCoverage = coverage(await snap());
    stats.preset_interruption_coverage_error = Math.abs(
      interruptedCoverage - resetCoverage,
    );
    assert.ok(stats.preset_interruption_coverage_error < 0.01);
    const compare = page.getByLabel("Karşılaştırma modu");
    await compare.selectOption("grid");
    await page.waitForTimeout(360);
    const wideGrid = coverage(await snap());
    await compare.selectOption("side");
    await page.getByRole("button", { name: "Burun yakın plan", exact: true }).click();
    await page.waitForTimeout(360);
    await compare.selectOption("grid");
    await page.waitForTimeout(360);
    stats.grid_closeup_exit_coverage_error = Math.abs(coverage(await snap()) - wideGrid);
    assert.ok(stats.grid_closeup_exit_coverage_error < 0.01);
    const js = ts.transpileModule(
      await readFile(new URL("../src/geometry.ts", import.meta.url), "utf8"),
      {
        compilerOptions: {
          module: ts.ModuleKind.ESNext,
          target: ts.ScriptTarget.ES2022,
        },
      },
    ).outputText;
    stats.api_parity_max_mm = await page.evaluate(
      async ({ id, js }) => {
        const path = "/api/models/" + id;
        const m = await (await fetch(path)).json();
        const p = Object.fromEntries(m.tools.map((t) => [t.id, t.min]));
        const server = await (
          await fetch(path + "/deform", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ parameters: p }),
          })
        ).json();
        const lib = await import(
          URL.createObjectURL(new Blob([js], { type: "text/javascript" }))
        );
        const local = lib.deformWithLimit(m, p);
        if (Math.abs(local.factor - server.safety_fraction) > 1e-6)
          throw Error("Guard mismatch");
        let max = 0;
        for (let i = 0; i < server.vertices.length; i++)
          for (let j = 0; j < 3; j++)
            max = Math.max(
              max,
              Math.abs(server.vertices[i][j] - local.positions[3 * i + j]),
            );
        return max;
      },
      { id, js },
    );
    assert.ok(stats.api_parity_max_mm < 1e-4);
  }
  assert.deepEqual(errors, []);
  console.log(
    JSON.stringify({ ...stats, ...motion, page_errors: errors }, null, 2),
  );
} finally {
  await browser.close();
}
