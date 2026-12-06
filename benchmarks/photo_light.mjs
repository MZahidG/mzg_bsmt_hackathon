// Run against a local studio with matched model IDs and source photos. The Vite
// server loads the actual StudioRenderer class, including its material shaders.
// node benchmarks/photo_light.mjs cases.json metrics.json
// Each input row has "subject" (research code), "id" (local session-model ID),
// and optionally "light" (the three fitted coefficients). Resting gain is one.
import assert from "node:assert/strict";
import { readFile, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { spawn } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";
const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const frontend = path.join(root, "frontend");
const require = createRequire(path.join(frontend, "package.json"));
const { chromium } = require("@playwright/test");
const [casePath, metricsPath] = process.argv.slice(2);
const cases = JSON.parse(await readFile(casePath));
const origin = "http://127.0.0.1:8788";
const web = spawn(
  path.join(frontend, "node_modules/.bin/vite"),
  ["--port", "8788", "--strictPort"],
  { cwd: frontend, stdio: "ignore" },
);
let browser;
try {
  for (let attempt = 0; attempt < 100; attempt++) {
    if (web.exitCode !== null) throw Error("Vite server could not start");
    try {
      if ((await fetch(origin)).ok) break;
    } catch {}
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  browser = await chromium.launch({
    channel: "chrome",
    args: ["--use-angle=metal"],
  });
  const page = await browser.newPage({
    viewport: { width: 1400, height: 1450 },
    deviceScaleFactor: 1,
  });
  const errors = [];
  page.on("console", (message) => {
    if (message.text().includes("Shader Error")) errors.push(message.text());
  });
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto(origin);
  const rows = [];
  for (const { subject, id, light } of cases) {
    const [session, model] = id.split("-");
    for (const slot of ["front", "left45", "right45"]) {
      const source = await readFile(
        path.join(
          root,
          "runtime/workspaces",
          session,
          "models",
          model,
          "sources",
          slot,
          "image.png",
        ),
      );
      const result = await page.evaluate(
        async ({ id, slot, source, light }) => {
          const { StudioRenderer } = await import("/src/Renderer.ts");
          const fitModel = await (await fetch("/api/models/" + id)).json();
          const fit = fitModel.meta.cameras.find((c) => c.slot === slot);
          const [w, h] = fit.image_size;
          const ref = await createImageBitmap(
            await (await fetch("data:image/png;base64," + source)).blob(),
          );
          if (ref.width !== w || ref.height !== h)
            throw Error("Unmatched source camera size");
          const readback = document.createElement("canvas");
          readback.width = w;
          readback.height = h;
          const ctx = readback.getContext("2d", { willReadFrequently: true });
          const getPixels = (image) => {
            ctx.drawImage(image, 0, 0, w, h);
            return ctx.getImageData(0, 0, w, h).data;
          };
          const target = getPixels(ref);
          ref.close();
          const layers = [];
          for (const v3 of [false, true]) {
            if (v3) fitModel.meta.photo_light = light ?? [0, 0, 0];
            else delete fitModel.meta.photo_light;
            let done, fail;
            const ready = new Promise((res, rej) => {
              done = res;
              fail = rej;
            });
            const host = document.createElement("div");
            host.style.cssText =
              "position:fixed;left:0;top:0;width:" +
              w +
              "px;height:" +
              h +
              "px";
            document.body.append(host);
            const studio = new StudioRenderer(
              host,
              fitModel,
              () => {},
              done,
              () => {},
              fail,
              () => {},
            );
            try {
              await ready;
              const n = fitModel.meta.geometry_counts.face_vertices;
              const g = studio.edited.geometry;
              g.setIndex(
                fitModel.faces.filter((t) => t.every((i) => i < n)).flat(),
              );
              studio.mode = "photo";
              studio.setSourceCamera(fit);
              studio.renderer.setScissorTest(false);
              studio.renderer.clear();
              studio.renderPart("after", 0, 0, w, h);
              layers.push(getPixels(studio.renderer.domElement));
            } finally {
              studio.destroy();
              host.remove();
            }
          }
          const [old, fresh] = layers;
          const mask = new Uint8Array(w * h);
          for (let p = 0; p < mask.length; p++) {
            const i = p * 4;
            mask[p] = !(
              fresh[i] === 21 &&
              fresh[i + 1] === 29 &&
              fresh[i + 2] === 36
            );
          }
          let n = 0,
            errors = [0, 0],
            luma = [0, 0];
          for (let y = 4; y < h - 4; y++)
            for (let x = 4; x < w - 4; x++) {
              const p = y * w + x;
              if (
                !mask[p] ||
                !mask[p - 3] ||
                !mask[p + 3] ||
                !mask[p - 3 * w] ||
                !mask[p + 3 * w]
              )
                continue;
              const i = 4 * p;
              n++;
              [old, fresh].forEach((rgb, k) => {
                const dr = rgb[i] - target[i],
                  dg = rgb[i + 1] - target[i + 1],
                  db = rgb[i + 2] - target[i + 2];
                errors[k] += (Math.abs(dr) + Math.abs(dg) + Math.abs(db)) / 3;
                luma[k] += 0.2126 * dr + 0.7152 * dg + 0.0722 * db;
              });
            }
          if (n < 1000) throw Error("No visible face");
          return {
            pixels: n,
            image_size: [w, h],
            v2_rgb_mae: errors[0] / n,
            v3_rgb_mae: errors[1] / n,
            v2_mean_luma_bias: luma[0] / n,
            v3_mean_luma_bias: luma[1] / n,
          };
        },
        { id, slot, source: source.toString("base64"), light },
      );
      rows.push({ subject, slot, ...result });
      console.log(
        subject,
        slot,
        result.v2_rgb_mae.toFixed(2),
        result.v3_rgb_mae.toFixed(2),
      );
    }
  }
  assert.deepEqual(errors, []);
  await writeFile(
    metricsPath,
    JSON.stringify(
      {
        protocol:
          "Same 1.3 geometry, atlas, source cameras and UVs for both draws. Chrome/Metal uses the actual Three.js StudioRenderer material and fittedCamera() at native source dimensions. V2 re-lights the textured mesh with the original ambient/key pair. V3 enables photo_light and its neutral differential gain at rest. Both render the same face triangles and original shading normals. Exclude background and a three-pixel silhouette margin. RGB MAE is mean absolute 8-bit channel difference. Luma bias uses sRGB channel luma. These compare source-camera texture rendering, not novel views or surgical outcomes.",
        browser: browser.version(),
        rows,
      },
      null,
      2,
    ) + "\n",
  );
} finally {
  if (browser) await browser.close();
  web.kill();
}
