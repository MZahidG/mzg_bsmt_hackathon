// Run from the project root after setup. Three independent, consented subjects,
// through the same upload, production JavaScript and WebGL path as the jury.
import fs from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { spawn, execFile } from "node:child_process";
import { promisify } from "node:util";
const runCommand = promisify(execFile);
import { performance } from "node:perf_hooks";
const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const casesDir = process.env.RHINOVA_BENCH_INPUT || path.join(root, "runtime/london");
const subjects = (process.env.RHINOVA_BENCH_SUBJECTS || "001,083,173").split(",");
if (!subjects.every((s) => /^\d{3}$/.test(s))) throw Error("Üç basamaklı araştırma kodu bekleniyor.");
const require = createRequire(path.join(root, "frontend/package.json"));
const { chromium } = require("playwright");
const url = "http://127.0.0.1:8767";
const data =
  process.env.RHINOVA_BENCH_DATA ??
  path.join(root, "runtime/browser-benchmark");
await fs.mkdir(data, { recursive: true });
const environment = { ...process.env, RHINOVA_DATA: data };
const start = performance.now();
const server = spawn(
  path.join(root, ".venv/bin/python"),
  ["-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", "8767"],
  { env: environment, cwd: root, stdio: "ignore" },
);
let browser;
try {
  let ok = false;
  for (let i = 0; i < 250; i++) {
    if (server.exitCode !== null)
      throw Error("Benchmark sunucusu başlatılamadı.");
    try {
      ok = (await fetch(url + "/api/system/health")).ok;
    } catch {}
    if (ok) break;
    await new Promise((r) => setTimeout(r, 80));
  }
  if (!ok) throw Error("Sağlık denetimi zaman aşımı.");
  const boot = performance.now() - start;
  const chrome =
    process.env.CHROME_PATH ||
    (process.platform === "darwin"
      ? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
      : undefined);
  browser = await chromium.launch({
    executablePath: chrome,
    headless: true,
    args: [
      "--enable-webgl",
      "--use-angle=metal",
      "--disable-background-timer-throttling",
    ],
  });
  const context = await browser.newContext({
    viewport: { width: 1440, height: 960 },
    locale: "tr-TR",
  });
  const page = await context.newPage();
  page.on("pageerror", (error) =>
    console.error("Browser error:", error.message),
  );
  page.on("response", (response) => {
    if (response.status() >= 400)
      console.error(
        "HTTP",
        response.status(),
        new URL(response.url()).pathname,
      );
  });
  const rows = [],
    externalRequests = [];
  let peakRssMiB = 0,
    peakGpuSystemMiB = null,
    sampling = false;
  async function gpuSystemMemory() {
    if (process.platform !== "darwin") return null;
    try {
      const { stdout } = await runCommand(
        "ioreg",
        ["-r", "-c", "AGXAccelerator", "-l", "-w0"],
        { maxBuffer: 8 * 1024 * 1024 },
      );
      const value = /"In use system memory"=(\d+)/.exec(stdout);
      return value ? Number(value[1]) / 1024 ** 2 : null;
    } catch {
      return null;
    }
  }
  const sampleMemory = async () => {
    if (sampling) return;
    sampling = true;
    try {
      const [{ stdout }, gpuMemory] = await Promise.all([
        runCommand("ps", ["-o", "rss=", "-p", String(server.pid)]),
        gpuSystemMemory(),
      ]);
      peakRssMiB = Math.max(peakRssMiB, Number(stdout.trim()) / 1024);
      if (gpuMemory !== null)
        peakGpuSystemMiB = Math.max(peakGpuSystemMiB ?? 0, gpuMemory);
    } finally {
      sampling = false;
    }
  };
  const sampler = setInterval(() => sampleMemory().catch(() => {}), 80);
  sampler.unref();
  page.on("request", (r) => {
    if (/^https?:/.test(r.url()) && !r.url().startsWith(url + "/"))
      externalRequests.push(new URL(r.url()).origin);
  });
  for (const [index, subject] of subjects.entries()) {
    await page.goto(url);
    await page
      .getByPlaceholder("Örn. Gönüllü 01")
      .fill("London " + subject + " · Araştırma");
    peakRssMiB = 0;
    peakGpuSystemMiB = null;
    const initialGpuSystemMiB = await gpuSystemMemory();
    await sampleMemory();
    const t = performance.now();
    for (const [slot, label] of [
      ["front", "Ön"],
      ["right45", "Sağ çapraz"],
      ["left45", "Sol çapraz"],
    ]) {
      await page
        .getByLabel(label + " yükle", { exact: true })
        .setInputFiles(
          path.join(casesDir, subject, slot + ".jpg"),
        );
    }
    await page.getByRole("button", { name: "3D modeli oluştur" }).click();
    await page.waitForURL(/#model\//, { timeout: 90000 });
    await page.waitForFunction(
      () => {
        const modelId = location.hash.split("/")[1];
        const firstFrame = JSON.parse(
          localStorage.getItem("rhinova:timing:" + modelId) || "{}",
        ).firstTextureAt;
        return (
          firstFrame &&
          document.querySelector(".canvas-host canvas") &&
          !document.querySelector(".canvas-error")
        );
      },
      null,
      { timeout: 90000 },
    );
    await page.evaluate(
      () =>
        new Promise((r) =>
          requestAnimationFrame(() => requestAnimationFrame(r)),
        ),
    );
    const end = performance.now();
    const mid = new URL(page.url()).hash.split("/")[1];
    const m = await (await fetch(url + "/api/models/" + mid)).json();
    const frame = await page.evaluate(async () => {
      const delta = [];
      let last = performance.now();
      for (let i = 0; i < 40; i++) {
        await new Promise((r) => requestAnimationFrame(r));
        const now = performance.now();
        delta.push(now - last);
        last = now;
      }
      delta.shift();
      return { fps: (1000 * delta.length) / delta.reduce((a, b) => a + b, 0) };
    });
    const slider = page.locator("input[type=range]").first();
    const interaction = await slider.evaluate(async (e) => {
      const start = performance.now(),
        setter = Object.getOwnPropertyDescriptor(
          HTMLInputElement.prototype,
          "value",
        ).set;
      setter.call(
        e,
        String(Number(e.min) + (Number(e.max) - Number(e.min)) * 0.65),
      );
      e.dispatchEvent(new Event("input", { bubbles: true }));
      await new Promise((r) =>
        requestAnimationFrame(() => requestAnimationFrame(r)),
      );
      return performance.now() - start;
    });
    const browserTiming = await page.evaluate((sid) => {
      try {
        return JSON.parse(localStorage.getItem("rhinova:timing:" + sid));
      } catch {
        return null;
      }
    }, mid.split("-")[0]);
    const row = {
      server_peak_rss_mib: peakRssMiB,
      system_gpu_in_use_initial_mib: initialGpuSystemMiB,
      system_gpu_in_use_peak_mib: peakGpuSystemMiB,
      browser_scene_to_texture_ms: browserTiming?.browserMs ?? null,
      subject,
      engine: m.meta.engine,
      cold_pipeline: index === 0,
      upload_to_editable_s: (end - t) / 1000,
      browser_first_frame_fps: frame.fps,
      slider_input_to_two_frames_ms: interaction,
      server_seconds: m.meta.seconds,
      ...m.meta.timings,
      vertices: m.vertices.length,
      triangles: m.faces.length,
      texture_size: m.meta.texture_size,
    };
    rows.push(row);
    console.log(JSON.stringify(row));
    await fs.writeFile(
      path.join(data, "latest-" + subject + ".txt"),
      mid + "\n",
    );
  }
  clearInterval(sampler);
  if (externalRequests.length)
    throw Error("Unexpected network request: " + externalRequests.join(", "));
  const hardware = await (await fetch(url + "/api/system/hardware")).json();
  const metrics = {
    browser: browser.version(),
    host: hardware.cpu + ", " + hardware.os,
    viewport: [1440, 960],
    server_cold_start_s: boot / 1000,
    external_requests: externalRequests,
    rows,
    protocol:
      "First file selection to textured editable viewport + two requestAnimationFrames. Cold refers to first reconstruction in a new server process. Chrome startup excluded; test uses live loopback. Memory sampled every 80 ms. AGX system-wide in-use unified memory includes other applications, and is not per-process VRAM.",
  };
  await fs.writeFile(
    process.env.RHINOVA_BENCH_METRICS ||
      path.join(root, "benchmarks/browser_metrics.json"),
    JSON.stringify(metrics, null, 2) + "\n",
  );
} finally {
  await browser?.close();
  server.kill("SIGTERM");
}
