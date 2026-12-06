// Real-time local rehearsal. The official production recording is a separate deliverable.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const require = createRequire(path.join(root, "frontend/package.json"));
const { chromium } = require("playwright");
const url = process.env.RHINOVA_DEMO_URL || "http://127.0.0.1:8765";
assert.ok(["localhost", "127.0.0.1", "[::1]"].includes(new URL(url).hostname));
const output = path.join(root, "runtime/teslim");
const scratch = path.join(root, "runtime/qa/submission-v13");
const sources = path.join(root, "runtime/london/083");
const exportsDirectory = path.join(scratch, "research-exports");
await Promise.all([mkdir(output, { recursive: true }), mkdir(exportsDirectory, { recursive: true })]);
const browser = await chromium.launch({ headless: true, channel: "chrome", args: ["--use-angle=metal"] });
const context = await browser.newContext({
  viewport: { width: 1440, height: 960 },
  locale: "tr-TR",
  recordVideo: { dir: scratch, size: { width: 1440, height: 960 } },
});
const page = await context.newPage();
const video = page.video();
const errors = [];
page.on("pageerror", (error) => errors.push(error.message));
const pause = (ms) => page.waitForTimeout(ms);
const button = (label) => page.getByRole("button", { name: label, exact: true });
const mode = (value) => page.getByLabel("Karşılaştırma modu").selectOption(value);
const surface = (value) => page.getByLabel("Yüzey görünümü").selectOption(value);
const steps = [];
const sliders = [
  ["Burun sırtı kemeri", -2.4],
  ["Burun ucu çıkıklığı", 2],
  ["Burun ucu kalkıklığı", 8],
  ["Burun ucu genişliği", -1.5],
  ["Kanat tabanı genişliği", -2.2],
  ["Burun sırtı genişliği", -1.2],
];
let createdId;
page.on("response", async (response) => {
  if (response.ok() && response.request().method() === "POST" && new URL(response.url()).pathname === "/api/sessions") {
    const session = await response.json().catch(() => null);
    if (session && /^[a-f0-9]{32}$/.test(session.id)) createdId = session.id;
  }
});
try {
  await page.goto(url);
  await page.getByLabel("Çalışma alanı adı").fill("London 083 · DeBruine & Jones, 2017 · CC BY 4.0");
  await pause(3000);
  for (const [label, slot] of [["Ön", "front"], ["Sağ çapraz", "right45"], ["Sol çapraz", "left45"]]) {
    await page.getByLabel(label + " yükle", { exact: true }).setInputFiles(path.join(sources, slot + ".jpg"));
    await pause(1300);
  }
  await button("Rekonstrüksiyon ayarları").click();
  await page.getByLabel("Motor").selectOption("hybrid");
  await page.getByLabel("Doku çözünürlüğü").selectOption("2048");
  await pause(3500);
  await button("3D modeli oluştur").click();
  await page.waitForURL(/#model\//);
  createdId = new URL(page.url()).hash.split("/")[1].split("-")[0];
  await page.locator(".canvas-host canvas").waitFor();
  await pause(3500);
  await mode("photo");
  await page.getByLabel("Karşılaştırma fotoğrafı").selectOption("right45");
  await pause(5500);
  await page.screenshot({ path: path.join(scratch, "model-photo.png") });
  await page.locator(".photo-compare").locator("..").screenshot({ path: path.join(scratch, "comparison.png") });
  await mode("side");
  for (const [label, target] of sliders) {
    await button(label).click();
    const slider = page.getByRole("slider", { name: label, exact: true });
    await slider.scrollIntoViewIfNeeded();
    await pause(850);
    const box = await slider.boundingBox();
    const { min, max, value } = await slider.evaluate((s) => ({ min: +s.min, max: +s.max, value: +s.value }));
    const at = (v) => box.x + 8 + (box.width - 16) * (v - min) / (max - min);
    const y = box.y + box.height / 2;
    await page.mouse.move(at(value), y);
    await page.mouse.down();
    for (let i = 1; i <= 24; i++) {
      await page.mouse.move(at(value + (target - value) * i / 24), y);
      await pause(46);
    }
    await page.mouse.up();
    const actual = Number(await slider.inputValue());
    assert.ok(Math.abs(actual - target) <= 0.5 && actual !== value, label + " " + actual);
    steps.push({ slider: label, actual });
    await pause(2500);
    if (steps.length === 2) await page.screenshot({ path: path.join(scratch, "model-side.png") });
  }
  await mode("single");
  await button("Kadrajı sıfırla").click();
  await pause(650);
  for (const name of ["Ön", "Sağ çapraz", "Sağ profil", "Sol profil", "Sol çapraz", "Alt"]) {
    await page.locator(".camera-tabs").getByRole("button", { name, exact: true }).click();
    await pause(2000);
    steps.push({ camera: name });
  }
  await page.locator(".camera-tabs").getByRole("button", { name: "Sağ çapraz", exact: true }).click();
  await pause(700);
  await button("Modeli 360° döndür").click();
  await pause(6500);
  await page.locator(".camera-tabs").getByRole("button", { name: "Ön", exact: true }).click();
  await pause(650);
  await mode("curtain");
  const handle = await page.locator(".curtain-handle").boundingBox();
  const canvas = await page.locator(".canvas-wrap").boundingBox();
  await page.mouse.move(handle.x + handle.width / 2, handle.y + handle.height / 2);
  await page.mouse.down();
  await page.mouse.move(canvas.x + canvas.width * .73, handle.y + handle.height / 2, { steps: 20 });
  await page.mouse.up();
  await pause(3500);
  await mode("single");
  for (const value of ["heat", "wire", "texture"]) {
    await surface(value);
    await pause(2800);
  }
  await button("Ölçüm").click();
  await page.getByRole("button", { name: /Alın–burun açısı/ }).click();
  await pause(4500);
  await button("Araçlar").click();
  await mode("grid");
  await pause(4500);
  for (const format of ["glb", "json"]) {
    await button("Dışa aktar").click();
    await page.getByLabel("Dosya biçimi").selectOption(format);
    await pause(2600);
    const item = page.waitForEvent("download");
    await button("Dosyayı indir").click();
    const file = await item;
    const buf = await readFile(await file.path());
    if (format === "glb") assert.equal(buf.toString("ascii", 0, 4), "glTF");
    if (format === "json") assert.equal(Object.keys(JSON.parse(buf).parameters).length, 12);
    await file.saveAs(path.join(exportsDirectory, "London-083." + format));
    steps.push({ download: file.suggestedFilename(), bytes: buf.length });
    await pause(1800);
  }
  await mode("side");
  const focus = button("Buruna odaklan");
  if (await focus.getAttribute("aria-pressed") === "false") await focus.click();
  await button("Burun sırtı kemeri").click();
  await pause(4000);
  assert.deepEqual(errors, []);
  await context.close();
  await video.saveAs(path.join(output, "RHINOVA_AI_Gelistirme_Demosu.webm"));
  await video.delete();
  await writeFile(path.join(scratch, "demo-checks.json"), JSON.stringify({ subject: "London 083", engine: "hybrid", atlas: 2048, steps, errors }, null, 2));
  console.log("Gerçek zamanlı yerel kayıt ve iki dosya indirmesi doğrulandı.");
} finally {
  await browser.close();
  // Only the session created by the current recording can be cleared.
  if (createdId) await fetch(url + "/api/sessions/" + createdId, { method: "DELETE" });
}
