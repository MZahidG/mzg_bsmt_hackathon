// Run against an already started local instance and three consented/licensed images.
// RHINOVA_BROWSER_EXE optionally points to a Chromium executable.
import { chromium } from "@playwright/test";
import { readFile, mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import assert from "node:assert/strict";
import ts from "typescript";
const fixture = process.argv[2];
if (!fixture)
  throw Error(
    "Kullanım: node tests/studio.mjs <front.jpg, right45.jpg, left45.jpg içeren klasör> [yerel URL]",
  );
const url = process.argv[3] || "http://127.0.0.1:8765";
const out = process.env.RHINOVA_QA_OUTPUT;
const profileDir = process.env.RHINOVA_PROFILE_DIR;
if (out) await mkdir(out, { recursive: true });
const browser = await chromium.launch({
  headless: true,
  channel: process.env.RHINOVA_BROWSER_EXE ? undefined : "chrome",
  executablePath: process.env.RHINOVA_BROWSER_EXE,
  args: ["--enable-unsafe-swiftshader"],
});
const ctx = await browser.newContext({
  viewport: { width: 1380, height: 900 },
  deviceScaleFactor: 1,
});
const page = await ctx.newPage(),
  errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
let sessionId = "";
page.on("response", async (r) => {
  if (r.request().method() === "POST" && r.url().endsWith("/api/sessions")) {
    const data = await r.json();
    sessionId = data.id;
  }
});
const checks = [];
const ok = (description) => {
  checks.push(description);
  console.log("OK", description);
};
try {
  await page.goto(url);
  await page.getByRole("heading", { name: "Yeni simülasyon" }).waitFor();
  assert.equal(
    await page.getByRole("button", { name: "3D modeli oluştur" }).isEnabled(),
    false,
  );
  await page.getByRole("button", { name: "Açık temaya geç" }).click();
  assert.equal(await page.locator("html").getAttribute("data-theme"), "light");
  await page.getByRole("button", { name: "Koyu temaya geç" }).click();
  if (out)
    await page.screenshot({ path: path.join(out, "capture-desktop.png") });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.waitForTimeout(300);
  assert.equal(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
    true,
  );
  if (out)
    await page.screenshot({
      path: path.join(out, "capture-mobile.png"),
      fullPage: true,
    });
  await page.setViewportSize({ width: 1380, height: 900 });
  ok("Mobil yerleşim, tema ve eksik fotoğraf engeli");
  await page.getByLabel("Çalışma alanı adı").fill("Tarayıcı doğrulaması");
  const started = Date.now();
  for (const [key, label] of [
    ["front", "Ön"],
    ["right45", "Sağ çapraz"],
    ["left45", "Sol çapraz"],
  ]) {
    const response = page.waitForResponse((r) =>
      r.url().endsWith("/api/validate"),
    );
    await page
      .getByLabel(label + " yükle", { exact: true })
      .setInputFiles(path.resolve(fixture, key + ".jpg"));
    const data = await (await response).json();
    assert.equal(data.valid, true, JSON.stringify(data.issues));
  }
  if (profileDir) {
    await page.getByRole("button", { name: /Video ve ek açılar/ }).click();
    for (const [slot, label] of [
      ["right90", "Sağ profil"],
      ["left90", "Sol profil"],
    ]) {
      const pending = page.waitForResponse((r) =>
        r.url().endsWith("/api/validate"),
      );
      await page
        .getByLabel(label + " yükle", { exact: true })
        .setInputFiles(path.resolve(profileDir, slot + ".jpg"));
      const result = await (await pending).json();
      assert.equal(result.valid, true, JSON.stringify(result.issues));
    }
  }
  await page.getByRole("button", { name: "3D modeli oluştur" }).click();
  await page.locator(".editor h1").waitFor({ timeout: 120000 });
  await page.waitForFunction(
    () =>
      document.querySelector(".canvas-host canvas") &&
      !document.querySelector(".canvas-error"),
    {},
    { timeout: 30000 },
  );
  sessionId = new URL(page.url()).hash.split("/")[1].split("-")[0];
  ok(
    (profileDir ? "Beş kaynağın" : "Üç kaynağın") +
      " doğrulanması, iş üretimi ve ilk dokulu çizim (" +
      ((Date.now() - started) / 1000).toFixed(2) +
      " sn)",
  );
  const modelId = new URL(page.url()).hash.split("/")[1],
    modelUrl = url + "/api/models/" + modelId;
  const model = await (await ctx.request.get(modelUrl)).json();
  if (profileDir) {
    const sparse = model.meta.cameras.filter(
      (c) => c.observation_type === "profile_silhouette",
    );
    assert.equal(sparse.length, 2);
    await page.getByLabel("Karşılaştırma modu").selectOption("photo");
    const canvases = [];
    for (const cam of sparse) {
      await page.getByLabel("Karşılaştırma fotoğrafı").selectOption(cam.slot);
      await page.waitForFunction(
        (slot) =>
          document
            .querySelector(".photo-compare img")
            ?.src.includes("/" + slot + "/"),
        cam.slot,
      );
      await page.waitForTimeout(120);
      const png = await page
        .locator(".canvas-host canvas")
        .evaluate((c) => c.toDataURL("image/png"));
      canvases.push(png);
    }
    assert.notEqual(canvases[0], canvases[1]);
    await page.getByRole("button", { name: "Anatomi", exact: true }).click();
    await page.getByRole("button", { name: /Fotoğrafta düzelt/ }).click();
    const choices = await page
      .getByLabel("Etiket fotoğrafı")
      .locator("option")
      .evaluateAll((opts) => opts.map((o) => o.value));
    for (const cam of sparse) assert.ok(!choices.includes(cam.slot));
    assert.ok(choices.includes("front"));
    await page.getByRole("button", { name: /Fotoğrafta düzelt/ }).click();
    await page.getByRole("button", { name: "Araçlar", exact: true }).click();
    await page.getByLabel("Karşılaştırma modu").selectOption("single");
    ok(
      "Her iki profil siluetinde kamera eşleştirme ve 468 nokta gerektiren etiket seçiminden çıkarma",
    );
  }
  const geometrySource = await readFile(
    new URL("../src/geometry.ts", import.meta.url),
    "utf8",
  );
  const js = ts.transpileModule(geometrySource, {
    compilerOptions: {
      module: ts.ModuleKind.ESNext,
      target: ts.ScriptTarget.ES2022,
    },
  }).outputText;
  const { deform } = await import(
    "data:text/javascript;base64," + Buffer.from(js).toString("base64")
  );
  let maxError = 0;
  for (const tool of model.tools) {
    const parameters = { [tool.id]: tool.max },
      sides = tool.bilateral ? { [tool.id]: "left" } : {};
    const reference = await (
      await ctx.request.post(modelUrl + "/deform", {
        data: { parameters, sides },
      })
    ).json();
    const client = deform(model, parameters, sides);
    reference.vertices.flat().forEach((v, i) => {
      maxError = Math.max(maxError, Math.abs(v - client[i]));
    });
  }
  assert.ok(maxError < 0.00005, "TS/Python max diff " + maxError);
  ok(
    "12 araçta tarayıcı ve dışa aktarım geometri eşliği Δ < " +
      maxError.toExponential(2) +
      " mm",
  );
  assert.equal(await page.locator(".tool-slider").count(), 12);
  const slider = page.getByLabel("Burun ucu çıkıklığı", { exact: true });
  await slider.focus();
  await slider.press("ArrowRight");
  await slider.press("ArrowRight");
  const field = page.getByLabel("Burun ucu çıkıklığı değeri", { exact: true });
  assert.equal(await field.inputValue(), "0.2");
  await page.getByTitle("Geri al", { exact: true }).click();
  assert.equal(await field.inputValue(), "0.1");
  await page.getByTitle("İleri al", { exact: true }).click();
  assert.equal(await field.inputValue(), "0.2");
  await page.getByRole("button", { name: "Senaryo ekle" }).click();
  await slider.focus();
  await slider.press("ArrowRight");
  await page.getByRole("button", { name: "Senaryo A", exact: true }).click();
  assert.equal(await field.inputValue(), "0.2");
  ok("12 araç, geri/ileri ve bağımsız senaryo");
  for (const s of ["wire", "anatomy", "confidence", "heat", "texture"])
    await page.getByLabel("Yüzey görünümü").selectOption(s);
  for (const lock of ["photo", "grid"]) {
    await page.getByLabel("Karşılaştırma modu").selectOption(lock);
    await page.getByRole("button", { name: "Burun sırtı kemeri", exact: true }).click();
    assert.equal(await page.getByLabel("Karşılaştırma modu").inputValue(), "single");
    assert.equal(await page.locator(".camera-tabs .active").innerText(), "Sağ profil");
  }
  await page.getByLabel("Karşılaştırma modu").selectOption("side");
  await page.getByRole("button", { name: "Kanat tabanı genişliği", exact: true }).click();
  assert.equal(await page.getByLabel("Karşılaştırma modu").inputValue(), "side");
  assert.equal(await page.locator(".camera-tabs .active").innerText(), "Alt");
  ok("Araç kamerası fotoğraf ve açı panosundan açılıyor; yan yana modu korunuyor");
  await page.getByLabel("Karşılaştırma modu").selectOption("single");
  await page.getByRole("button", { name: "Ölçüm", exact: true }).click();
  await page.getByRole("button", { name: /Kolumella · taban–orta nokta/ }).click();
  assert.equal(await page.locator(".camera-tabs .active").innerText(), "Alt");
  await page.getByRole("button", { name: /Alın–burun açısı/ }).click();
  assert.equal(await page.locator(".camera-tabs .active").innerText(), "Sağ profil");
  await page.getByRole("button", { name: "Anatomi", exact: true }).click();
  await page
    .locator(".camera-tabs")
    .getByRole("button", { name: "Ön", exact: true })
    .click();
  await page.waitForTimeout(350);
  await page.getByRole("button", { name: "Yüzeyde boya" }).click();
  const canvas = page.locator(".canvas-host canvas"),
    rect = await canvas.boundingBox();
  await canvas.click({
    position: {
      x: Math.round(rect.width / 2),
      y: Math.round(rect.height * 0.48),
    },
  });
  await page.getByText(/1 \/ 96 iz/).waitFor({ timeout: 5000 });
  const saved = page.waitForResponse(
    (r) => r.request().method() === "POST" && r.url().endsWith("/landmarks"),
  );
  await page.getByRole("button", { name: "Düzeltmeleri uygula" }).click();
  const painted = await (await saved).json();
  assert.ok(
    Object.values(painted.brushes ?? {}).some((s) => s.length === 1),
    "painted stroke persisted",
  );
  await page.getByLabel("Yüzey görünümü").selectOption("texture");
  ok("Gerçek 3D yüzey fırçası ve anatomi kaydı");
  await page.getByRole("button", { name: "Araçlar", exact: true }).click();
  for (const s of ["side", "curtain", "overlay", "grid", "photo", "single"]) {
    await page.getByLabel("Karşılaştırma modu").selectOption(s);
    if (s === "photo") {
      await page.getByLabel("Karşılaştırma fotoğrafı").selectOption("right45");
      await page.waitForTimeout(350);
    }
    if (s === "curtain") {
      const handle = await page.locator(".curtain-handle").boundingBox();
      const canvas = await page.locator(".canvas-wrap").boundingBox();
      const y = handle.y + handle.height / 2;
      await page.mouse.move(handle.x + handle.width / 2, y);
      await page.mouse.down();
      await page.mouse.move(canvas.x + 0.72 * canvas.width, y, { steps: 8 });
      await page.mouse.up();
      assert.ok(Math.abs(Number(await page.getByLabel("Perdeyi sürükle").inputValue()) - 72) < 1);
    }
    if (out && (s === "side" || s === "photo"))
      await page.screenshot({ path: path.join(out, "model-" + s + ".png") });
  }
  ok("Doku/tel/maske/fark, ölçüm çizgisi ve altı karşılaştırma modu");
  let replayBuffer;
  for (const [format, test] of [
    ["json", "model_id"],
    ["glb", "glTF"],
    ["board", "PNG"],
  ]) {
    await page.getByRole("button", { name: "Dışa aktar", exact: true }).click();
    await page.getByLabel("Dosya biçimi").selectOption(format);
    const downloaded = page.waitForEvent("download");
    await page.getByRole("button", { name: "Dosyayı indir" }).click();
    const file = await downloaded,
      buf = await readFile(await file.path());
    if (format === "json") {
      replayBuffer = buf;
      const doc = JSON.parse(buf);
      assert.ok(doc[test]);
      assert.equal(doc.parameters.projection, 0.2);
    } else assert.ok(buf.subarray(0, 12).includes(Buffer.from(test)));
  }
  ok("Canlı JSON, dokulu GLB ve altı açı PNG paftası");
  await field.fill("1.4");
  await field.press("Enter");
  assert.equal(await field.inputValue(), "1.4");
  await page.getByRole("button", { name: "Dışa aktar", exact: true }).click();
  await page.locator("input[type=file]").setInputFiles({
    name: "replay.json",
    mimeType: "application/json",
    buffer: replayBuffer,
  });
  await page.waitForFunction(() => !document.querySelector(".modal-back"));
  assert.equal(await field.inputValue(), "0.2");
  ok("JSON ile etiketler, fırça izi, taraf ve parametrelerin geri yüklenmesi");
  await page.getByRole("button", { name: "Anatomi", exact: true }).click();
  await page.getByLabel("Etiket", { exact: true }).selectOption("nasion");
  await page.getByRole("button", { name: /Fotoğrafta düzelt/ }).click();
  const photo = page.getByTitle("Fotoğrafta doğru konumu seçin"),
    photoBox = await photo.boundingBox();
  const source =
    model.sources.find((s) => s.slot === "right45") ?? model.sources[0];
  await page.getByLabel("Etiket fotoğrafı").selectOption(source.slot);
  const uv = source.landmarks[model.landmarks.nasion];
  await photo.click({
    position: {
      x: Math.round((uv[0] + 0.002) * photoBox.width),
      y: Math.round(uv[1] * photoBox.height),
    },
  });
  const fitted = page.waitForResponse(
    (r) => r.request().method() === "POST" && r.url().endsWith("/landmarks"),
  );
  await page.getByRole("button", { name: "Düzeltmeleri uygula" }).click();
  const fittedModel = await (await fitted).json();
  assert.notEqual(fittedModel.id, model.id);
  assert.equal(
    fittedModel.parent_model ?? fittedModel.meta.parent_model,
    model.id.split("-")[1],
  );
  assert.ok(fittedModel.photo_points.length > 0);
  assert.ok(Object.values(fittedModel.brushes).some((v) => v.length === 1));
  await page.waitForURL("**/#model/" + fittedModel.id);
  await page.getByRole("button", { name: "Araçlar", exact: true }).click();
  assert.equal(await field.inputValue(), "0.2");
  ok(
    "Fotoğrafta iki boyutlu etiket düzeltmesi, yeni geometri kimliği, fırça ve senaryo korunumu",
  );
  await page.reload();
  await page.waitForSelector(".tool-slider");
  assert.equal(await field.inputValue(), "0.2");
  await page.setViewportSize({ width: 390, height: 844 });
  await page.waitForTimeout(300);
  assert.equal(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
    true,
  );
  if (out) await page.screenshot({ path: path.join(out, "model-mobile.png") });
  ok("Düzenlemelerin yeniden açılması ve mobil editör");
  assert.deepEqual(errors, []);
  if (out)
    await writeFile(
      path.join(out, "checks.json"),
      JSON.stringify(
        { checks, errors, model_id: new URL(page.url()).hash.split("/")[1] },
        null,
        2,
      ),
    );
} catch (e) {
  if (out) {
    await page
      .screenshot({ path: path.join(out, "failure.png") })
      .catch(() => {});
    await writeFile(
      path.join(out, "failure.txt"),
      String(e) +
        "\n" +
        errors.join("\n") +
        "\n" +
        (await page.locator("body").innerText()),
    );
  }
  throw e;
} finally {
  if (sessionId && process.env.RHINOVA_QA_KEEP !== "1")
    await ctx.request.delete(url + "/api/sessions/" + sessionId);
  await browser.close();
}
