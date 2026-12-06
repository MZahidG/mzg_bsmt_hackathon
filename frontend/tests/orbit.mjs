// Verify visible WebGL motion without writing source photographs or frames to disk.
import assert from "node:assert/strict";
import { chromium } from "@playwright/test";

const base = process.argv[2] ?? "http://127.0.0.1:8765";
const modelId = process.argv[3];
const oldModelId = process.argv[4];
if (!["127.0.0.1", "localhost"].includes(new URL(base).hostname)) {
  throw Error("Test için yerel bir RHINOVA adresi kullanın.");
}
const browser = await chromium.launch({
  channel: process.env.RHINOVA_BROWSER_EXE ? undefined : "chrome",
  executablePath: process.env.RHINOVA_BROWSER_EXE,
  args: [
    process.platform === "darwin"
      ? "--use-angle=metal"
      : "--enable-unsafe-swiftshader",
  ],
});
const metrics = {};
const errors = [];
const navigationChecks = [];
const sample = async (page) =>
  page.locator(".canvas-host canvas").evaluate((canvas) => {
    const copy = document.createElement("canvas");
    copy.width = 120;
    copy.height = 100;
    const ctx = copy.getContext("2d");
    ctx.drawImage(canvas, 0, 0, copy.width, copy.height);
    return Array.from(ctx.getImageData(0, 0, copy.width, copy.height).data);
  });
function changed(before, after, label, lo = 0, hi = 120) {
  let count = 0,
    total = 0;
  for (let pixel = 0; pixel < before.length / 4; pixel++) {
    const x = pixel % 120;
    if (x < lo || x >= hi) continue;
    const i = 4 * pixel;
    if ([0, 1, 2].some((k) => Math.abs(before[i + k] - after[i + k]) > 14))
      count++;
    total++;
  }
  metrics[label] = +(count / total).toFixed(4);
  return metrics[label];
}
async function openModel(page) {
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto(modelId ? base + "/#model/" + modelId : base);
  if (!modelId)
    await page
      .getByRole("button", { name: "3D modeli aç", exact: true })
      .click();
  await page.getByRole("button", { name: "Modeli 360° döndür" }).waitFor();
}
async function dragMouse(page, fraction = 0.4) {
  const rect = await page.locator(".canvas-host canvas").boundingBox();
  const x = rect.x + rect.width * fraction,
    y = rect.y + rect.height * 0.46;
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + Math.min(90, rect.width * 0.25), y + 16, {
    steps: 10,
  });
  await page.mouse.up();
  await page.waitForTimeout(470);
}
async function touchMove(cdp, from, to) {
  const pts = (positions) =>
    positions.map(([x, y], n) => ({
      x,
      y,
      id: n + 1,
      radiusX: 4,
      radiusY: 4,
      force: 0.45,
    }));
  await cdp.send("Input.dispatchTouchEvent", {
    type: "touchStart",
    touchPoints: pts(from),
  });
  for (let i = 1; i <= 8; i++) {
    const positions = from.map(([x, y], n) => [
      x + ((to[n][0] - x) * i) / 8,
      y + ((to[n][1] - y) * i) / 8,
    ]);
    await cdp.send("Input.dispatchTouchEvent", {
      type: "touchMove",
      touchPoints: pts(positions),
    });
  }
  await cdp.send("Input.dispatchTouchEvent", {
    type: "touchEnd",
    touchPoints: [],
  });
}
try {
  const desktop = await browser.newContext({
    viewport: { width: 1366, height: 850 },
  });
  const page = await desktop.newPage();
  await openModel(page);
  let before = await sample(page);
  const front = before;
  await page.getByRole("button", { name: "Arka", exact: true }).click();
  await page.waitForTimeout(430);
  assert.ok(changed(front, await sample(page), "back_view") > 0.025);
  await page
    .getByRole("button", { name: "Burun yakın plan", exact: true })
    .click();
  await page.waitForTimeout(430);
  assert.ok(changed(front, await sample(page), "nostril_closeup") > 0.14);
  await page
    .locator(".camera-tabs")
    .getByRole("button", { name: "Ön", exact: true })
    .click();
  await page.waitForTimeout(430);
  assert.ok(changed(front, await sample(page), "return_to_front") < 0.01);
  before = await sample(page);
  await dragMouse(page);
  assert.ok(changed(before, await sample(page), "desktop_drag") > 0.025);
  before = await sample(page);
  await page.mouse.wheel(0, -180);
  await page.waitForTimeout(280);
  assert.ok(changed(before, await sample(page), "desktop_wheel_zoom") > 0.025);
  const canvas = page.locator(".canvas-host canvas");
  before = await sample(page);
  await canvas.press("ArrowRight");
  await page.waitForTimeout(100);
  assert.ok(changed(before, await sample(page), "keyboard_turn") > 0.025);
  await page.getByRole("button", { name: "Modeli 360° döndür" }).click();
  before = await sample(page);
  await page.waitForTimeout(850);
  assert.ok(changed(before, await sample(page), "rotation_playback") > 0.025);
  await page.getByRole("button", { name: "Otomatik dönüşü durdur" }).click();
  await page.waitForTimeout(150);
  before = await sample(page);
  await page.waitForTimeout(350);
  assert.ok(changed(before, await sample(page), "paused") < 0.001);
  await page.getByLabel("Karşılaştırma modu").selectOption("side");
  before = await sample(page);
  await dragMouse(page, 0.72);
  const after = await sample(page);
  assert.ok(changed(before, after, "side_original", 0, 60) > 0.015);
  assert.ok(changed(before, after, "side_edited", 60, 120) > 0.015);
  await page.getByLabel("Karşılaştırma modu").selectOption("photo");
  await page.getByRole("button", { name: "Serbest 3D" }).waitFor();
  assert.equal(
    await page.getByTitle("Yakınlaştır", { exact: true }).isDisabled(),
    true,
  );
  await page.getByRole("button", { name: "Serbest 3D" }).click();
  assert.equal(
    await page.getByLabel("Karşılaştırma modu").inputValue(),
    "single",
  );
  if (oldModelId) {
    await page.goto(base + "/#model/" + oldModelId);
    const latest = page.getByRole("link", { name: "Güncel modeli aç" });
    await latest.waitFor();
    const destination = await latest.getAttribute("href");
    assert.ok(
      destination.startsWith("#model/" + oldModelId.split("-")[0] + "-"),
    );
    assert.notEqual(destination, "#model/" + oldModelId);
    const reloaded = page.waitForResponse(
      (reply) =>
        new URL(reply.url()).pathname ===
          "/api/models/" + destination.split("/")[1] && reply.ok(),
    );
    await latest.click();
    await reloaded;
    await latest.waitFor({ state: "hidden" });
    await page.waitForURL("**/" + destination);
    await page.getByRole("button", { name: "Modeli 360° döndür" }).waitFor();
    assert.equal(await latest.count(), 0);
    await page.goBack();
    await latest.waitFor();
    assert.equal(new URL(page.url()).hash, "#model/" + oldModelId);
    navigationChecks.push("older_revision_opens_latest_and_back");
  }
  const retainedLink = page.url();
  await page.goto(base);
  await page.getByRole("heading", { name: "Yeni simülasyon" }).waitFor();
  await page.goBack();
  await page.getByRole("button", { name: "Modeli 360° döndür" }).waitFor();
  assert.equal(page.url(), retainedLink);
  navigationChecks.push("root_clears_editor_and_back_restores_model");
  await page.getByRole("button", { name: "Çalışma alanlarına dön" }).click();
  await page.getByRole("button", { name: "Çekimleri düzenle" }).first().click();
  assert.equal(await page.locator(".capture-config .count b").innerText(), "3");
  assert.equal(
    await page.getByRole("button", { name: "3D modeli oluştur" }).isEnabled(),
    true,
  );
  await page.getByRole("button", { name: /Video ve ek açılar/ }).click();
  assert.equal(await page.getByLabel("Arka saç yükle").count(), 1);
  assert.equal(await page.getByLabel("Alt yükle").count(), 1);
  navigationChecks.push("existing_session_ready_for_added_captures");
  await desktop.close();

  const mobile = await browser.newContext({
    viewport: { width: 390, height: 844 },
    isMobile: true,
    hasTouch: true,
    deviceScaleFactor: 1,
  });
  const phone = await mobile.newPage();
  await openModel(phone);
  const rect = await phone.locator(".canvas-host canvas").boundingBox();
  const x = rect.x + rect.width / 2,
    y = rect.y + rect.height * 0.45;
  const cdp = await mobile.newCDPSession(phone);
  before = await sample(phone);
  await touchMove(cdp, [[x - 40, y]], [[x + 55, y + 12]]);
  await phone.waitForTimeout(450);
  assert.ok(changed(before, await sample(phone), "one_finger_drag") > 0.025);
  before = await sample(phone);
  await touchMove(
    cdp,
    [
      [x - 26, y],
      [x + 26, y],
    ],
    [
      [x - 52, y],
      [x + 52, y],
    ],
  );
  await phone.waitForTimeout(350);
  assert.ok(changed(before, await sample(phone), "two_finger_pinch") > 0.025);
  await mobile.close();
  assert.deepEqual(errors, []);
  console.log(
    JSON.stringify({
      changed_pixel_fractions: metrics,
      navigation: navigationChecks,
      page_errors: errors,
    }),
  );
} finally {
  await browser.close();
}
