// Browser test for the bundled demo and a local server with both models and the example plugin.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const { pathToFileURL } = require("node:url");
const fs = require("node:fs");
const target = process.argv[2] || "arena.html",
  live = target.startsWith("http://");
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH, headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1390, height: 1020 } });
    page.setDefaultTimeout(16000);
    const errors = [];
    page.on("pageerror", (e) => {
      console.error(e);
      errors.push(e.message);
    });
    page.on("console", (m) => {
      if (m.type() === "error") console.error(m.text());
    });
    await page.goto(live ? target : pathToFileURL(target).href, { timeout: 60000 });
    const val = (id) => page.locator("#" + id).textContent();
    const click = (id) => page.locator("#" + id).click();
    const words = () => page.locator(".word").allTextContents();
    if (process.env.COVER) await page.screenshot({ path: process.env.COVER });
    assert.equal(await val("clock"), "12 / 48");
    assert.deepEqual(await words(), ["of", "star", "space", "us", "astronomer"]);
    await click("fixed");
    assert.deepEqual(await words(), Array(5).fill("of"));
    if (process.env.FIXED) await page.screenshot({ path: process.env.FIXED });
    await click("details");
    assert.equal(await page.locator("tbody tr").count(), 5);
    await page.selectOption("#reference", "1");
    await page.locator(".plot input").first().fill("16");
    assert.equal(await val("clock"), "17 / 48");
    await page.click('[data-tab="pairs"]');
    await page.locator(".pair:enabled").first().click();
    await click("own");
    await click("cross");
    assert.match(await val("inspector"), /share a tokenizer/);
    await page.locator("#models button").first().click();
    await click("texts");
    await page.selectOption("#reference", "0");
    await page.locator(".passage").first().locator("button").nth(7).click();
    assert.deepEqual(await words(), ["veteran", "of", "bright", "he", "distant"]);
    await click("fixed");
    assert.deepEqual(await words(), ["veteran", "old", "veteran", "veteran", "old"]);
    await click("export");
    async function saved(label) {
      const download = page.waitForEvent("download");
      await page.getByText(label, { exact: true }).click();
      return (await download).path();
    }
    const csv = fs.readFileSync(await saved("Steps CSV"), "utf8");
    assert.equal(csv.trim().split("\n").length, 481);
    const file = await saved("Interactive HTML"),
      html = fs.readFileSync(file, "utf8");
    assert.ok(html.includes("connect-src 'none'"));
    if (live) assert.ok(!html.includes(await page.evaluate(() => config.auth)));
    fs.writeFileSync(file + ".html", html);
    const offline = await browser.newPage();
    await offline.goto(pathToFileURL(file + ".html").href);
    assert.deepEqual(await offline.locator(".word").allTextContents(), await words());
    assert.equal(await offline.locator("#new").textContent(), "Run locally");
    await offline.close();
    const json = await saved("Recording JSON");
    await click("close");
    await page.setInputFiles("#file", json);
    await page.waitForFunction(
      () => document.querySelector("#notice").textContent === "Recording opened locally",
    );
    await click("own");
    await click("next");
    await click("play");
    await page.waitForTimeout(1000);
    await click("play");
    if (live) {
      await click("new");
      await page.fill("#promptInput", "Describe a hidden forest in one vivid sentence.");
      await page.fill("#input-steps", "6");
      await page.fill("#input-seed", "321");
      await page.locator("fieldset").first().getByRole("checkbox").first().check();
      await page.locator("fieldset").first().getByRole("checkbox").nth(1).check();
      await click("run");
      await page.waitForFunction(() => !busy, null, { timeout: 180000 });
      console.log(await val("notice"));
      assert.equal(await val("prompt"), "Describe a hidden forest in one vivid sentence.");
      assert.equal(await page.locator("#models button").count(), 2);
      assert.equal(await page.locator(".passage").count(), 5);
      assert.equal(
        await page.evaluate(() =>
          report.models.every((m) => m.noise_sha256.join() === report.models[0].noise_sha256.join()),
        ),
        true,
      );
      await click("history");
      await page.locator(".recent").last().click();
    } else {
      await click("new");
      assert.match(await val("body"), /--plugin/);
      await click("close");
    }
    for (const width of [375, 320, 768, 1024, 1300]) {
      await page.setViewportSize({ width, height: 900 });
      if (width === 375 && process.env.MOBILE)
        await page.screenshot({ path: process.env.MOBILE, fullPage: true });
      for (const name of ["texts", "details", "cross"]) {
        await click(name);
        assert.equal(
          await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
          true,
          "Overflow at " + width + " " + name,
        );
      }
    }
    assert.deepEqual(errors, []);
    console.log(
      "Passed paired draws, fixed prefixes, five algorithms, model switching, export, reimport and layout",
      live ? "with two fresh CPU runs" : "offline",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
