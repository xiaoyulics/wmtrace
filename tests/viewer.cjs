// Optional browser regression test. Run from the repository root after wmtrace demo.
const { chromium } = require("playwright");
const { pathToFileURL } = require("node:url");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { execFileSync } = require("node:child_process");

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_PATH,
    headless: true,
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1350, height: 1000 },
      acceptDownloads: true,
    });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e));
    const read = (id) => page.locator("#" + id).textContent();
    await page.goto(pathToFileURL(process.argv[2] || "wmtrace.html").href);
    assert.equal(await read("rank"), "0.028");
    if (process.env.SCREENSHOT)
      await page.screenshot({ path: process.env.SCREENSHOT, fullPage: true });
    await page.click('[data-q="0"]');
    assert.equal(await read("rank"), "0.274");
    assert.equal(await read("fixed"), "0.023");
    await page.click('[data-q="46"]');
    assert.equal(await read("rank"), "0.005");
    await page.click("#dedup");
    const download = page.waitForEvent("download");
    await page.click("#save");
    const file = await (await download).path();
    assert.equal(JSON.parse(fs.readFileSync(file)).metadata.replay_plan.deduplicate, true);
    const result = JSON.parse(
      execFileSync(process.env.PYTHON || "python", ["-m", "wmtrace", "replay", file]),
    );
    assert.equal(await read("rank"), result.search_rank.toFixed(3));
    await page.selectOption("#width", "full");
    assert.equal(await read("rank"), await read("whole"));
    await page.click("#tab1");
    assert.equal(await read("any"), "77.53%");
    assert.deepEqual(await page.locator("#compare b").allTextContents(), [
      "77.80%",
      "15.12%",
      "1.08%",
    ]);
    await page.click("#single");
    assert.equal(await read("any"), "0.27%");
    await page.click("#column");
    assert.equal(await read("any"), "70.35%");
    await page.click("#clear");
    await page.click('[data-bit="23"]');
    assert.equal(await read("any"), "48.36%");
    await page.click("#lang");
    for (const w of [320, 390, 760, 950, 1130]) {
      await page.setViewportSize({ width: w, height: 900 });
      for (const id of ["tab0", "tab1"]) {
        await page.click("#" + id);
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      }
    }
    assert.deepEqual(errors, []);
    console.log("Browser interaction, Python export and layout checks passed.");
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
