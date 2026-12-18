// Optional end-to-end check. Pass an HTML file or a running debugger URL.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const { pathToFileURL } = require("node:url");
const fs = require("node:fs");
const target = process.argv[2] || "debugger.html",
  live = target.startsWith("http://");
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME_PATH, headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1390, height: 1000 } });
    page.setDefaultTimeout(18000);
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
    assert.equal(await page.getAttribute("html", "lang"), "en");
    if (process.env.COVER)
      await page.screenshot({ path: process.env.COVER, clip: { x: 0, y: 0, width: 1390, height: 993 } });
    if (process.env.SCREENSHOT) await page.screenshot({ path: process.env.SCREENSHOT, fullPage: true });
    assert.match(await val("tokenA"), /dusty/);
    assert.match(await val("tokenB"), /forgotten/);
    assert.match(await val("b"), /blank space/);
    assert.match(await val("difference"), /25\/32/);
    assert.match(await val("position"), /54.9%/);
    assert.equal(await val("sentence"), await page.evaluate(() => tape.text));
    await click("promptbtn");
    assert.match(await val("prompt"), /radio astronomer/);
    await click("promptbtn");
    await page.locator("#scrub").fill("95");
    assert.equal(await val("clock"), "96 / 96");
    await page.keyboard.press("ArrowLeft");
    assert.equal(await val("clock"), "95 / 96");
    await page.locator("#scrub").fill("11");
    if (await page.isVisible("#enter")) {
      assert.equal(await val("presetName"), "Watermark off");
      await click("enter");
      assert.equal(await val("clock"), "12 / 43");
      await click("back");
      assert.equal(await val("clock"), "12 / 96");
    }
    await click("showRipple");
    assert.ok(await page.isVisible("#echo"));
    const csvDownload = page.waitForEvent("download");
    await click("rippleCSV");
    const csv = fs.readFileSync(await (await csvDownload).path(), "utf8");
    assert.equal(csv.trim().split("\n").length, 12881);
    await page.locator("#echo").click({ position: { x: 82, y: 8 } });
    assert.notEqual(await val("clock"), "12 / 96");
    await click("goto");
    assert.equal(await val("presetName"), "One step off");
    await page.locator("#sentence button").nth(11).click();
    await click("showMicro");
    await click("showMap");
    assert.match(await val("regions"), /dusty/);
    assert.match(await val("regions"), /forgotten/);
    await page.locator("#regions button").filter({ hasText: "dusty" }).first().click();
    assert.match(await val("tokenB"), /dusty/);
    await click("showMicro");
    await click("preset");
    await page.click('[data-mode="pulse"]');
    assert.match(await val("b"), /crimson/);
    assert.match(await val("difference"), /19\/32/);
    await page.locator("#tBody button").first().click();
    assert.match(await val("why"), /forced/);
    await click("reset");
    await click("once");
    assert.match(await val("difference"), /19\/32/);
    await click("next");
    assert.equal(await val("clock"), "13 / 96");
    await click("prev");
    await click("nextflip");
    assert.equal(await val("clock"), "13 / 96");
    await page.locator("#sentence button").nth(46).click();
    assert.match(await val("tokenB"), /melody/);
    await click("preset");
    await page.click('[data-mode="off"]');
    assert.match(await val("b"), /shivers/);
    await click("preset");
    await page.click('[data-mode="strong"]');
    assert.match(await val("b"), /dead past/);
    await click("reset");
    const agreement = await page.evaluate(() => {
      const batch = [];
      for (let i = 0; i < states.length; i++) {
        for (const [k, seq] of Object.entries(tape.atlas.branches)) {
          const s = tape.steps[i],
            c = settings(s, k),
            r = race(s.rows, c.p),
            e = entry(s, c.f ?? r.winner, r);
          if (e.some((v, j) => Math.abs(v - seq[i][0][j]) > 1e-10)) batch.push([i, k]);
        }
      }
      return batch;
    });
    assert.deepEqual(agreement, []);
    await click("showMap");
    await page.click("#heat button:nth-of-type(14)");
    await page.locator("#bias").fill("1.25");
    await page.locator("#top_k").fill("25");
    await page.locator("#top_p").fill("0.85");
    await page.locator("#temperature").fill("0.9");
    if (live) {
      await page.selectOption("#horizon", "8");
      await click("fork");
      await page.waitForFunction(() => !busy, null, { timeout: 180000 });
      console.log("fork", await val("notice"), await val("b"));
      assert.ok(await page.isVisible("#enter"));
      assert.equal(await val("fork"), "Generate branch B");
      const originalB = await val("b");
      await click("next");
      await click("reset");
      await click("recent");
      await page.locator(".recents button").first().click();
      assert.equal(await val("clock"), "47 / 96");
      assert.equal(await val("b"), originalB);
      assert.equal(await val("biasVal"), "1.25");
      await click("export");
      const pending = page.waitForEvent("download");
      await page.getByText("Share paired HTML").click();
      const report = await pending;
      assert.ok(report.suggestedFilename().endsWith(".html"));
      const file = await report.path();
      const html = fs.readFileSync(file, "utf8");
      assert.ok(!html.includes(await page.evaluate(() => payload.auth)));
      const pair = await browser.newPage();
      fs.writeFileSync(file + ".html", html);
      await pair.goto(pathToFileURL(file + ".html").href);
      assert.equal(await pair.locator("#b").textContent(), await val("b"));
      await pair.click("#enter");
      assert.equal(await pair.locator("#clock").textContent(), "47 / 54");
      await pair.close();
      await click("close");
      await click("enter");
      assert.equal(await val("clock"), "47 / 54");
      await click("back");
      assert.equal(await val("clock"), "47 / 96");
      await click("showRipple");
      await click("new");
      await page.fill("textarea", "Name a blue planet in one short sentence.");
      await page.locator('input[type="number"]').nth(1).fill("10");
      await page.click("#body .primary");
      await page.waitForFunction(() => !busy, null, { timeout: 90000 });
      console.log("fresh prompt", await val("sentence"));
      assert.ok(await page.isVisible("#back"));
      await click("back");
    } else {
      await click("fork");
      assert.ok(await page.isVisible("dialog"));
      await click("close");
    }
    await click("reset");
    await click("export");
    const request = page.waitForEvent("download");
    await page.locator("#body button").first().click();
    const saved = JSON.parse(fs.readFileSync(await (await request).path()));
    assert.equal(saved.steps.length, 96);
    await click("close");
    await click("lang");
    await click("lang");
    await click("reset");
    await click("play");
    await page.waitForTimeout(850);
    await click("play");
    for (const width of [375, 320, 768, 1024, 1300]) {
      await page.setViewportSize({ width, height: 900 });
      if (width === 375 && process.env.MOBILE)
        await page.screenshot({ path: process.env.MOBILE, fullPage: true });
      assert.equal(
        await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
        true,
        "Overflow at " + width,
      );
    }
    assert.deepEqual(errors, []);
    console.log(
      "Passed playback, 480 first draws, controls, exports and responsive layout",
      live ? "with CPU generation" : "offline",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
