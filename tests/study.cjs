// Run on a portable demo, or on a live registry with both example models and adaptive.
const { chromium } = require("playwright");
const { pathToFileURL } = require("node:url");
const fs = require("node:fs"),
  os = require("node:os"),
  path = require("node:path");
const assert = require("node:assert/strict");

(async () => {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME_PATH });
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "wmtrace-"));
  const target = process.argv[2] || "propagation.html",
    live = target.startsWith("http");
  const errors = [];
  try {
    const page = await (await browser.newContext()).newPage({ viewport: { width: 1370, height: 1050 } });
    page.setDefaultTimeout(45000);
    page.on("pageerror", (e) => {
      errors.push(e.message);
      console.error(e.message);
    });
    const id = (x) => page.locator("#" + x),
      txt = (x) => id(x).innerText(),
      click = (x) => id(x).click(),
      pick = (x, v) => id(x).selectOption(v);
    const ready = async (url) => {
      await page.goto(url.startsWith("http") ? url : pathToFileURL(url).href);
      await id("work").waitFor();
    };
    const save = async (label) => {
      await click("export");
      const downloaded = page.waitForEvent("download");
      await id("body").getByText(label, { exact: true }).click();
      const file = await downloaded,
        dest = path.join(tmp, file.suggestedFilename());
      await file.saveAs(dest);
      if (await id("dialog").isVisible()) await click("close");
      return dest;
    };
    await ready(target);
    assert.match(await txt("counts"), /768/);
    assert.match(await txt("splitNote"), /11 matching/);
    assert.match(await txt("meta"), /Trial 106/);
    const opened = page.context().waitForEvent("page");
    await click("atlas");
    const atlas = await opened;
    await atlas.locator("#desk").waitFor();
    assert.match(await atlas.locator("#identity").innerText(), /Trial 106/);
    assert.match(await atlas.locator("#step").innerText(), /\+12/);
    await atlas.close();
    await page.bringToFront();
    assert.match(await txt("estimate"), /24\.9%.*19\.8%.*29\.9%/s);
    await page.locator('#chart circle[data-target="gamma"][data-lag="8"]').click();
    assert.match(await txt("clock"), /#12.*\+8/);
    const fromTrial = (await txt("meta")).match(/Seed (\d+)/)[1],
      fromPrompt = (await txt("question")).slice(2).trim();
    await click("expand");
    assert.match(await txt("pTime"), /#12.*\+8/);
    await click("pNext");
    if (live) {
      await click("pStudy");
      assert.equal(await id("positions").inputValue(), "4");
      assert.equal(await id("seeds").inputValue(), fromTrial);
      assert.equal(await id("prompts").inputValue(), fromPrompt);
      await click("close");
    } else await click("pBack");
    assert.match(await txt("clock"), /#13.*\+9/);
    await click("prev");
    await click("newer");
    await click("older");
    await pick("reference", "kgw");
    assert.match(await txt("estimate"), /\+7\.6 pp/);
    assert.match(await txt("sample"), /185 matched/);
    await id("swap").getByText("KGW").click();
    assert.match(await txt("nameB"), /KGW/);
    await click("complete");
    assert.match(await txt("sample"), /177 matched/);
    await click("complete");
    await click("conditional");
    assert.match(await txt("sample"), /21 matched/);
    assert.match(await txt("estimate"), /CI unavailable/);
    await click("clear");
    await page.locator('[data-breakdown="model"]').click();
    assert.equal(await page.locator("#breakdown svg").count(), 2);
    await page.locator(".stratumTitle").first().click();
    assert.equal(await id("model").inputValue(), "0");
    await pick("cluster", "prompt");
    await page.locator('[data-breakdown="prompt"]').click();
    assert.equal(await page.locator("#breakdown svg").count(), 6);
    await page.locator(".stratumTitle").nth(1).click();
    assert.match(await txt("note"), /Only one block/);
    await pick("metric", "remaining");
    await pick("metric", "tv");
    await click("ci");
    await click("ci");
    await click("clear");
    await pick("metric", "different");
    await pick("cluster", "seed");
    await page.locator('[data-breakdown="map"]').click();
    assert.equal(await page.locator("#matrix canvas").count(), 4);
    await page
      .locator("#matrix canvas")
      .first()
      .click({ position: { x: 2, y: 3 } });
    assert.match(await txt("clock"), /\+0$/);
    await page.locator('[data-breakdown="sensitivity"]').click();
    assert.match(await txt("sensitivity"), /20.7%/);
    assert.match(await txt("sensitivity"), /5.66/);
    await id("sensitivity").getByText("22 ↗").click();
    assert.match(await txt("splitNote"), /matching/);
    await page.locator('#key [data-target="gamma"]').click();
    await page.locator('#chart circle[data-target="gamma"][data-lag="8"]').click();
    const csv = fs
      .readFileSync(await save("Curves CSV"), "utf8")
      .trim()
      .split("\n");
    assert.equal(csv.length, 97);
    assert.match(csv[0], /indices/);
    const xml = fs.readFileSync(await save("Figure SVG"), "utf8");
    assert(
      await page.evaluate(
        (s) => !new DOMParser().parseFromString(s, "image/svg+xml").querySelector("parsererror"),
        xml,
      ),
    );
    console.log("Replay, paired CIs, filters, stratified plots, CSV and SVG passed.");
    for (const width of [320, 390, 768, 1024, 1370]) {
      await page.setViewportSize({ width, height: 960 });
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    }
    if (live) {
      const arena = await page.context().newPage();
      await arena.goto(new URL("/arena#fork", target).href);
      const opening = page.context().waitForEvent("page");
      await arena.locator("#pStudy").click();
      const batch = await opening;
      await batch.locator("#positions").waitFor();
      assert.equal(await batch.locator("#positions").inputValue(), "12");
      assert.equal(await batch.locator("#source").inputValue(), "kgw");
      assert.equal(await batch.locator("#horizon").inputValue(), "32");
      assert.equal(await batch.locator("#targets input:checked").inputValue(), "plain");
      assert.equal(new URL(batch.url()).hash, "");
      await batch.close();
      await arena.close();
      await click("new");
      await id("models").locator('[value="smol-360m"]').check();
      await pick("source", "kgw");
      for (const b of await id("targets").locator("input:enabled").all()) {
        await b.setChecked(["adaptive", "plain"].includes(await b.inputValue()));
      }
      for (const [field, value] of Object.entries({
        prompts: "Describe a starry sky.",
        seeds: "17, 31",
        positions: "1, 3",
        horizon: "4",
      }))
        await id(field).fill(value);
      assert.match(await txt("design"), /16 planned/);
      await click("run");
      await click("pause");
      await id("discard").waitFor({ timeout: 120000 });
      await click("pause");
      await page.waitForFunction(
        () => document.getElementById("progress").hidden || !document.getElementById("discard").hidden,
        null,
        { timeout: 120000 },
      );
      assert(await id("progress").isHidden(), await txt("jobNote"));
      assert.match(await txt("counts"), /16/);
      await pick("at", "1");
      await pick("model", "1");
      assert.match(await txt("meta"), /360M/);
      assert.match(await txt("nameB"), /KGW/);
      assert.match(await txt("clock"), /#5.*\+2/);
      console.log("Live reverse switch, plugin, two models, two fork sites and pause/resume passed.");
    }
    const report = await save("Study JSON.gz");
    if (process.env.STUDY_JSON) fs.copyFileSync(report, process.env.STUDY_JSON);
    await click("next");
    const clock = await txt("clock"),
      meta = await txt("meta");
    const file = await save("Interactive HTML");
    await ready(file);
    assert(await id("arena").isHidden());
    assert.equal(await txt("clock"), clock);
    assert.equal(await txt("meta"), meta);
    await id("file").setInputFiles(report);
    await page.waitForFunction(() =>
      document.getElementById("foot").textContent.includes("Local recording"),
    );
    assert.deepEqual(errors, []);
    console.log("Verified portable HTML and reimport of raw study.", live ? "live" : "offline");
  } finally {
    await browser.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
