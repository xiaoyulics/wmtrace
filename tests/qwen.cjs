// Run with node tests/qwen.cjs qwen.html after wmtrace qwen --html qwen.html.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");

(async () => {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME_PATH });
  const target = process.argv[2] || "qwen.html";
  const url = target.startsWith("http") ? target : pathToFileURL(target).href;
  const errors = [];
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
    page.setDefaultTimeout(15000);
    page.on("pageerror", (e) => {
      errors.push(e.message);
      console.error(e.message);
    });
    const id = (key) => page.locator("#" + key);
    const txt = (key) => id(key).innerText();
    const click = (key) => id(key).click();
    const pick = (key, value) => id(key).selectOption(String(value));
    const state = () =>
      page.evaluate(() => {
        const hash = new URLSearchParams(location.hash.slice(1));
        return { id: hash.get("case"), lag: Number(hash.get("lag")), mode: hash.get("view") };
      });
    const fits = async (width) => {
      assert(
        await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
        "Horizontal overflow at " + width,
      );
    };
    await page.goto(url.split("#")[0] + "#case=qwen-0-1-47-gamma&lag=11");
    await page.locator("#chart polyline").first().waitFor();
    const arms = await page.locator("#key button").count();
    assert(arms >= 3);
    assert.equal(await page.locator("#chart polyline").count(), arms);
    assert.equal(await page.locator("#swap button").count(), arms);
    assert.equal((await state()).lag, 11);
    assert.match(await txt("heading"), /watermark/i);
    assert.match(await txt("population"), /1,536/);
    assert.match(await txt("splitNote"), /10 matching tokens/);
    assert.match(await txt("twins"), /Unigram/);
    const winners = await page.locator("#raceRows tr td:nth-child(2)").allTextContents();
    assert.deepEqual(winners, ["noticed", "recognized"]);
    const initial = await state();
    await click("compare");
    assert.equal(await id("compareTarget").inputValue(), "gamma");
    assert.equal(await id("compareReference").inputValue(), "kgw");
    const compareUrl = page.url();
    assert.match(compareUrl, /&against=kgw/);
    assert.equal(await txt("pairZero"), "866 of 1,536 pairs");
    assert.equal(await txt("pairCount"), "812 of 1,523 pairs");
    assert.match(await txt("pairScope"), /1 pair remains/);
    assert.match(await txt("pairTriple"), /199/);
    await click("pairNext");
    assert.equal(await txt("pairCount"), "805 of 1,517 pairs");
    assert.match(await txt("pairScope"), /95% CI 51\.0% to 55\.2%/);
    await click("pairPrev");
    assert.match(await txt("pairFirst"), /noticed.*recognized.*identified/);
    // Check both copy actions without changing the computer's real clipboard.
    await page.evaluate(() => {
      Object.defineProperty(navigator, "clipboard", {
        value: {
          writeText: async (value) => {
            window.copied = value;
          },
        },
      });
    });
    await click("pairAgent");
    assert.equal(
      await page.evaluate(() => window.copied),
      'wmtrace agent qwen_compare \'{"model":0,"target":"gamma","reference":"kgw","lag":11,"panel_id":"f91d828ea5f043ab0cfd04094cab853d517d2b69d0abf0f491a9a672e24a8ffa"}\'',
    );
    await click("pairLink");
    assert.equal(
      await page.evaluate(() => window.copied),
      compareUrl.startsWith("file:") ? new URL(compareUrl).hash : compareUrl,
    );
    await pick("compareReference", "unigram");
    assert.match(await txt("pairEvent"), /All 48 recorded IDs match/);
    assert.equal((await state()).lag, 11);
    await click("compareSwap");
    assert.equal((await state()).id, "qwen-0-1-47-unigram");
    await click("pairShared");
    assert.match(await txt("pairEvent"), /Same first winner/);
    await click("pairTriple");
    assert.match(await txt("pairEvent"), /chose different winners/);
    assert.equal((await state()).lag, 0);
    await click("pairNext");
    assert.equal((await state()).lag, 1);
    await click("pairDifferent");
    assert(
      await page.evaluate(() => {
        const row = pair.rows[pair.index];
        return row.target.b_ids[pair.lag] !== row.reference.b_ids[pair.lag];
      }),
    );
    await page.keyboard.press("Escape");
    assert.deepEqual(await state(), initial);
    await page.goto(compareUrl);
    await page.reload();
    await id("compareDialog").waitFor();
    assert.equal(await txt("pairCount"), "812 of 1,523 pairs");
    await id("pairSeek").focus();
    await page.keyboard.press("End");
    assert.equal(await txt("pairCount"), "755 of 1,381 pairs");
    assert.match(await txt("pairScope"), /14 pairs remain/);
    await pick("compareTarget", "unigram");
    const chosen = await state();
    await click("pairOpen");
    assert.deepEqual(await state(), chosen);
    assert(!page.url().includes("against="));
    await page.goto(url.split("#")[0] + "#case=qwen-0-1-47-gamma&lag=11");
    await page.waitForFunction(() => document.getElementById("arm").value === "gamma");
    await click("all");
    assert.equal(await page.locator("#dialog td.highlight").count(), 2);
    await click("close");
    await page.locator('#swap [data-arm="unigram"]').click();
    assert.equal((await state()).id, "qwen-0-1-47-unigram");
    assert.equal((await state()).lag, 11);
    if (await page.locator('#swap [data-arm="delta"]').count()) {
      await pick("arm", "delta");
      assert.equal(
        await page.locator("#raceRows tr:nth-child(2) td:nth-child(5)").innerText(),
        "100.0%",
      );
    }
    await pick("arm", "gamma");
    await click("ci");
    assert.equal(await page.locator("#chart polygon").count(), 0);
    await click("ci");
    assert.equal(await page.locator("#chart polygon").count(), 1);
    await pick("metric", "delta");
    assert.match(await txt("rate"), /pp/);
    assert.match(await txt("sample"), /matched trials/);
    assert(await page.evaluate(() => ids.length === point.vs_kgw.n));
    await page.locator('#chart [data-target="gamma"][data-lag="8"]').click({ force: true });
    assert.equal((await state()).lag, 8);
    assert(await page.evaluate(() => ids.includes(trial.id)));
    await pick("metric", "rate");
    await pick("arm", "gamma");
    await click("resplit");
    assert(
      await page.evaluate(() => differs(trial, 0) && differs(trial, lag) && !differs(trial, lag - 1)),
    );
    await click("older");
    const previous = await state();
    await click("newer");
    assert.notEqual((await state()).id, previous.id);
    await click("zero");
    await click("next");
    assert.equal((await state()).lag, 1);
    await click("prev");
    await click("play");
    await page.waitForFunction(
      () => Number(new URLSearchParams(location.hash.slice(1)).get("lag")) > 0,
    );
    await click("play");
    await page.locator('#wordsA [data-lag="4"]').click();
    assert.equal((await state()).lag, 4);
    await pick("prompt", 2);
    await pick("seed", 8);
    await pick("model", 1);
    assert.equal((await state()).id, "qwen-1-2-8-gamma");
    assert.equal((await state()).lag, 4);
    await click("map");
    assert.equal(await id("chart").isVisible(), false);
    assert.equal(await id("grid").isVisible(), true);
    await id("grid").click();
    const grid = await state();
    await page.keyboard.press("ArrowRight");
    assert.notEqual((await state()).id, grid.id);
    assert.equal((await state()).lag, 4);
    await click("detect");
    assert.equal(await page.locator("#limitRows tr").count(), arms);
    assert.match(await txt("level"), /1\.0%/);
    assert.match(await txt("observed"), /of 64 seeds/);
    await page.locator('#limitRows [data-arm="kgw"]').click();
    assert((await state()).id.endsWith("-kgw"));
    await click("limitHelp");
    assert.match(await txt("body"), /independent/);
    await click("close");
    const selected = await state();
    await page.reload();
    await id("limits").waitFor();
    assert.deepEqual(await state(), selected);
    await click("agent");
    assert((await txt("command")).includes(selected.id));
    await click("close");
    await click("export");
    const [download] = await Promise.all([page.waitForEvent("download"), click("saveTrial")]);
    const saved = JSON.parse(fs.readFileSync(await download.path(), "utf8"));
    assert.equal(saved.id, selected.id);
    assert.equal(saved.lag, selected.lag);
    assert.equal(saved.schema, "wmtrace.qwen-case/1");
    const [csv] = await Promise.all([page.waitForEvent("download"), click("saveCurve")]);
    assert.equal(
      fs
        .readFileSync(await csv.path(), "utf8")
        .trim()
        .split("\n").length,
      49,
    );
    await click("close");
    for (const width of [1280, 920, 740, 390, 320]) {
      await page.setViewportSize({ width, height: 850 });
      for (const tab of ["curves", "map", "detect"]) {
        await click(tab);
        await fits(width);
      }
      await click("compare");
      assert(await id("compareDialog").evaluate((e) => e.scrollWidth <= e.clientWidth));
      await click("pairClose");
    }
    assert.deepEqual(errors, []);
    console.log("Qwen browser checks passed with " + arms + " watermarks.");
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
