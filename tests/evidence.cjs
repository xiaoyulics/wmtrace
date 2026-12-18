// Run after wmtrace evidence --html evidence.html with node tests/evidence.cjs evidence.html.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");
(async () => {
  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.CHROME_PATH,
  });
  try {
    const target = process.argv[2] || "evidence.html";
    const url = target.startsWith("http") ? target : pathToFileURL(target).href;
    const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
    page.setDefaultTimeout(12000);
    const errors = [];
    page.on("pageerror", (e) => {
      errors.push(e.message);
      console.error(e.message);
    });
    const id = (name) => page.locator("#" + name);
    const txt = (name) => id(name).innerText();
    const click = (name) => id(name).click();
    const pick = (name, value) => id(name).selectOption(String(value));
    const state = () => new URL(page.url()).hash;
    const save = async () => {
      const [file] = await Promise.all([page.waitForEvent("download"), click("export")]);
      return JSON.parse(fs.readFileSync(await file.path(), "utf8"));
    };
    await page.goto(url.split("#")[0] + "#case=qwen-0-1-47-gamma&mode=methods&lag=11");
    await page.locator("#rows .source").waitFor();
    assert.equal(await page.locator("#rows .barrow").count(), 7);
    assert.equal(await page.locator("#rows .source b").innerText(), "Gamma");
    assert.equal(await txt("plain"), "“noticed”");
    assert.equal(await txt("observed"), "recognized");
    assert.equal(await txt("pathStatus"), "Different IDs");
    assert.match(await txt("bits"), /^0\.000 bits/);
    assert.match(
      await id("openTrial").getAttribute("href"),
      /qwen\.html#case=qwen-0-1-47-gamma&lag=11$/,
    );
    await id("seek").press("ArrowLeft");
    assert.equal(await txt("pathStatus"), "Same ID");
    await id("seek").press("Home");
    assert.equal(await txt("lag"), "+0");
    assert.equal(await txt("bits"), (await txt("info")) + " expected");
    const sample = await save();
    assert.equal(sample.query.id, "qwen-0-1-47-gamma");
    assert.equal(sample.observation.posterior.length, 7);
    assert(Math.abs(sample.observation.posterior.reduce((a, b) => a + b) - 1) < 1e-12);
    assert.equal(sample.source, "gamma");
    assert.equal(sample.units, "nats");
    assert.equal(sample.token[1].trim(), "recognized");
    assert.equal(sample.mask.slice(0, 12), "100000000001");
    await click("agent");
    assert((await txt("command")).includes(JSON.stringify(sample.query)));
    await click("close");
    await click("strongest");
    assert((await save()).observation.surprise >= sample.observation.surprise);
    const keys = await id("keys").isVisible();
    if (keys) {
      await click("keys");
      assert.equal(await page.locator("#rows .barrow").count(), 16);
      assert.equal(await page.locator("#rows .source b").innerText(), "Key 00");
      const result = await save();
      assert.equal(result.query.mode, "keys");
      assert.match(result.key_sha256, /^[0-9a-f]{64}$/);
      assert.equal(result.query.key_sha256, result.key_sha256);
      await click("agent");
      assert((await txt("command")).includes(JSON.stringify(result.query)));
      await click("close");
      assert(result.observation.posterior[0] > 0);
      assert.equal(result.observation.posterior.length, 16);
    }
    await pick("model", 1);
    await pick("prompt", 23);
    await pick("arm", "synthid");
    await pick("seed", 63);
    assert.match(state(), /case=qwen-1-23-64-synthid/);
    await click("frontier");
    await id("budget").press("Home");
    assert.equal(await txt("startH"), await txt("endH"));
    assert.equal(await txt("cost"), "0.00 nats");
    await id("budget").press("End");
    assert(Number(await txt("startH")) <= Number(await txt("endH")));
    assert.equal(await txt("cost"), "0.50 nats");
    assert.equal(await page.locator("#promptChart button").count(), 24);
    await page.locator("#promptChart button").first().click();
    assert.equal(await id("prompt").inputValue(), "0");
    assert.match(state(), /case=qwen-1-0-64-synthid&mode=frontier&budget=0.5/);
    const frontier = await save();
    assert.equal(frontier.query.budget, 0.5);
    assert(frontier.frontier.kl <= frontier.frontier.budget + 1e-8);
    assert(frontier.frontier.selection_power >= 0.01);
    assert.match(await txt("raceMean"), /% → .*%/);
    await page.reload();
    assert.equal(await txt("cost"), "0.50 nats");
    assert.equal(await id("model").inputValue(), "1");
    await click("method");
    assert.match(await txt("body"), /TRACE/);
    await page.keyboard.press("Escape");
    for (const width of [1440, 1024, 890, 768, 390, 320]) {
      await page.setViewportSize({ width, height: 850 });
      for (const tab of keys ? ["methods", "keys", "frontier"] : ["methods", "frontier"]) {
        await click(tab);
        assert(
          await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
          "Horizontal overflow at " + width + " on " + tab,
        );
      }
    }
    assert.deepEqual(errors, []);
    console.log("Evidence checks passed with methods, " + (keys ? "keys and " : "") + "frontier.");
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
