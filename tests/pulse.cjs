// Browser integration for the bundled report, portable replay and registered CPU models.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const { pathToFileURL } = require("node:url");
const fs = require("node:fs");
(async () => {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME_PATH });
  const target = process.argv[2] || "arena.html",
    live = target.startsWith("http");
  const errors = [];
  try {
    const page = await browser.newPage({ viewport: { width: 1370, height: 1050 } });
    page.setDefaultTimeout(30000);
    function monitor(p) {
      p.on("pageerror", (e) => {
        console.error(e.message);
        errors.push(e.message);
      });
      p.on("console", (e) => {
        if (e.type() === "error") console.log(e.text().slice(0, 150));
      });
    }
    monitor(page);
    const id = (x) => page.locator("#" + x),
      click = (x) => id(x).click(),
      val = (x) => id(x).textContent();
    const pick = (x, v) => id(x).selectOption(String(v));
    const ready = async () => {
      await page.waitForFunction(
        () => {
          const root = document.querySelector("#pulseWorkspace div")?.shadowRoot;
          return (
            root && (!root.getElementById("pResult").hidden || !root.getElementById("pRerun").disabled)
          );
        },
        null,
        { timeout: 150000 },
      );
      assert.ok(await id("pResult").isVisible(), await val("pLoading"));
    };
    await page.goto((live ? target.split("#")[0] : pathToFileURL(target).href) + "#fork", {
      timeout: 60000,
    });
    await ready();
    assert.equal(await val("pWordA"), "dusty");
    assert.equal(await val("pWordB"), "forgotten");
    assert.match(await val("pSummary"), /18 of 31.*13 matching.*#27/);
    assert.match(await val("pMapInfo"), /48 of 48/);
    if (process.env.COVER) await page.screenshot({ path: process.env.COVER });
    const map = await id("pMap").boundingBox();
    await page.mouse.click(
      map.x + 34 + ((map.width - 42) * 11.5) / 48,
      map.y + ((map.height - 25) * 15.5) / 32,
    );
    assert.match(await val("pTime"), /#27/);
    const chart = await id("pSeek").boundingBox();
    await page.mouse.click(chart.x + (chart.width * 2.5) / 32, chart.y + 50);
    assert.match(await val("pTime"), /#14/);
    await click("pEvent");
    assert.equal(await val("pWordA"), "now");
    assert.equal(await val("pWordB"), "a");
    await click("pPrev");
    assert.equal(await val("pDivider"), "=");
    await pick("pMetric", "flip");
    assert.match(await val("pTV"), /P\(≠\)/);
    await pick("pMetric", "tv");
    await click("pShift");
    await ready();
    assert.equal(await id("pAt").inputValue(), "25");
    await pick("pAt", 11);
    await ready();
    await id("pSeek").fill("2");
    assert.match(await val("pTV"), /9.6%/);
    await click("pInspect");
    assert.match(await val("pBody"), /SHA-256/);
    await click("pClose");
    await click("pExport");
    async function save(text) {
      const d = page.waitForEvent("download");
      await page.getByText(text, { exact: true }).last().click();
      return fs.readFileSync(await (await d).path(), "utf8");
    }
    const json = await save("Recording JSON"),
      r = JSON.parse(json);
    assert.equal(r.steps[0].b.algorithm, "plain");
    assert.ok(r.steps.slice(1).every((x) => x.a.algorithm === "kgw" && x.b.algorithm === "kgw"));
    const csv = await save("Steps CSV"),
      atlas = await save("Fork map CSV");
    assert.equal(csv.split("\n").length, 33);
    assert.equal(atlas.split("\n").length, 48 * 32 + 1);
    const html = await save("Interactive HTML");
    if (live) assert.ok(!html.includes(await page.evaluate(() => config.auth)));
    assert.ok(html.includes("connect-src 'none'"));
    if (process.env.PULSE_JSON) fs.writeFileSync(process.env.PULSE_JSON, json);
    const offline = await browser.newPage();
    monitor(offline);
    await offline.setContent(html);
    await offline.locator("#pResult").waitFor({ state: "visible", timeout: 3000 });
    await offline.locator("#pEvent").click();
    assert.match(await offline.locator("#pTime").textContent(), /#27/);
    await offline.close();
    await click("pClose");
    for (const width of [320, 390, 768, 1024, 1370]) {
      await page.setViewportSize({ width, height: 950 });
      if (width === 390 && process.env.MOBILE) await page.screenshot({ path: process.env.MOBILE });
      assert.ok(
        await page.locator("#pulseWorkspace").evaluate((el) => el.scrollWidth <= innerWidth + 1),
        "overflow " + width,
      );
    }
    await pick("pTarget", "gamma");
    await ready();
    assert.match(await val("pNameB"), /Gamma/);
    await pick("pAt", 47);
    await ready();
    assert.equal(await id("pAt").inputValue(), "47");
    await pick("pModel", "smol-360m");
    await ready();
    assert.match(await val("pMapInfo"), /48 of 48/);
    await pick("pAt", 9);
    await ready();
    if (live) {
      await pick("pWindow", 8);
      await ready();
      await pick("pTarget", "adaptive");
      await ready();
      await pick("pSource", "gamma");
      await ready();
      assert.match(await val("pOrigin"), /Local model/);
      assert.equal(await val("pWordA"), "message");
      assert.equal(await val("pWordB"), "goodbye");
      await click("pExport");
      const custom = JSON.parse(await save("Recording JSON"));
      assert.equal(custom.steps[0].b.algorithm, "adaptive");
      assert.equal(custom.steps[1].b.algorithm, "gamma");
      await click("pClose");
    }
    await click("pBack");
    assert.equal(await val("clock"), "10 / 48");
    await click("oneStep");
    await ready();
    await click("pBack");
    console.log("Arena and portable replay passed");
    if (live) {
      await click("new");
      await page.fill("#promptInput", "Which birds sing at dawn?");
      await page.fill("#input-steps", "4");
      await page.fill("#input-seed", "5");
      await page.locator("fieldset").first().getByRole("checkbox").first().check();
      await page.locator("fieldset").first().getByRole("checkbox").nth(1).uncheck();
      await click("run");
      await page.waitForFunction(() => !busy, null, { timeout: 160000 });
      assert.equal(await val("prompt"), "Which birds sing at dawn?");
      await click("oneStep");
      await ready();
      assert.match(await val("pMapInfo"), /1 of 4/);
      await pick("pWindow", 1);
      await ready();
      await click("pScan");
      await page.getByText(/4 of 4 forks/).waitFor({ timeout: 120000 });
      await click("pBack");
      console.log("Custom comparison and live scan passed");
    }
    await page.goto(
      live ? new URL("/", target).href : new URL("time-machine.html", pathToFileURL(target)).href,
    );
    await click("oneStep");
    await ready();
    assert.equal(await val("pWordA"), "dusty");
    assert.equal(await val("pWordB"), "forgotten");
    if (live) {
      await pick("pWindow", 8);
      await ready();
      await pick("pAt", 76);
      await ready();
      assert.match(await val("pOrigin"), /Local model/);
      await pick("pTarget", "unigram");
      await ready();
      await click("pBack");
      assert.equal(await val("clock"), "77 / 96");
    } else await click("pBack");
    assert.deepEqual(errors, []);
    console.log("Time Machine passed");
  } finally {
    await browser.close();
  }
})();
