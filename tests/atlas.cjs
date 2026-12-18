const { chromium } = require("playwright"),
  { pathToFileURL } = require("node:url"),
  assert = require("node:assert/strict");
(async () => {
  const b = await chromium.launch({ headless: true, executablePath: process.env.CHROME_PATH });
  try {
    const p = await b.newPage({ viewport: { width: 1440, height: 1200 } });
    const id = (x) => p.locator("#" + x),
      click = (x) => id(x).click(),
      txt = (x) => id(x).innerText();
    const errors = [];
    p.on("pageerror", (e) => {
      errors.push(e.message);
      console.error(e.message);
    });
    const target = process.argv[2] || "fork-atlas.html";
    await p.goto((target.startsWith("http") ? target : pathToFileURL(target).href) + "#trial=32");
    await id("desk").waitFor();
    assert.match(await txt("arms"), /12.26/);
    if (process.env.ATLAS) await p.screenshot({ path: process.env.ATLAS });
    await click("bounds");
    assert.match(await txt("riskNote"), /Possible range/);
    await click("likely");
    assert.match(await txt("provenance"), /Conditional replay/);
    await click("impact");
    await click("forth");
    assert.match(await txt("step"), /\+1/);
    await id("pairing").selectOption("independent");
    assert.match(await txt("arms"), /20.30/);
    await id("pairing").selectOption("maximal");
    assert.match(await txt("arms"), /12.15/);
    await id("arms").getByText("Adaptive").click();
    await click("receipt");
    assert.match(await txt("modal"), /wmtrace agent atlas/);
    await click("close");
    await click("guide");
    await click("close");
    await id("pairing").selectOption("minimum");
    assert.match(await txt("arms"), /9.82/);
    await id("pairing").selectOption("maximum");
    assert.match(await txt("arms"), /24.00/);
    if (!(await id("prev").isDisabled())) {
      await click("panel");
      await id("method").selectOption("gamma");
      assert.ok((await p.locator(".tile").count()) >= 12);
      for (let i = 0; i < 11; i++) await p.keyboard.press("ArrowRight");
      assert.equal(await txt("lag"), "+12");
      if (process.env.ATLAS)
        await p.screenshot({ path: process.env.ATLAS.replace("atlas.png", "across.png") });
      console.log(await txt("estimate"), await txt("interval"), await txt("record"));
      if (process.env.ATLAS_CSV) {
        const rows = JSON.parse(
          require("node:child_process").execFileSync(
            "python3",
            [
              "-c",
              "import json,csv,sys; print(json.dumps([[r[k] for k in ['target','reference','lag','estimate','low','high','observed']] for f in sys.argv[1:] for r in csv.DictReader(open(f))]))",
              ...process.env.ATLAS_CSV.split(","),
            ],
            { encoding: "utf8" },
          ),
        );
        const failures = await p.evaluate((rows) => {
          const get = (k) => document.getElementById(k);
          const pick = (k, v) => {
            if (get(k).value !== v) {
              get(k).value = v;
              get(k).dispatchEvent(new Event("change"));
            }
          };
          const bad = [];
          for (const [target, ref, lag, estimate, low, high, obs] of rows) {
            pick("method", target);
            pick("against", ref);
            const move = +lag - Number(get("lag").textContent);
            for (let d = 0; d < Math.abs(move); d++) get(move < 0 ? "prior" : "later").click();
            const fmt = (v) =>
              v === ""
                ? "—"
                : (ref && +v > 0 ? "+" : "") + (100 * Number(v)).toFixed(2) + (ref ? " pp" : "%");
            if (
              get("estimate").textContent !== fmt(estimate) ||
              get("interval").textContent !== "95% CI   " + fmt(low) + " to " + fmt(high) ||
              !get("record").textContent.includes(fmt(obs))
            )
              bad.push([target, ref, lag]);
          }
          pick("method", "gamma");
          while (Number(get("lag").textContent) > 12) get("prior").click();
          return bad;
        }, rows);
        assert.deepEqual(failures, []);
        console.log(
          rows.length,
          "curve points with intervals and recorded analogues checked against CSV",
        );
      }
      await id("against").selectOption("kgw");
      assert.match(await txt("estimate"), /pp/);
      await click("api");
      assert.match(await txt("modal"), /wmtrace agent integrated/);
      await click("close");
      await id("block").selectOption("prompt");
      await id("model").selectOption("smol-135m");
      await id("couple").selectOption("independent");
      await p.setViewportSize({ width: 320, height: 900 });
      assert.equal(await p.evaluate(() => document.documentElement.scrollWidth), 320);
      await p.setViewportSize({ width: 1440, height: 1200 });
      await p.locator('.tile[aria-label^="Trial 106 "]').click();
      assert.match(await txt("identity"), /Trial 106/);
      assert.match(await txt("step"), /\+12/);

      await click("browse");
      await p.locator("input[type=search]").fill("106");
      await p.locator(".item").filter({ hasText: "8149478" }).first().click();
      assert.match(await txt("identity"), /Trial 106/);
      await id("pairing").selectOption("shared");
      assert.match(await txt("riskNote"), /56.7%/);
      await click("observed");
      assert.match(await txt("pairTitle"), /rises.*rose/);
    }
    for (const width of [390, 320, 1010, 1140]) {
      await p.setViewportSize({ width, height: 900 });
      assert.equal(await p.evaluate(() => document.documentElement.scrollWidth), width);
    }
    assert.deepEqual(errors, []);
    console.log("Atlas, marginal laws, replay, switching and mobile passed");
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
