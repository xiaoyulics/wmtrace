// Build with examples/build_verifier.py and wmtrace provenance --embed-verifier.
const assert = require("node:assert/strict");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");

(async function smoke() {
  const browser = await chromium.launch({headless:true, executablePath:process.env.CHROME_PATH});
  try {
    const path = process.argv[2] || "provenance.html";
    const url = path.startsWith("http") ? path : pathToFileURL(path).href;
    const page = await browser.newPage({viewport:{width:1440,height:960}});
    page.setDefaultTimeout(12000);
    const errors = [];
    page.on("pageerror", e => {console.error(e.message); errors.push(e.message)});
    page.on("console", e => {if(e.type()==="error") console.error(e.text().slice(0,150))});
    await page.goto(url + "#lab=trace&model=0&case=rewrite&task=0&step=3");
    await page.locator("#replay button").first().waitFor();
    assert.equal(await page.locator("#case").inputValue(), "rewrite");
    assert.equal(await page.locator("#range").inputValue(), "3");
    assert.equal(await page.locator("#replay button").count(), 7);
    if (process.argv[3]) await page.screenshot({path:process.argv[3]+"/trace.png"});
    await page.selectOption("#case", "plain");
    await page.click('[data-nullkey="64"]');
    assert.match(await page.locator("#nulllabel").innerText(), /Key 64/);
    assert.equal(await page.locator("#nullgrid .hit").count(),7);
    await page.selectOption("#case", "delete");
    await page.click("#next");
    await page.click("#traj");
    await page.selectOption("#case", "edited");
    await page.click('#replay button[data-step="6"]');
    assert.match(await page.locator("#inspect").innerText(), /999/);
    await page.selectOption("#case", "status_only");
    await page.click('#replay button[data-step="6"]');
    assert.match(await page.locator("#inspect").innerText(), /failed/);
    await page.selectOption("#model","1");
    await page.selectOption("#task","23");
    await page.click("#zk");
    assert.equal(await page.locator("#replay button").count(),65);
    async function check(action, expected) {
      await page.click('[data-check="'+action+'"]');
      await page.waitForFunction(() => !!document.querySelector("#checked").dataset.verdict);
      const actual = await page.locator("#checked").getAttribute("data-verdict");
      assert.equal(actual,expected,await page.locator("#checked").innerText());
    }
    for (const model of ["0","1"]) {
      await page.selectOption("#model",model);
      for(const arm of ["marked","plain"]){
        await page.selectOption("#case",arm);
        for (let i = 0; i < 4; i++) {
          await page.selectOption("#task",String(i));
          await check("original","accepted");
          await check("flip","rejected");
          await page.click('#replay button[data-step="18"]');
          await check("token","rejected");
        }
      }
    }
    const [download] = await Promise.all([page.waitForEvent("download"),page.click("#export")]);
    assert.ok(download.suggestedFilename().endsWith(".json"));
    assert.equal(JSON.parse(require("node:fs").readFileSync(await download.path())).models.length,1);
    if (process.argv[3]) await page.screenshot({path:process.argv[3]+"/proof.png"});
    await page.setViewportSize({width:380,height:840});
    for (const id of ["zk","traj","trace"]) {
      await page.click("#"+id);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),id+" overflow");
      if (process.argv[3]) await page.screenshot({path:process.argv[3]+"/mobile-"+id+".png"});
    }
    assert.deepEqual(errors, []);
    console.log("All 16 browser proofs, 32 edits, three labs, JSON export and mobile passed.");
  } finally {
    await browser.close();
  }
})().catch(e => {console.error(e);process.exit(1)});
