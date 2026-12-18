// Exercise a real study-to-agent handoff and a portable offline brief.
const { chromium } = require("playwright"),
  { pathToFileURL } = require("node:url"),
  assert = require("node:assert/strict"),
  fs = require("fs"),
  crypto = require("crypto"),
  path = require("node:path"),
  os = require("os");
(async () => {
  const b = await chromium.launch({ headless: true, executablePath: process.env.CHROME_PATH });
  const dir = process.env.EVIDENCE || fs.mkdtempSync(path.join(os.tmpdir(), "wmtrace-"));
  try {
    const p = await b.newPage({ viewport: { width: 1440, height: 960 }, deviceScaleFactor: 2 }),
      errors = [];
    p.on("pageerror", (e) => {
      errors.push(e.message);
      console.error(e.message);
    });
    const save = async (name) => {
      if (process.env.FRAMES) {
        await p.mouse.move(0, 0);
        await p.screenshot({
          path: path.join(process.env.FRAMES, name + ".png"),
          animations: "disabled",
        });
      }
    };
    const download = async (loc) => {
      const wait = p.waitForEvent("download");
      await loc.click();
      const d = await wait,
        dest = path.join(dir, d.suggestedFilename());
      await d.saveAs(dest);
      return dest;
    };
    const id = (x) => p.locator("#" + x),
      click = (x) => id(x).click();
    await p.goto(pathToFileURL(process.argv[2]).href);
    assert.match(await id("value").innerText(), /1.63 pp/);
    assert.match(await id("freshRate").innerText(), /3.75 pp/);
    const manifest = await download(id("report"));
    assert.equal(
      fs.readFileSync(manifest, "utf8"),
      fs.readFileSync(process.argv[2].replace(/\.html$/, ".json"), "utf8"),
    );
    await save("summary");
    await id("axis").getByText("Seed").click();
    await save("seeds");
    assert.match(await id("warning").innerText(), /No sign/);
    await id("axis").getByText("Prompt").click();
    await id("claims").getByText("Equal distributions").click();
    await p.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
    await save("equal");
    assert.match(await id("finding").innerText(), /21 of 22/);
    await id("finding").getByText("Inspect +2").click();
    await id("pTime").waitFor();
    assert.match(await id("pTime").innerText(), /\+2$/);
    await save("match");
    await click("pBack");
    await id("finding").getByText("Replay +12").click();
    await save("again");
    assert.match(await id("pTime").innerText(), /\+12$/);
    await click("pBack");
    await id("claims").getByText("Larger initial shift").click();
    assert.match(await id("finding").innerText(), /72 of 714/);
    await save("stronger");
    await id("finding").getByText("Trial 35").click();
    await save("trial35");
    await click("pBack");
    await p.evaluate(() => window.scrollTo(0, 0));
    const queries = await download(id("download"));
    assert.equal(fs.readFileSync(queries, "utf8").trim().split("\n").length, 7);
    await click("log");
    await save("journal");
    await click("close");
    for (const width of [320, 390, 780, 1440]) {
      await p.setViewportSize({ width, height: 960 });
      assert.equal(await p.evaluate(() => document.documentElement.scrollWidth), width);
    }
    if (process.argv[4]) {
      await p.goto(pathToFileURL(process.argv[4]).href);
      assert.match(await id("pTime").innerText(), /\+12$/);
    }
    console.log("Brief checks passed");
    await p.goto(pathToFileURL(process.argv[3]).href);
    await id("work").waitFor();
    await save("workbench");
    await click("agent");
    const stored = p.getByRole("button", { name: /1 +Recording/ });
    await stored.waitFor();
    await save("handoff");
    const bank = await download(stored),
      requests = await download(p.getByRole("button", { name: /2 +Requests/ }));
    const hash = crypto.createHash("sha256").update(fs.readFileSync(bank)).digest("hex");
    const lines = fs
      .readFileSync(requests, "utf8")
      .trim()
      .split("\n")
      .map((s) => JSON.parse(s));
    assert(lines.every((r) => r.arguments.study_id === hash));
    assert.equal(lines.find((r) => r.tool === "trial").arguments.trial, 106);
    console.log("Handoff passed", lines.length, "requests");
    assert.deepEqual(errors, []);
  } finally {
    await b.close();
    if (!process.env.EVIDENCE) fs.rmSync(dir, { recursive: true, force: true });
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
