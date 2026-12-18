(() => {
  "use strict";
  const $ = (id) => document.getElementById(id),
    set = (id, s) => ($(id).textContent = s);
  const { manifest: m, trials } = JSON.parse($("packet").textContent);
  const [point, prompt, seed] = m.calls.map((c) => c.result);
  const cases = m.calls.filter((c) => c.request.tool === "witness").map((c) => c.result);
  const law = m.calls.find((c) => c.request.tool === "integrated")?.result;
  const name = (k) =>
    ({ kgw: "KGW", unigram: "Unigram", gamma: "Gamma", adaptive: "Adaptive", plain: "Unmarked" })[k] ||
    k;
  const el = (tag, s, c) => {
    const e = document.createElement(tag);
    if (s != null) e.textContent = s;
    if (c) e.className = c;
    return e;
  };
  const button = (s, f) => {
    const b = el("button", s);
    b.onclick = f;
    return b;
  };
  function tabs(id, render) {
    const items = [...$(id).children];
    const go = (i) => {
      items.forEach((b, j) => b.setAttribute("aria-pressed", i === j));
      render(i);
    };
    items.forEach((b, i) => (b.onclick = () => go(i)));
    go(0);
  }
  function replay(i, lag, label) {
    const r = trials[i];
    return button(label || "Trial " + i + " ↗", () => wmPulse.replay(r, lag, null, null, "‹ Brief"));
  }
  const ref = m.query.reference;
  const fmt = (x) =>
    x == null ? "—" : (ref && x > 0 ? "+" : "") + (100 * x).toFixed(2) + (ref ? " pp" : "%");
  set(
    "facts",
    m.models +
      " models   /   " +
      m.prompts +
      " prompts   /   " +
      m.seeds +
      " seeds   /   " +
      m.trials +
      " forks",
  );
  set("title", name(point.target) + (ref ? " vs " + name(ref) : "") + " at +" + point.lag);
  set(
    "about",
    "Token mismatch " +
      (ref ? "difference" : "rate") +
      " after a one-step switch from " +
      name(m.source) +
      ". Each pair shares the same sampling noise.",
  );
  set("value", fmt(point.estimate));
  set(
    "interval",
    point.low == null
      ? "Interval unavailable"
      : "95% CI    " + fmt(point.low) + "  to  " + fmt(point.high),
  );
  set(
    "description",
    point.n +
      " " +
      (ref ? "matched observations" : "paired draws") +
      " at this offset. Pointwise bootstrap over " +
      point.clusters +
      " contributing seeds. Both paths must reach this step.",
  );
  if (law) {
    $("draw").hidden = false;
    set("rawRate", fmt(law.observed));
    set("freshRate", fmt(law.estimate));
    set("freshCI", law.low == null ? "Unavailable" : fmt(law.low) + " to " + fmt(law.high));
    set(
      "drawNote",
      "Only the first draw is integrated. Prefixes and later fields stay fixed. " +
        (ref
          ? "These two estimates use separate survival denominators for each arm. The matched estimate above requires both interventions to survive. "
          : "") +
        "Expected paired exposure at this offset is " +
        law.paired_mass.toFixed(2) +
        (ref ? " vs " + law.reference_paired_mass.toFixed(2) : "") +
        " across " +
        law.n +
        " starting prefixes. Interval resampled over " +
        law.clusters +
        " seed blocks." +
        (law.status === "few_clusters" ? " Interpret cautiously with so few blocks." : ""),
    );
  }
  const pair = point.contributors.items[0];
  if (pair) {
    $("actions").append(replay(pair.trial, point.lag, name(point.target) + "  ↗"));
    if (ref) $("actions").append(replay(pair.reference_trial, point.lag, name(ref) + "  ↗"));
  }
  tabs("axis", (i) => {
    const v = [prompt, seed][i],
      box = $("plot");
    box.replaceChildren();
    const blocks = v.blocks.items;
    const scale = Math.max(0.001, ...[v.estimate, v.min_estimate, v.max_estimate].map(Math.abs)) * 1.08;
    const pos = (x) => (ref ? 50 + (50 * x) / scale : (100 * x) / scale) + "%";
    for (const r of blocks) {
      const line = el("div", null, "row");
      const track = el("div", null, "rail");
      const dot = el("i"),
        base = el("b");
      if (ref) {
        const zero = el("span");
        track.append(zero);
      }
      if (r.estimate_without != null) {
        dot.style.left = pos(r.estimate_without);
        dot.style.background = r.estimate_without * v.estimate < 0 ? "#b34930" : "#3c63a2";
        track.append(dot);
      }
      base.style.left = pos(v.estimate);
      track.append(base);
      const id = i ? "Seed " + r.seed : "Prompt " + (r.prompt_index + 1);
      line.append(
        el("span", id),
        track,
        el("strong", fmt(r.estimate_without)),
        el("small", "n = " + r.n_without),
      );
      box.append(line);
    }
    const w = $("warning");
    w.replaceChildren();
    w.append(
      el(
        "b",
        v.status !== "ok"
          ? "Insufficient blocks. "
          : v.sign_reversal
            ? "The sign changes. "
            : "No sign reversal observed. ",
      ),
    );
    w.append(
      "Each dot omits one " +
        v.cluster +
        ". The vertical tick is the full estimate. " +
        (v.blocks.total > blocks.length ? "Showing the 20 largest changes. " : "") +
        "This checks sensitivity to sample composition.",
    );
  });
  function strip(i, mark, label) {
    const r = trials[i],
      row = el("div", null, "sequence");
    row.append(el("span", label));
    const band = el("div", null, "band");
    if (r.steps.length > 120) band.style.minWidth = r.steps.length * 5 + "px";
    r.steps.forEach((s, j) => {
      const b = button("", () => wmPulse.replay(r, j, null, null, "‹ Brief"));
      b.className = !s.a || !s.b ? "end" : s.a.id === s.b.id ? "match" : "split";
      b.title = "Trial " + i + "   +" + j;
      b.setAttribute("aria-label", b.title);
      if (mark.includes(j)) b.classList.add("mark");
      band.append(b);
    });
    const scroll = el("div", null, "scroll");
    scroll.append(band);
    row.append(scroll, replay(i, mark[mark.length - 1]));
    return row;
  }
  tabs("claims", (i) => {
    const c = cases[i],
      box = $("finding");
    box.replaceChildren();
    const verdict = c.violations
      ? "Refuted in " +
        c.violations +
        " of " +
        c.eligible +
        " eligible " +
        (i === 2 ? "comparisons" : "trials")
      : c.eligible
        ? "No observed violation in " + c.eligible + " eligible cases"
        : "No eligible cases";
    box.append(el("h3", c.statement), el("b", verdict, "verdict"));
    if (!c.examples.length) {
      box.append(el("p", "A finite observation window cannot establish a universal claim."));
      return;
    }
    const example = el("section"),
      pages = el("div", null, "flex");
    box.append(example, pages);
    const show = (j) => {
      const e = c.examples[j];
      example.replaceChildren();
      const a = e.witness_lag,
        z = e.lag;
      if (i === 2) {
        example.append(
          el(
            "p",
            name(e.target) +
              " has a larger initial TV gap (" +
              (100 * e.tv).toFixed(1) +
              "% vs " +
              (100 * e.reference_tv).toFixed(1) +
              "%), yet changes " +
              e.changed +
              " of " +
              m.window +
              " sampled IDs. " +
              name(e.reference_target) +
              " changes " +
              e.reference_changed +
              ".",
          ),
        );
        example.append(
          strip(e.trial, [0, z], name(e.target)),
          strip(e.reference_trial, [0, z], name(e.reference_target)),
        );
      } else {
        example.append(
          el(
            "p",
            (i ? "The sampling distributions are equal" : "The chosen IDs match") +
              " at +" +
              a +
              ". At +" +
              z +
              ", the paths split again after " +
              e.matching_run +
              " consecutive matches.",
          ),
        );
        example.append(strip(e.trial, [a, z], name(e.target)));
      }
      example.append(
        el("p", "Coral marks mismatches. Select any position to inspect its exact draw.", "fine"),
      );
      pages.replaceChildren();
      if (i !== 2)
        pages.append(
          replay(e.trial, a, "Inspect +" + a + " ↗"),
          replay(e.trial, z, "Replay +" + z + " ↗"),
        );
      if (c.examples.length > 1) {
        const next = button("Example " + (j + 1) + " of " + c.examples.length + "  →", () =>
          show((j + 1) % c.examples.length),
        );
        next.className = "push";
        pages.append(next);
      }
    };
    show(0);
  });
  set("identity", "Study " + m.study_id.slice(0, 14) + " · " + m.calls.length + " reproducible queries");
  function save(name, s) {
    const a = el("a");
    a.href = URL.createObjectURL(new Blob([s], { type: "application/json" }));
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }
  $("download").onclick = () =>
    save("queries.jsonl", m.calls.map((c) => JSON.stringify(c.request)).join("\n") + "\n");
  $("report").onclick = () => save("manifest.json", JSON.parse($("rawManifest").textContent));
  set(
    "command",
    "wmtrace verify-brief manifest.json --study FILE\nwmtrace agent --study FILE --jsonl < queries.jsonl",
  );
  for (const c of m.calls) {
    const d = el("details");
    d.open = c.request.id === 1;
    d.append(
      el(
        "summary",
        c.request.id +
          "   " +
          c.request.tool +
          "  ·  " +
          (c.request.arguments.claim || c.request.arguments.cluster || "paired draws"),
      ),
      el("pre", JSON.stringify(c.request, null, 2)),
      el("pre", JSON.stringify(c.result, null, 2)),
    );
    $("records").append(d);
  }
  $("log").onclick = () => $("journal").showModal();
  $("close").onclick = () => $("journal").close();
})();
