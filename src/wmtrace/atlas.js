(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const set = (id, s) => ($(id).textContent = s);
  const el = (tag, s, c) => {
    const n = document.createElement(tag);
    if (s != null) n.textContent = s;
    if (c) n.className = c;
    return n;
  };
  const btn = (s, f, c) => {
    const n = el("button", s, c);
    n.onclick = f;
    return n;
  };
  const svg = (p, t, attrs = {}, v) => {
    const n = document.createElementNS("http://www.w3.org/2000/svg", t);
    for (const [k, x] of Object.entries(attrs)) n.setAttribute(k, x);
    if (v != null) n.textContent = v;
    p.append(n);
    return n;
  };
  const name = (k) => (Object.hasOwn(names, k) ? names[k] : k);
  const names = {
    kgw: "KGW",
    gamma: "Gamma",
    adaptive: "Adaptive",
    unigram: "Unigram",
    plain: "Unmarked",
  };
  const colors = { kgw: "#3d65ad", gamma: "#1c8370", adaptive: "#9154a2", unigram: "#c66740" };
  const color = (k) => (Object.hasOwn(colors, k) ? colors[k] : "#39568c");
  const fmt = (x) => (x == null ? "—" : (100 * x).toFixed(x > 0 && x < 0.01 ? 3 : 1) + "%");
  const word = (i) => cell.labels[i].replace(/^ /, "·").replaceAll("\n", "↵") || "#" + i;
  const mode = () => $("pairing").value;
  let cells, cell, arm, law, target, pair, lag, timer, idx, design;
  const sum = (f) => f.reduce((a, b) => a + b, 0);
  const order = ["kgw", "unigram", "gamma", "adaptive"];
  const namesFor = (c) =>
    Object.keys(c.arms).sort(
      (a, b) =>
        (order.indexOf(a) === -1 ? 10 : order.indexOf(a)) -
        (order.indexOf(b) === -1 ? 10 : order.indexOf(b)),
    );
  const score = (c, t, m = mode()) => {
    const s = c.arms[t].modes[m].curve;
    return {
      observed: sum(s.map((v) => v.observed || 0)),
      expected: sum(s.map((v) => v.mismatch_mass)),
      paired: sum(s.map((v) => v.paired_mass)),
      observedPairs: s.filter((v) => v.observed != null).length,
    };
  };
  function select(i, t, j) {
    stop();
    closeMap();
    idx = i;
    cell = cells[i];
    target = Object.hasOwn(cell.arms, t) ? t : cell.focus;
    arm = cell.arms[target];
    law = arm.modes[mode()];
    lag = Math.min(j ?? 0, cell.horizon - 1);
    const tNames = namesFor(cell);
    const A =
      cell.model === "smol-135m"
        ? "SmolLM2-135M"
        : cell.model === "smol-360m"
          ? "SmolLM2-360M"
          : cell.model;
    set(
      "identity",
      A + "   /   Seed " + cell.seed + "   /   Trial " + arm.index + "   /   Switch #" + (cell.at + 1),
    );
    set(
      "lead",
      "One draw, " +
        Object.keys(cell.paths).length +
        " possible " +
        (Object.keys(cell.paths).length === 1 ? "path" : "paths"),
    );
    set("question", cell.prompt);
    set("prefix", cell.prefix || "Start of completion");
    const box = $("arms");
    box.replaceChildren();
    const labels = el("div", null, "labels");
    labels.append(
      el("span"),
      el("span", "Out of " + cell.horizon),
      el("span", "Seen"),
      el("span", "Expected"),
    );
    box.append(labels);
    for (const k of tNames) {
      const s = score(cell, k);
      const row = btn(null, () => select(idx, k, lag), "arm");
      row.setAttribute("aria-pressed", target === k);
      row.style.setProperty("--tone", color(k));
      const track = el("span", null, "track");
      const a = (100 * s.observed) / cell.horizon,
        b = (100 * s.expected) / cell.horizon;
      const line = el("em");
      line.style.left = Math.min(a, b) + "%";
      line.style.width = Math.abs(a - b) + "%";
      const dot = el("i"),
        exp = el("b");
      dot.style.left = a + "%";
      exp.style.left = b + "%";
      track.append(line, dot, exp);
      row.append(el("strong", name(k)), track, el("span", s.observed), el("b", s.expected.toFixed(2)));
      row.title = s.observedPairs + " recorded pairs · " + s.paired.toFixed(2) + " expected pairs";
      box.append(row);
    }
    const s = score(cell, target);
    set(
      "explain",
      "Observed once with shared noise. The expectation weights every feasible pair at the switch. Later noise stays fixed. " +
        s.observedPairs +
        " observed pairs · " +
        s.paired.toFixed(2) +
        " expected.",
    );
    const bounds = ["minimum", "maximum"].map((m) => score(cell, target, m).expected.toFixed(2));
    set(
      "windowRange",
      "Across all pairings, the expected count for " +
        name(target) +
        " ranges from " +
        bounds.join(" to ") +
        ". One pairing is used throughout the window.",
    );
    set("curveTitle", name(target) + " · mismatch probability");
    set(
      "axes",
      "Rows show " +
        name(cell.source) +
        ". Columns show " +
        name(target) +
        ". Area encodes probability.",
    );
    set("count", law.pairs.length + " feasible pairs");
    $("prev").disabled = $("next").disabled = cells.length === 1;
    $("observed").disabled = !law.pairs.some(original);
    $("likely").disabled = !law.pairs.some(([x, y]) => x !== y);
    $("impact").disabled = $("likely").disabled;
    set(
      "foot",
      "Cell " +
        (idx + 1) +
        " of " +
        cells.length +
        " · " +
        cell.recorded.length +
        " paths in the original study · " +
        (Object.keys(cell.paths).length - cell.recorded.length) +
        " additional model rollouts · Atlas SHA-256 " +
        cell.sha256.slice(0, 16) +
        "…",
    );
    choose(law.pairs.find(original) || law.pairs[0]);
  }
  const original = ([x, y]) => x === arm.observed[0] && y === arm.observed[1];
  function stats([i, j, w]) {
    const x = cell.paths[i],
      y = cell.paths[j];
    const n = Math.min(x.length, y.length);
    const d = x.slice(0, n).map((id, l) => +(id !== y[l]));
    return { n, d, delta: sum(d), impact: sum(d) * w };
  }
  function choose(next) {
    if (!next) return;
    stop();
    pair = next;
    matrix();
    const [x, y, w] = pair;
    set("pairTitle", "“" + word(x) + "”" + (x === y ? " = " : " → ") + "“" + word(y) + "”");
    set("mass", fmt(w) + " mass");
    set(
      "provenance",
      original(pair)
        ? "Recorded winners · shared future draws"
        : "Conditional replay · this pair was not drawn in the selected trial",
    );
    for (const [k, token, other, t] of [
      ["a", x, y, cell.source],
      ["b", y, x, target],
    ]) {
      const lane = $(k);
      lane.className = "lane";
      lane.replaceChildren();
      lane.style.setProperty("--lane", k === "a" ? "#3c5b98" : "#ab4f36");
      const first = cell.recorded.includes(token) ? "Recorded path" : "Additional rollout";
      lane.append(
        el(
          "div",
          (k === "a" ? "A   " : "B   ") +
            name(t) +
            (k === "b" ? " → " + name(cell.source) : "") +
            "   ·   " +
            first,
        ),
      );
      const box = el("div", null, "words");
      lane.append(box);
      let span;
      cell.paths[token].forEach((id, l) => {
        const piece = cell.labels[id],
          ws = piece.match(/^ +(?=\S)/)?.[0] || "";
        if (!span || ws || /^\s+$/.test(piece)) {
          span = el("span");
          box.append(ws, span);
        }
        const b = btn(
          piece.slice(ws.length).replaceAll("\n", "↵") || "·",
          () => move(l),
          cell.paths[other][l] != null && cell.paths[other][l] !== id ? "diff" : "",
        );
        b.title = "+" + l + " · ID " + id;
        span.append(b);
      });
    }
    const { n, d, delta, impact } = stats(pair),
      bar = $("timeline");
    bar.replaceChildren();
    for (let k = 0; k < cell.horizon; k++) {
      const b = btn("", () => move(k), d[k] ? "diff" : "");
      b.disabled = k >= n;
      b.setAttribute("aria-label", "Offset " + k);
      bar.append(b);
    }
    set(
      "summary",
      delta +
        " of " +
        n +
        " paired IDs differ. Weighted contribution of this pair is " +
        impact.toFixed(3) +
        " expected changes.",
    );
    move(lag);
  }
  function move(j, pause = true) {
    if (pause) stop();
    lag = Math.max(0, Math.min(j, cell.horizon - 1));
    for (const k of ["a", "b", "timeline"]) {
      const box = $(k);
      box.querySelector("[aria-current]")?.removeAttribute("aria-current");
      const mark = box.querySelectorAll("button")[lag];
      if (!mark) continue;
      mark.setAttribute("aria-current", "step");
      const words = box.querySelector(".words");
      if (words && words.scrollHeight > words.clientHeight)
        words.scrollTop = mark.offsetTop - words.offsetTop - words.clientHeight / 2;
    }
    $("back").disabled = lag === 0;
    $("forth").disabled = lag >= cell.horizon - 1;
    $("play").disabled = cell.horizon === 1;
    set("step", "#" + (cell.at + lag + 1) + " · +" + lag + (lag >= stats(pair).n ? " · EOS" : ""));
    chart();
    if (location.protocol !== "blob:" && arm && pair) {
      try {
        history.replaceState(
          null,
          "",
          "#" + new URLSearchParams({ trial: arm.index, lag, mode: mode(), a: pair[0], b: pair[1] }),
        );
      } catch {}
    }
  }
  function stop() {
    clearInterval(timer);
    timer = null;
    set("play", "Play");
  }
  $("back").onclick = () => move(lag - 1);
  $("forth").onclick = () => move(lag + 1);
  $("play").onclick = () => {
    if (timer) return stop();
    if (lag === cell.horizon - 1) move(0);
    set("play", "Pause");
    timer = setInterval(() => {
      move(lag + 1, false);
      if (lag === cell.horizon - 1) stop();
    }, 630);
  };
  $("prev").onclick = () => select((idx + cells.length - 1) % cells.length, target);
  $("next").onclick = () => select((idx + 1) % cells.length, target);
  $("pairing").onchange = () => select(idx, target, lag);
  $("observed").onclick = () => choose(law.pairs.find(original));
  $("likely").onclick = () => choose(law.pairs.find(([x, y]) => x !== y));
  $("impact").onclick = () =>
    choose([...law.pairs].sort((a, b) => stats(b).impact - stats(a).impact)[0]);
  document.addEventListener("keydown", (e) => {
    if ($("modal").open || e.target.tagName === "SELECT" || e.metaKey || e.altKey || e.ctrlKey) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      if (!$("map").hidden) mapLag(mapOffset + (e.key === "ArrowRight" ? 1 : -1));
      else move(lag + (e.key === "ArrowRight" ? 1 : -1));
    }
  });

  function matrix() {
    const box = $("matrix");
    box.replaceChildren();
    const keys = (p) =>
      Object.keys(p)
        .map(Number)
        .sort((a, b) => p[b] - p[a]);
    const a = keys(arm.p),
      b = keys(arm.q),
      tone = color(target);
    const g = Math.max(15, Math.min(28, Math.floor(330 / Math.max(a.length, b.length))));
    const w = g * b.length + 101,
      h = g * a.length + 100;
    const root = svg(box, "svg", {
      viewBox: "0 0 " + w + " " + h,
      width: w,
      height: h,
      role: "group",
      "aria-label": "Joint winner probabilities",
    });
    root.style.margin = "0 auto";
    const x = (j) => 84 + (j + 0.5) * g,
      y = (j) => 88 + (j + 0.5) * g;
    const label = (t, id) => {
      const s = word(id);
      t.textContent = s.length > 12 ? s.slice(0, 11) + "…" : s;
      svg(t, "title", {}, word(id) + " · " + id);
    };
    a.forEach((id, i) =>
      label(
        svg(root, "text", {
          x: 75,
          y: y(i) + 4,
          fill: id === pair[0] ? "#182743" : "#61708a",
          "font-size": 11,
          "text-anchor": "end",
        }),
        id,
      ),
    );
    b.forEach((id, j) =>
      label(
        svg(root, "text", {
          transform: "translate(" + (x(j) + 2) + " 80) rotate(-62)",
          fill: id === pair[1] ? "#182743" : "#61708a",
          "font-size": 11,
        }),
        id,
      ),
    );
    for (let i = 0; i < a.length; i++)
      for (let j = 0; j < b.length; j++) {
        svg(root, "rect", {
          x: x(j) - g / 2 + 1,
          y: y(i) - g / 2 + 1,
          width: g - 2,
          height: g - 2,
          rx: 3,
          fill: pair[0] === a[i] || pair[1] === b[j] ? "#e7ecf4" : "#f3f5f9",
        });
      }
    for (const item of law.pairs) {
      const [i, j, w] = item,
        cx = x(b.indexOf(j)),
        cy = y(a.indexOf(i));
      const mark = svg(root, "g", {
        role: "button",
        tabindex: "0",
        "aria-label": word(i) + " to " + word(j) + ", " + fmt(w),
        style: "cursor:pointer",
      });
      const tag = word(i) + "   →   " + word(j) + "    " + fmt(w);
      svg(mark, "title", {}, tag);
      svg(mark, "rect", {
        x: cx - g / 2 + 0.75,
        y: cy - g / 2 + 0.75,
        width: g - 1.5,
        height: g - 1.5,
        fill: "transparent",
        rx: 4,
        stroke: item === pair ? "#243351" : original(item) ? "#bf8050" : "none",
        "stroke-width": 1.6,
      });
      svg(mark, "circle", {
        cx,
        cy,
        r: Math.max(1, g * 0.45 * Math.sqrt(w / law.pairs[0][2])),
        fill: i === j ? "#8494b3" : tone,
      });
      mark.onclick = () => choose(item);
      mark.onkeydown = (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          choose(item);
        }
      };
      mark.onpointerenter = () => set("count", tag);
      mark.onpointerleave = () => set("count", law.pairs.length + " feasible pairs");
    }
    set("count", law.pairs.length + " feasible pairs");
  }
  function chart() {
    if (!law) return;
    const box = $("chart");
    box.replaceChildren();
    const w = box.clientWidth,
      h = box.clientHeight;
    if (w < 60) return;
    const root = svg(box, "svg", {
      viewBox: "0 0 " + w + " " + h,
      role: "img",
      "aria-label": "Conditional probability of unequal token IDs",
    });
    const data = law.curve;
    const x = (j) => (data.length === 1 ? w / 2 : 41 + ((w - 58) * j) / (data.length - 1)),
      y = (v) => h - 27 - (h - 40) * v;
    const axis = (a, b, t, align) =>
      svg(root, "text", { x: a, y: b, "text-anchor": align, fill: "#64718a", "font-size": 11 }, t);
    for (const v of [0, 0.25, 0.5, 0.75, 1]) {
      svg(root, "line", {
        x1: 41,
        x2: w - 17,
        y1: y(v),
        y2: y(v),
        stroke: "#d9e1ed",
        "stroke-dasharray": "3 3",
      });
      axis(34, y(v) + 4, 100 * v + "%", "end");
    }
    const jump = Math.max(1, Math.ceil((36 * (data.length - 1)) / (w - 58)));
    for (let i = 0; i < data.length; i++)
      if ((i % jump === 0 && data.length - i - 1 >= jump * 0.7) || i === data.length - 1)
        axis(x(i), h - 6, "+" + i, "middle");
    const pts = data.filter((v) => v.estimate !== null);
    const xy = (v, val) => x(v.lag) + "," + y(val);
    if ($("bounds").checked) {
      const band = data.filter((v) => v.coupling_bounds);
      if (band.length)
        svg(root, "polygon", {
          points: band
            .map((v) => xy(v, v.coupling_bounds[1]))
            .concat([...band].reverse().map((v) => xy(v, v.coupling_bounds[0])))
            .join(" "),
          fill: "#c8d4e6",
          opacity: 0.52,
        });
    }
    for (const k of namesFor(cell)) {
      if (k === target) continue;
      const line = cell.arms[k].modes[mode()].curve.filter((v) => v.estimate !== null);
      svg(root, "polyline", {
        points: line.map((v) => xy(v, v.estimate)).join(" "),
        fill: "none",
        stroke: color(k),
        opacity: 0.5,
        "stroke-width": 1.4,
      });
    }
    svg(root, "polyline", {
      points: pts.map((v) => xy(v, v.estimate)).join(" "),
      fill: "none",
      stroke: color(target),
      "stroke-width": 2.6,
    });
    svg(root, "line", {
      x1: x(lag),
      x2: x(lag),
      y1: 9,
      y2: h - 23,
      stroke: "#8292ac",
      "stroke-dasharray": "3 3",
    });
    for (const v of pts)
      svg(root, "circle", {
        cx: x(v.lag),
        cy: y(v.estimate),
        r: v.lag === lag ? 5.9 : 2.2,
        fill: color(target),
        stroke: v.lag === lag ? "white" : "none",
        "stroke-width": 2,
      });
    root.onclick = (e) =>
      move(
        Math.round(
          ((e.clientX - root.getBoundingClientRect().left - 41) / (w - 58)) * (data.length - 1),
        ),
      );
    const v = data[lag],
      b = v.coupling_bounds;
    const note = $("riskNote");
    note.replaceChildren(el("b", "+" + lag + "    " + fmt(v.estimate) + "    "));
    note.append(
      "  ·  Paired mass " +
        fmt(v.paired_mass) +
        ($("bounds").checked
          ? b
            ? "   ·   Possible range " + fmt(b[0]) + " – " + fmt(b[1]) + " across pairings"
            : "   ·   Range hidden after EOS"
          : "   ·   Click to follow this step in the pair below."),
    );
  }
  $("bounds").onchange = chart;
  new ResizeObserver(chart).observe($("chart"));
  function modal(title, ...nodes) {
    stop();
    set("heading", title);
    $("contents").replaceChildren(...nodes);
    $("modal").showModal();
  }
  $("close").onclick = () => $("modal").close();
  $("browse").onclick = () => {
    const search = el("input"),
      box = el("div");
    search.type = "search";
    search.placeholder = "Trial ID, model, seed or prompt";
    const update = () => {
      const s = search.value.trim().toLowerCase();
      box.replaceChildren();
      for (const [i, c] of cells.entries()) {
        const ids = namesFor(c).map((k) => c.arms[k].index);
        if (
          s &&
          !(c.model + " " + c.prompt + " " + c.seed + " " + ids.join(" ")).toLowerCase().includes(s)
        )
          continue;
        const key = namesFor(c).find((k) => String(c.arms[k].index) === s) || target;
        const b = btn(
          c.model + " · Seed " + c.seed + " · Trials " + ids.join(", "),
          () => {
            $("modal").close();
            select(i, key in c.arms ? key : c.focus);
          },
          "item",
        );
        b.append(el("span", c.prompt));
        box.append(b);
      }
      if (!box.childElementCount) box.append(el("p", "No recorded cells match this search."));
    };
    search.oninput = update;
    update();
    modal("Explore trials", search, box);
    search.focus();
  };
  $("guide").onclick = () =>
    modal(
      "One switch, all feasible winners",
      el(
        "p",
        "The prefix, watermark key and every later random field are fixed. We integrate over one fresh ideal Gumbel field at the switch. Each distinct first ID needs only one model continuation, since the original processor resumes immediately on its own history.",
      ),
      el("h4", "Recorded paths and conditional rollouts"),
      el(
        "p",
        "The dark outline follows your selected pair. The copper outline marks the original pair if feasible. Blue-gray dots are equal IDs. Tiny positive masses have a minimum display size. Blank squares are impossible under the selected pairing.",
      ),
      el(
        "p",
        "The top lines report the chance of different IDs among pairs still observed at each offset. Expected changes sum unconditional mismatch mass over the observed window. When paths end early, missing draws contribute no changes or paired exposure.",
      ),
      el("h4", "What depends on how we share noise?"),
      el(
        "p",
        "Shared Gumbels uses the same random number for the same candidate ID. Maximal agreement places the largest possible mass on matching first IDs and couples the residuals independently. Independent samples A and B separately for the first step only. Later fields are always shared.",
      ),
      el(
        "p",
        "Minimum changes and Maximum changes each optimize one whole-window pairing with the original marginals. They can depend on the future stream, so these are sensitivity bounds. Each displayed extremum has a checkable optimality certificate via the transport tool.",
      ),
      el(
        "p",
        "All pairings shades the sharp pointwise range over joint first-draw laws with these marginals, where all paths are observed. Different lags can need different pairings. The shading is a mathematical range, not a confidence interval. This is a conditional experiment on one prefix and future stream.",
      ),
    );
  $("receipt").onclick = () => {
    const pinned = cell.paths_id ? { paths_id: cell.paths_id } : {};
    const q = {
      trial: arm.index,
      lag,
      mode: mode(),
      pair: pair.slice(0, 2),
      include_text: true,
      ...pinned,
    };
    const fragment =
      "#" + new URLSearchParams({ trial: arm.index, lag, mode: mode(), a: pair[0], b: pair[1] });
    modal(
      "Replay with an agent",
      el(
        "p",
        "Run against the corresponding recording and path bank. Only this query asks for token text.",
      ),
      el("pre", "wmtrace agent atlas '" + JSON.stringify(q) + "'"),
      el(
        "pre",
        "wmtrace agent transport '" +
          JSON.stringify({ trial: arm.index, certificates: true, ...pinned }) +
          "'",
      ),
      el("p", "Append this fragment to the matching atlas URL to reopen this exact pair."),
      el("pre", fragment),
      el("p", "Full atlas SHA-256"),
      el("pre", cell.sha256),
    );
  };
  $("save").onclick = () => {
    const a = el("a");
    a.href = URL.createObjectURL(
      new Blob(
        [
          JSON.stringify({
            schema: "wmtrace.atlas-view/1",
            trial: arm.index,
            lag,
            pair: pair.slice(0, 2),
            mode: mode(),
            cell,
          }),
        ],
        { type: "application/json" },
      ),
    );
    a.download = "atlas-" + arm.index + ".json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 3000);
  };
  let mapPoints = [],
    mapOffset = 0,
    subset = [],
    mapOptions;
  function closeMap() {
    $("map").hidden = true;
    $("desk").hidden = false;
    $("panel").hidden = !design || cells.length < 2;
    $("save").hidden = false;
  }
  function openMap() {
    stop();
    $("map").hidden = false;
    $("desk").hidden = true;
    $("save").hidden = $("panel").hidden = true;
    mapOffset = lag;
    $("method").value = target;
    $("couple").value = ["maximum", "minimum"].includes(mode()) ? "shared" : mode();
    if ($("model").value && $("model").value !== cell.model) $("model").value = "";
    updateMap();
  }
  $("panel").onclick = openMap;
  $("resume").onclick = () => {
    closeMap();
    chart();
  };
  function drawWeights(k) {
    let s = 2026;
    return Array.from({ length: 1000 }, () => {
      const v = new Array(k).fill(0);
      for (let i = 0; i < k; i++) {
        s ^= s << 13;
        s ^= s >>> 17;
        s ^= s << 5;
        v[Math.floor(((s >>> 0) * k) / 4294967296)]++;
      }
      return v;
    });
  }
  function updateMap() {
    const target = $("method").value,
      select = $("against");
    const prev = select.value;
    select.replaceChildren(new Option("Absolute rate", ""));
    for (const m of design.targets) if (m !== target) select.append(new Option("vs " + name(m), m));
    if (prev && prev !== target) select.value = prev;
    const reference = select.value,
      model = $("model").value,
      cluster = $("block").value,
      mode = $("couple").value;
    mapOptions = {
      target,
      mode,
      cluster,
      ...(model ? { model } : {}),
      ...(reference ? { reference } : {}),
    };
    subset = cells.map((c, i) => ({ c, i })).filter(({ c }) => !model || c.model === model);
    const values = design[cluster + "s"],
      blocks = new Map(values.map((v, k) => [v, k]));
    const k = values.length,
      arms = reference ? [target, reference] : [target];
    const draws = drawWeights(k);
    const contrast = (v) =>
      v.some((x) => !Number.isFinite(x)) ? null : v.length === 1 ? v[0] : v[0] - v[1];
    mapPoints = Array.from({ length: design.horizon }, (_, j) => {
      const totals = arms.map((t) => {
        const a = new Array(k).fill(0),
          b = new Array(k).fill(0);
        let o = 0,
          n = 0;
        for (const { c } of subset) {
          const row = c.arms[t].modes[mode].curve[j],
            pos = blocks.get(c[cluster]);
          a[pos] += row.mismatch_mass;
          b[pos] += row.paired_mass;
          if (row.observed != null) {
            o += row.observed;
            n++;
          }
        }
        return {
          a,
          b,
          rate: sum(a) / sum(b),
          obs: o / n,
          n,
          mass: sum(b),
          groups: b.filter((x) => x > 0).length,
        };
      });
      const v = [];
      for (const w of draws) {
        const candidate = contrast(
          totals.map((r) => {
            let a = 0,
              b = 0;
            for (let z = 0; z < k; z++) {
              a += r.a[z] * w[z];
              b += r.b[z] * w[z];
            }
            return a / b;
          }),
        );
        if (candidate != null) v.push(candidate);
      }
      v.sort((a, b) => a - b);
      const quant = (p) => {
        const x = p * (v.length - 1),
          i = Math.floor(x);
        return v[i] + (x - i) * (v[Math.ceil(x)] - v[i]);
      };
      const groups = Math.min(...totals.map((x) => x.groups));
      const band = groups >= 2 && v.length >= 900 && quant(0.975) - quant(0.025) > 1e-14;
      return {
        lag: j,
        estimate: contrast(totals.map((r) => r.rate)),
        observed: contrast(totals.map((r) => r.obs)),
        low: band ? quant(0.025) : null,
        high: band ? quant(0.975) : null,
        groups,
        totals,
      };
    });
    set(
      "design",
      subset.length +
        " prefixes   /   " +
        design.prompts.length +
        " prompts   /   " +
        design.seeds.length +
        " seeds",
    );
    set(
      "compare",
      name(target) +
        (reference ? " − " + name(reference) : "") +
        " · mismatch " +
        (reference ? "difference" : "rate"),
    );
    set(
      "scale",
      (reference ? "Rust below zero · Blue above zero" : "Darker blue means more mismatch mass") +
        " · Dot marks a recorded " +
        (reference ? "contrast" : "mismatch"),
    );
    set(
      "designNote",
      "Click a point to inspect its prefixes. Integrated rates divide summed mismatch mass by paired mass for each arm. Recorded rates always use the original shared draw. Only the first field changes. The shaded band uses 1,000 whole-" +
        cluster +
        " bootstrap draws for a pointwise 95% interval. Other design axes stay fixed. A dash marks no paired exposure.",
    );
    mapLag(mapOffset);
  }
  for (const id of ["method", "against", "model", "block", "couple"]) $(id).onchange = updateMap;
  $("prior").onclick = () => mapLag(mapOffset - 1);
  $("later").onclick = () => mapLag(mapOffset + 1);
  $("api").onclick = () =>
    modal(
      "Repeat this estimate",
      el(
        "p",
        "Run against the study and its matching bank. The estimate is a fraction. Differences are target minus reference.",
      ),
      el(
        "pre",
        "wmtrace agent integrated '" +
          JSON.stringify({ ...mapOptions, lag: mapOffset }).replaceAll("'", "'\\''") +
          "'",
      ),
    );
  const pp = (x) => (x == null ? "—" : (x > 0 ? "+" : "") + (100 * x).toFixed(2) + " pp");
  function mapLag(j) {
    const { target, reference, mode, cluster } = mapOptions;
    mapOffset = Math.max(0, Math.min(j, mapPoints.length - 1));
    const p = mapPoints[mapOffset],
      show = reference ? pp : (x) => (x == null ? "—" : (x * 100).toFixed(2) + "%");
    $("prior").disabled = !p.lag;
    $("later").disabled = p.lag === mapPoints.length - 1;
    set("lag", "+" + p.lag);
    set("estimate", show(p.estimate));
    set(
      "interval",
      p.low == null ? "Interval unavailable" : "95% CI   " + show(p.low) + " to " + show(p.high),
    );
    set(
      "record",
      "Recorded   " +
        show(p.observed) +
        " · " +
        p.groups +
        " " +
        cluster +
        " blocks" +
        (p.groups < 10 ? " (few blocks)" : ""),
    );
    set(
      "exposure",
      p.totals
        .map(
          (row, n) =>
            name(n ? reference : target) +
            "   " +
            row.mass.toFixed(2) +
            " expected pairs · " +
            row.n +
            " observed",
        )
        .join("\n"),
    );
    set("heatTitle", "Mismatch mass by prefix at +" + p.lag);
    const tip = "Each column follows one seed. Choose a tile to replay the target at this offset.";
    set("tip", tip);
    const box = $("tiles");
    box.replaceChildren();
    const grid = el("div", null, "tilegrid");
    grid.style.gridTemplateColumns = "140px repeat(" + design.seeds.length + ",minmax(27px,1fr))";
    grid.append(el("span", "Prompt × seed"));
    design.seeds.forEach((s, i) => {
      const h = el("span", "S" + (i + 1));
      h.title = "Seed " + s;
      grid.append(h);
    });
    const groups = new Map();
    for (const item of subset) {
      const { c } = item;
      const k =
        c.model +
        " · P" +
        (design.prompts.indexOf(c.prompt) + 1) +
        (design.positions.length > 1 ? " #" + (c.at + 1) : "");
      if (!groups.has(k)) groups.set(k, new Map());
      groups.get(k).set(c.seed, item);
    }
    for (const [key, row] of groups) {
      const label = el("span", key);
      label.title = row.values().next().value.c.prompt;
      grid.append(label);
      for (const seed of design.seeds) {
        const entry = row.get(seed);
        if (!entry) {
          grid.append(el("span", "—"));
          continue;
        }
        const { c, i } = entry;
        const point = (t) => c.arms[t].modes[mode].curve[p.lag],
          a = point(target),
          b = reference ? point(reference) : null;
        const v = a.mismatch_mass - (b?.mismatch_mass ?? 0),
          alive = a.paired_mass > 0 || b?.paired_mass > 0;
        const obs =
          a.observed == null || (b && b.observed == null) ? null : a.observed - (b?.observed ?? 0);
        const desc =
          "Trial " +
          c.arms[target].index +
          " · " +
          key +
          " · Seed " +
          seed +
          " · " +
          show(v) +
          " mismatch mass · " +
          c.prompt;
        const tile = btn(
          obs ? (obs < 0 ? "−" : "•") : alive ? "" : "–",
          () => {
            $("pairing").value = mode;
            select(i, target, p.lag);
            window.scrollTo(0, 0);
          },
          "tile",
        );
        tile.title = desc;
        tile.setAttribute("aria-label", desc);
        tile.onpointerenter = tile.onfocus = () => set("tip", desc);
        tile.onpointerleave = tile.onblur = () => set("tip", tip);
        if (alive) {
          tile.style.background =
            "rgba(" +
            (v < 0 ? "188,80,41" : "50,92,160") +
            "," +
            (0.075 + 0.925 * Math.sqrt(Math.abs(v))) +
            ")";
          if (Math.abs(v) > 0.2) tile.style.color = "white";
        }
        grid.append(tile);
      }
    }
    box.append(grid);
    plotPanel();
  }
  function plotPanel() {
    if ($("map").hidden || !mapPoints.length) return;
    const box = $("population");
    box.replaceChildren();
    const w = box.clientWidth,
      h = box.clientHeight;
    if (w < 64) return;
    const svgRoot = svg(box, "svg", {
      viewBox: "0 0 " + w + " " + h,
      role: "img",
      "aria-label": "Recorded and integrated mismatch estimates by offset",
    });
    const v = mapPoints.flatMap((p) => [p.estimate, p.observed, p.low, p.high]).filter((z) => z != null);
    const scale = Math.min(1, Math.max(0.05, Math.ceil(Math.max(...v.map(Math.abs)) * 20) / 20));
    const bottom = mapOptions.reference ? -scale : 0;
    const x = (j) => (mapPoints.length === 1 ? w / 2 : 51 + ((w - 68) * j) / (mapPoints.length - 1)),
      y = (a) => h - 32 - ((h - 48) * (a - bottom)) / (scale - bottom);
    for (let i = 0; i < 5; i++) {
      const n = bottom + (i * (scale - bottom)) / 4;
      svg(svgRoot, "line", {
        x1: 51,
        x2: w - 17,
        y1: y(n),
        y2: y(n),
        stroke: n ? "#dce4ed" : "#94a5c2",
        "stroke-dasharray": n ? "3 4" : "none",
      });
      svg(
        svgRoot,
        "text",
        { x: 46, y: y(n) + 4, "font-size": 11, fill: "#68758e", "text-anchor": "end" },
        Number((n * 100).toFixed(2)) + (bottom ? "" : "%"),
      );
    }
    const hop = Math.max(1, Math.ceil((34 * (mapPoints.length - 1)) / (w - 68)));
    const tone = color(mapOptions.target);
    for (const pt of mapPoints)
      if (pt.lag % hop === 0)
        svg(
          svgRoot,
          "text",
          { x: x(pt.lag), y: h - 9, "font-size": 11, fill: "#68758e", "text-anchor": "middle" },
          "+" + pt.lag,
        );
    const xy = (p, k) => x(p.lag) + "," + y(p[k]);
    for (const k of ["low", "observed", "estimate"]) {
      let group = [];
      function finish() {
        if (!group.length) return;
        const points = group.map((p) => xy(p, k));
        if (k === "low")
          svg(svgRoot, "polygon", {
            points: points.concat([...group].reverse().map((p) => xy(p, "high"))).join(" "),
            fill: tone,
            opacity: 0.14,
          });
        else
          svg(svgRoot, "polyline", {
            points: points.join(" "),
            stroke: k === "observed" ? "#66768c" : tone,
            "stroke-width": k === "observed" ? 1.7 : 2.6,
            fill: "none",
            "stroke-dasharray": k === "observed" ? "5 4" : "none",
          });
        group = [];
      }
      for (const p of mapPoints) {
        if (p[k] != null) group.push(p);
        else finish();
      }
      finish();
    }
    svg(svgRoot, "line", { x1: x(mapOffset), x2: x(mapOffset), y1: 9, y2: h - 29, stroke: "#8392ad" });
    for (const p of mapPoints)
      if (p.estimate != null)
        svg(svgRoot, "circle", {
          cx: x(p.lag),
          cy: y(p.estimate),
          r: p.lag === mapOffset ? 6 : 2.5,
          fill: tone,
          stroke: p.lag === mapOffset ? "white" : "none",
          "stroke-width": 2,
        });
    svgRoot.onclick = (e) =>
      mapLag(
        Math.round(
          ((e.clientX - svgRoot.getBoundingClientRect().left - 51) / (w - 68)) * (mapPoints.length - 1),
        ),
      );
  }
  new ResizeObserver(plotPanel).observe($("population"));

  async function start() {
    const raw = atob($("bank").textContent.trim());
    $("bank").textContent = "";
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    const data = await new Response(
      new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip")),
    ).json();
    cells = data.cells;
    design = data.design;
    if (design && cells.length > 1) {
      $("panel").hidden = false;
      for (const m of design.targets) $("method").append(new Option(name(m), m));
      $("model").append(new Option("All models", ""));
      for (const m of design.models) $("model").append(new Option(m, m));
    }
    const params = new URLSearchParams(location.hash.slice(1));
    if (Array.from($("pairing").options).some((o) => o.value === params.get("mode")))
      $("pairing").value = params.get("mode");
    const id = Number(params.get("trial") ?? data.focus);
    const i = cells.findIndex((c) => Object.values(c.arms).some((a) => a.index === id));
    const k = i < 0 ? null : namesFor(cells[i]).find((t) => cells[i].arms[t].index === id);
    $("loading").hidden = true;
    $("desk").hidden = false;
    select(Math.max(0, i), k, Math.max(0, parseInt(params.get("lag"), 10) || 0));
    if (i >= 0 && params.has("a") && params.has("b")) {
      const wanted = law.pairs.find(
        ([x, y]) => String(x) === params.get("a") && String(y) === params.get("b"),
      );
      if (wanted) choose(wanted);
      else
        modal(
          "Pair unavailable",
          el(
            "p",
            "These IDs are infeasible under the selected first-draw law. The default pair is shown.",
          ),
        );
    }
    if (params.has("panel") && design) openMap();
    if (i === -1 && params.has("trial")) $("browse").click();
  }
  start().catch((e) => set("loading", e.message));
})();
