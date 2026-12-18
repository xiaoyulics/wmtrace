(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const txt = (id, s) => ($(id).textContent = s);
  const el = (tag, s, css) => {
    const node = document.createElement(tag);
    if (s != null) node.textContent = s;
    if (css) node.className = css;
    return node;
  };
  const btn = (s, f, css) => {
    const b = el("button", s, css);
    b.onclick = f;
    return b;
  };
  const clear = (id) => {
    const e = $(id);
    e.replaceChildren();
    return e;
  };
  const pick = (id, choices, selected = "") => {
    const s = $(id);
    s.replaceChildren(...choices.map(([key, v]) => new Option(v, key)));
    s.value = selected;
    if (s.selectedIndex < 0) s.selectedIndex = 0;
    return s.value;
  };
  const alias = new Map(
    Object.entries({
      kgw: "KGW",
      unigram: "Unigram",
      gamma: "Gamma",
      sweet: "SWEET",
      dipmark: "DiPmark",
      delta: "Delta-Reweight",
      synthid: "SynthID-Text",
      adaptive: "Adaptive",
      plain: "Unmarked",
    }),
  );
  const name = (id) => alias.get(id) || id;
  const pct = (v) => (v == null ? "—" : (100 * v).toFixed(1) + "%");
  const colorList = [
    "#3c62ac",
    "#c66547",
    "#258271",
    "#915aa2",
    "#ae7c19",
    "#277b97",
    "#b64572",
    "#5d6477",
  ];
  const config = JSON.parse($("config").textContent);
  const live = !!config.auth;
  const embedded = $("bank").textContent.trim();
  clear("bank");
  clear("config");
  const template = document.documentElement.cloneNode(true);
  const csp = template.querySelector("meta[http-equiv]");
  csp.content = csp.content.replace("connect-src 'self'", "connect-src 'none'");
  $("arena").hidden = !live;
  let groupBy = "",
    groupPage = 0;
  let study,
    plan,
    cache,
    points,
    lines,
    selected,
    lag = 0,
    trial = -1,
    offset = 0,
    order = [],
    page = 0,
    timer,
    refTrial = false,
    job = null,
    notifyTimer,
    geometry,
    origin;
  const size = 8;
  const color = (t) => colorList[plan.targets.indexOf(t) % colorList.length];
  const tag = (m) => (m === "smol-135m" ? "SmolLM2-135M" : m === "smol-360m" ? "SmolLM2-360M" : m);
  const point = () => lines?.get(selected)?.[lag];
  const metric = () => $("metric").value;
  const ref = () => $("reference").value;
  const unit = () => $("cluster").value;
  const signed = (x, d = 1) =>
    x == null ? "—" : (x > 0 ? "+" : "") + (x * 100).toFixed(d) + (ref() ? " pp" : "%");
  const fmt = (x) => (ref() ? signed(x) : pct(x));
  const word = (r, d) =>
    d ? r.labels[d.id].trim() || r.labels[d.id].replaceAll("\n", "↵").replaceAll(" ", "·") : "EOS";
  function note(message) {
    clearTimeout(notifyTimer);
    $("notice").hidden = false;
    txt("notice", message);
    notifyTimer = setTimeout(() => ($("notice").hidden = true), 6000);
  }
  function dialog(title, ...nodes) {
    stop();
    txt("title", title);
    clear("body").append(...nodes);
    if (!$("dialog").open) $("dialog").showModal();
  }
  $("close").onclick = () => $("dialog").close();
  async function unpack(data) {
    if (typeof data === "string") {
      const str = atob(data);
      data = new Uint8Array(str.length);
      for (let i = 0; i < str.length; i++) data[i] = str.charCodeAt(i);
    }
    const stream = new Blob([data]).stream();
    return new Response(
      data[0] === 31 && data[1] === 139 ? stream.pipeThrough(new DecompressionStream("gzip")) : stream,
    ).json();
  }
  function validate(s) {
    const p = s.plan;
    const check = (v, m = "Invalid study file. Run wmtrace verify-study for details.") => {
      if (!v) throw Error(m);
    };
    check(s.schema === "wmtrace.study/1" && p && Array.isArray(s.trials) && Array.isArray(s.skipped));
    for (const k of ["models", "prompts", "seeds", "positions", "targets"])
      check(Array.isArray(p[k]) && p[k].length && new Set(p[k]).size === p[k].length);
    check(
      [...p.models, p.source, ...p.targets].every(
        (v) => typeof v === "string" && /^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,47}$/.test(v),
      ),
    );
    check(
      !p.targets.includes(p.source) &&
        p.prompts.every((v) => typeof v === "string" && v.trim()) &&
        [...p.seeds, ...p.positions].every((v) => Number.isSafeInteger(v) && v >= 0),
    );
    check(Number.isInteger(p.horizon) && p.horizon > 0 && p.horizon <= 2048);
    const count = p.models.length * p.prompts.length * p.seeds.length * p.positions.length;
    check(s.trials.length + p.targets.length * s.skipped.length === count * p.targets.length);
    const seen = new Set(),
      history = new Map(),
      streams = new Map();
    const locate = (r) => {
      check(
        p.models.includes(r.model) &&
          p.prompts.includes(r.prompt) &&
          p.seeds.includes(r.seed) &&
          p.positions.includes(r.at),
      );
      return [r.model, p.prompts.indexOf(r.prompt), r.seed, r.at].join("/");
    };
    const add = (k) => {
      check(!seen.has(k), "Duplicate trial.");
      seen.add(k);
    };
    for (const r of s.skipped) {
      check(r.reason === "eos" && r.eos_index < r.at);
      for (const target of p.targets) add(locate(r) + "/" + target);
    }
    return s.trials.map((r) => {
      const key = locate(r);
      add(key + "/" + r.target);
      check(
        r.schema === "wmtrace.pulse/1" &&
          r.parent_schema === "wmtrace.arena/1" &&
          r.source === p.source &&
          p.targets.includes(r.target) &&
          r.coupling === "wmtrace.gumbel/1" &&
          r.prefix_ids.length === r.at &&
          r.horizon === p.horizon &&
          r.steps.length &&
          r.steps.length <= p.horizon &&
          r.noise_sha256.length === r.steps.length,
      );
      const parent = history.get(key) || r;
      check(
        parent.prefix_ids.join() === r.prefix_ids.join() &&
          parent.prompt_ids.join() === r.prompt_ids.join(),
      );
      history.set(key, parent);
      let flip = 0,
        doneA = false,
        doneB = false,
        same = true;
      const different = [],
        tv = [],
        pa = [],
        pb = [];
      r.steps.forEach((f, i) => {
        check(f.index === r.at + i && !!f.a === !doneA && !!f.b === !doneB && (f.a || f.b));
        check(
          (!f.a || f.a.algorithm === p.source) && (!f.b || f.b.algorithm === (i ? p.source : r.target)),
        );
        check(["temperature", "top_p", "top_k"].every((k) => f.sampling[k] === p.sampling[k]));
        const field = [r.seed, r.info.vocab_size, f.index].join("/");
        const digest = r.noise_sha256[i];
        check(/^[a-f0-9]{64}$/.test(digest) && (!streams.has(field) || streams.get(field) === digest));
        streams.set(field, digest);
        check(f.a?.id === parent.steps[i]?.a?.id);
        const noise = new Map();
        for (const d of [f.a, f.b])
          if (d) {
            check(d.rows.length > 0 && d.rows.length <= f.sampling.top_k);
            const used = new Set();
            for (const row of d.rows) {
              const [id, , , g] = row;
              check(
                row.length === 4 &&
                  row.every(Number.isFinite) &&
                  Number.isInteger(id) &&
                  id >= 0 &&
                  !used.has(id) &&
                  typeof r.labels[id] === "string",
              );
              check(!noise.has(id) || noise.get(id) === g);
              noise.set(id, g);
              used.add(id);
            }
          }
        const m = window.wmPulse.measure(f);
        if (m.change !== null) {
          if (!i) flip = m.flip;
          if (same && i) check(!m.change && m.tv === 0);
          if (m.change) same = false;
          different.push(+m.change);
          tv.push(m.tv);
          pa.push(m.a.p);
          pb.push(m.b.p);
        }
        if (f.a) doneA = r.info.eos_ids.includes(f.a.id);
        if (f.b) doneB = r.info.eos_ids.includes(f.b.id);
      });
      check(r.steps.length === p.horizon || (doneA && doneB));
      const last = different.lastIndexOf(1);
      return {
        key,
        flip,
        different,
        tv,
        pa,
        pb,
        last,
        remaining: different.map((_, j) => +(j <= last)),
      };
    });
  }
  function mount(s, label, view = {}) {
    stop();
    const computed = validate(s);
    $("atlas").hidden = true;
    study = s;
    cache = computed;
    plan = s.plan;
    origin = label;
    const filters = [
      ["model", plan.models, "All models", (m) => tag(m)],
      [
        "prompt",
        plan.prompts,
        "All prompts",
        (v, i) => "P" + (i + 1) + " · " + v.slice(0, 48) + (v.length > 48 ? "…" : ""),
      ],
      ["seed", plan.seeds, "All seeds", (v) => "Seed " + v],
      ["at", plan.positions, "All positions", (v) => "Fork #" + (v + 1)],
    ];
    for (const [id, values, all, display] of filters) {
      pick(id, [["", all], ...values.map((v, i) => [String(i), display(v, i)])], view[id] ?? "");
      $(id).hidden = values.length === 1;
    }
    pick(
      "reference",
      [["", "Absolute rates"], ...plan.targets.map((t) => [t, "vs " + name(t)])],
      view.reference ?? "",
    );
    $("reference").hidden = plan.targets.length === 1;
    $("metric").value = view.metric || "different";
    $("cluster").value = view.cluster || "seed";
    $("complete").checked = !!view.complete;
    $("conditional").checked = !!view.conditional;
    $("ci").checked = view.ci !== false;
    $("order").value = view.order || "return";
    groupBy = view.groupBy || "";
    groupPage = 0;
    lag = Math.min(view.lag ?? Math.floor(plan.horizon / 2), plan.horizon - 1);
    selected = view.selected || (plan.targets.includes("gamma") ? "gamma" : plan.targets[0]);
    txt(
      "heading",
      plan.positions.length === 1
        ? "One switch at token #" + (plan.positions[0] + 1)
        : "One switch at " + plan.positions.length + " positions",
    );
    txt(
      "description",
      name(plan.source) +
        "  →  " +
        (plan.targets.length === 1 ? name(plan.targets[0]) : plan.targets.length + " alternatives") +
        " for one draw  →  " +
        name(plan.source) +
        " again",
    );
    const counts = clear("counts");
    for (const [n, label] of [
      [plan.models.length, "model"],
      [plan.prompts.length, "prompt"],
      [plan.seeds.length, "seed"],
      [s.trials.length, "fork"],
    ]) {
      const item = el("div");
      item.append(el("strong", n.toLocaleString("en-US")), el("span", label + (n === 1 ? "" : "s")));
      counts.append(item);
    }
    txt(
      "foot",
      origin +
        " · " +
        plan.horizon +
        " steps per window · " +
        s.skipped.length +
        " starts skipped after EOS",
    );
    $("work").hidden = false;
    $("loading").hidden = true;
    $("new").disabled = false;
    $("export").disabled = $("agent").disabled = false;
    calculate(view.trial);
    if (trial === view.trial && trial >= 0) {
      if (view.refTrial && ref()) {
        refTrial = true;
        details();
      }
      move(view.offset ?? lag);
    }
  }
  function getFilters() {
    const vals = {};
    for (const k of ["model", "seed", "at", "prompt"])
      if ($(k).value !== "") vals[k] = plan[k === "at" ? "positions" : k + "s"][+$(k).value];
    return vals;
  }
  function viewState() {
    const obj = {
      lag,
      selected,
      trial,
      groupBy,
      offset,
      refTrial,
      ci: $("ci").checked,
      conditional: $("conditional").checked,
      complete: $("complete").checked,
    };
    for (const k of ["model", "seed", "at", "prompt", "reference", "metric", "cluster", "order"])
      obj[k] = $(k).value;
    return obj;
  }

  // Identical block draws and interpolated quantiles to curves.py. One block
  // includes every model, alternative and position using that shared seed.
  function weights(k) {
    let state = 2026;
    return Array.from({ length: 1000 }, () => {
      const block = new Uint32Array(k);
      for (let j = 0; j < k; j++) {
        state ^= state << 13;
        state ^= state >>> 17;
        state ^= state << 5;
        block[Math.floor(((state >>> 0) * k) / 4294967296)]++;
      }
      return block;
    });
  }
  function summarize(q, draws, k) {
    const numer = new Float64Array(k),
      denom = new Uint32Array(k);
    q.indices.forEach((i, j) => {
      const block = q.blocks[j];
      numer[block] +=
        cache[i][metric()][q.lag] - (ref() ? cache[q.reference_indices[j]][metric()][q.lag] : 0);
      denom[block]++;
    });
    const n = q.indices.length;
    const clusters = denom.reduce((s, v) => s + (v > 0), 0);
    Object.assign(q, {
      n,
      clusters,
      low: null,
      high: null,
      estimate: n ? numer.reduce((a, b) => a + b, 0) / n : null,
      valid_reps: 0,
      status: "empty",
    });
    delete q.blocks;
    if (!n) return;
    const samples = [];
    for (const counts of draws) {
      let num = 0,
        d = 0;
      for (let j = 0; j < k; j++) {
        num += counts[j] * numer[j];
        d += counts[j] * denom[j];
      }
      if (d) samples.push(num / d);
    }
    q.valid_reps = samples.length;
    if (clusters < 2) {
      q.status = "one_cluster";
      return;
    }
    if (samples.length < 900) {
      q.status = "sparse";
      return;
    }
    samples.sort((a, b) => a - b);
    const quantile = (p) => {
      const x = p * (samples.length - 1),
        j = Math.floor(x);
      return samples[j] + (x - j) * (samples[Math.ceil(x)] - samples[j]);
    };
    const lo = quantile(0.025),
      hi = quantile(0.975);
    if (hi - lo <= 1e-14) {
      q.status = "degenerate";
      return;
    }
    Object.assign(q, { low: lo, high: hi, status: clusters < 10 ? "few_clusters" : "ok" });
  }
  function seriesBy(filters) {
    const cluster = unit(),
      reference = ref(),
      conditional = $("conditional").checked;
    const levels = filters[cluster] != null ? [filters[cluster]] : plan[cluster + "s"];
    const groups = new Map(plan.targets.map((t) => [t, new Map()]));
    study.trials.forEach((r, i) => {
      if (
        Object.entries(filters).some(([k, v]) => r[k] !== v) ||
        (conditional && !cache[i].different[0]) ||
        ($("complete").checked && cache[i].different.length !== plan.horizon)
      )
        return;
      groups.get(r.target).set(cache[i].key, i);
    });
    const draws = weights(levels.length);
    const lines = new Map();
    for (const [t, group] of groups) {
      if (reference === t) continue;
      const series = Array.from({ length: plan.horizon }, (_, lag) => ({
        target: t,
        lag,
        indices: [],
        reference_indices: [],
        blocks: [],
      }));
      for (const [key, i] of group) {
        const j = reference ? groups.get(reference).get(key) : undefined;
        if (reference && j == null) continue;
        const block = levels.indexOf(study.trials[i][cluster]);
        let n = cache[i].different.length;
        if (reference) n = Math.min(n, cache[j].different.length);
        for (let l = 0; l < n; l++) {
          series[l].indices.push(i);
          series[l].blocks.push(block);
          if (reference) series[l].reference_indices.push(j);
        }
      }
      for (const q of series) summarize(q, draws, levels.length);
      lines.set(t, series);
    }
    return lines;
  }
  function calculate(prefer) {
    stop();
    const filters = getFilters();
    $("clear").hidden =
      !Object.keys(filters).length && !ref() && !$("conditional").checked && !$("complete").checked;
    lines = seriesBy(filters);
    points = [...lines.values()].flat();
    if (!lines.has(selected) || !point()?.n) {
      selected = [...lines.keys()].find((t) => lines.get(t)[lag]?.n) || lines.keys().next().value;
    }
    const key = clear("key");
    for (const [t] of lines) {
      const b = btn(null, () => selectPoint(t, lag));
      b.style.setProperty("--tone", color(t));
      b.append(el("i"), el("span", name(t)), el("strong"));
      b.dataset.target = t;
      key.append(b);
    }
    selectPoint(selected, lag, prefer);
  }
  for (const k of [
    "model",
    "seed",
    "prompt",
    "at",
    "conditional",
    "complete",
    "metric",
    "reference",
    "cluster",
  ])
    $(k).onchange = () => {
      if (k === groupBy) groupBy = "";
      calculate(trial);
    };
  $("clear").onclick = () => {
    for (const k of ["model", "seed", "prompt", "at", "reference"]) $(k).value = "";
    $("conditional").checked = $("complete").checked = false;
    calculate();
  };
  $("ci").onchange = () => {
    chart();
    caption();
    if (groupBy) table();
  };
  $("order").onchange = () => selectPoint(selected, lag);
  function caption() {
    const q = point();
    for (const b of $("key").children) {
      const t = b.dataset.target;
      b.setAttribute("aria-pressed", selected === t);
      b.querySelector("strong").textContent = fmt(lines.get(t)[lag]?.estimate);
    }
    const c = $("estimate");
    c.replaceChildren();
    const tag = el("b", name(selected) + (ref() ? " − " + name(ref()) : "") + "   +" + lag);
    tag.style.color = color(selected);
    c.append(tag, el("strong", fmt(q.estimate)));
    if ($("ci").checked)
      c.append(
        el("span", q.low == null ? "CI unavailable" : "95% CI  " + fmt(q.low) + " – " + fmt(q.high)),
      );
    txt(
      "sample",
      q.n +
        " " +
        (ref() ? "matched" : "paired") +
        " · " +
        q.clusters +
        " " +
        unit() +
        (q.clusters === 1 ? "" : "s"),
    );
    const warning = {
      empty: "No pairs here.",
      one_cluster: "Only one block. No interval.",
      sparse: "Too few nonempty resamples.",
      degenerate: "No bootstrap spread. Interval omitted.",
      few_clusters: "Few blocks. Interpret cautiously.",
    }[q.status];
    const scope = unit() === "seed" ? "fixed prompts" : "fixed seeds";
    txt(
      "note",
      ($("ci").checked
        ? (warning ? warning + " " : "") + "Pointwise bootstrap · 1,000 draws · " + scope + ". "
        : "") +
        ($("complete").checked
          ? "Fixed pairs selected by survival."
          : ref()
            ? "Paired differences in percentage points."
            : "Both paths must reach the selected lag."),
    );
  }
  function svg(parent, tag, attrs, value) {
    const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (value != null) n.textContent = value;
    parent.append(n);
    return n;
  }
  function chart() {
    if (!lines || !$("chart").clientWidth) return;
    const node = clear("chart");
    const w = node.clientWidth,
      h = node.clientHeight,
      L = 46,
      R = w - 17,
      T = 14,
      B = h - 30,
      n = plan.horizon;
    node.setAttribute("viewBox", "0 0 " + w + " " + h);
    const showCI = $("ci").checked;
    let extent = 0.1;
    for (const q of points) {
      extent = Math.max(extent, Math.abs(q.estimate ?? 0));
      if (showCI) extent = Math.max(extent, Math.abs(q.low ?? 0), Math.abs(q.high ?? 0));
    }
    const top = Math.min(1, Math.ceil(extent * 10 + 0.15) / 10);
    const bottom = ref() ? -top : 0;
    const x = (i) => (n === 1 ? (L + R) / 2 : L + ((R - L) * i) / (n - 1)),
      y = (v) => B - ((v - bottom) * (B - T)) / (top - bottom);
    geometry = { L, R, T, B, x, y };
    const grid = (x1, y1, x2, y2, stroke, dash = "") =>
      svg(node, "line", { x1, y1, x2, y2, stroke, "stroke-dasharray": dash });
    const axis = (x, y, t, align) =>
      svg(node, "text", { x, y, fill: "#687490", "text-anchor": align, "font-size": 11 }, t);
    const ticks = ref()
      ? 4
      : top === 0.3 || top === 0.6 || top === 0.9
        ? 3
        : top === 0.5 || top === 1
          ? 5
          : 4;
    for (let i = 0; i <= ticks; i++) {
      const v = bottom + ((top - bottom) * i) / ticks;
      grid(L, y(v), R, y(v), Math.abs(v) < 1e-9 ? "#b3bfd6" : "#d7deeb", i > 0 ? "3 4" : "");
      axis(L - 10, y(v) + 4, +(v * 100).toFixed(1) + (ref() ? "" : "%"), "end");
    }
    const stride = Math.max(1, Math.ceil((37 * (n - 1)) / (R - L)));
    for (let i = 0; i < n; i++)
      if ((i % stride === 0 && n - 1 - i >= stride * 0.7) || i === n - 1)
        axis(x(i), B + 21, "+" + i, "middle");
    const active = lines.get(selected),
      tone = color(selected);
    function segments(series, k) {
      const out = [];
      let part = [];
      for (const q of series) {
        if (q[k] != null) part.push(q);
        else if (part.length) {
          out.push(part);
          part = [];
        }
      }
      if (part.length) out.push(part);
      return out;
    }
    const line = (arr, k) => arr.map((q) => x(q.lag) + "," + y(q[k])).join(" L");
    if (showCI)
      for (const part of segments(active, "low")) {
        const pts = "M" + line(part, "high") + " L" + line([...part].reverse(), "low") + "Z";
        svg(node, "path", { d: pts, fill: tone, opacity: 0.135 });
        for (const k of ["low", "high"])
          svg(node, "path", {
            d: "M" + line(part, k),
            fill: "none",
            stroke: tone,
            "stroke-opacity": 0.33,
            "stroke-width": 0.9,
          });
      }
    const q = point();
    grid(x(lag), T, x(lag), B, "#8796b3", "3 3");
    for (const [t, s] of [...lines].sort(([a], [b]) => +(a === selected) - +(b === selected))) {
      const focus = t === selected,
        c = color(t);
      const g = svg(node, "g", { opacity: focus ? 1 : 0.79, "data-series": t });
      for (const part of segments(s, "estimate")) {
        svg(g, "path", {
          d: "M" + line(part, "estimate"),
          fill: "none",
          stroke: c,
          "stroke-width": focus ? 2.7 : 1.8,
          "stroke-linecap": "round",
          "stroke-linejoin": "round",
        });
        for (const p of part) {
          const here = p.lag === lag;
          const dot = svg(g, "circle", {
            cx: x(p.lag),
            cy: y(p.estimate),
            r: here ? (focus ? 5.8 : 3.6) : focus ? 2.6 : n <= 48 ? 1.7 : 1,
            fill: c,
            stroke: here ? "#fff" : c,
            "stroke-width": here ? 1.9 : 0.4,
            "data-lag": p.lag,
            "data-target": t,
          });
          if (here && focus)
            svg(g, "circle", {
              cx: x(lag),
              cy: y(p.estimate),
              r: 8,
              fill: "none",
              stroke: tone,
              "stroke-width": 1.3,
            });
          dot.setAttribute("aria-label", name(t) + " +" + p.lag + " " + fmt(p.estimate));
        }
      }
    }
    if (q.low != null && showCI) {
      const g = svg(node, "g", { stroke: tone, "stroke-width": 1.3 });
      for (const val of [q.low, q.high])
        svg(g, "line", { x1: x(lag) - 4, y1: y(val), x2: x(lag) + 4, y2: y(val) });
      for (const val of [q.low, q.high])
        if (Math.abs(y(val) - y(q.estimate)) > 9)
          svg(g, "line", {
            x1: x(lag),
            x2: x(lag),
            y1: y(val),
            y2: y(q.estimate) + Math.sign(y(val) - y(q.estimate)) * 9,
          });
    }
    $("blank").hidden = points.some((p) => p.n);
  }
  function nearest(e) {
    if (!geometry) return;
    const { L, R, x, y } = geometry,
      r = $("chart").getBoundingClientRect();
    if (e.target.dataset.target) return lines.get(e.target.dataset.target)[+e.target.dataset.lag];
    const j = Math.min(
      plan.horizon - 1,
      Math.max(0, Math.round(((e.clientX - r.left - L) / (R - L)) * (plan.horizon - 1))),
    );
    const candidates = [...lines.values()].map((s) => s[j]).filter((q) => q?.n);
    const dist = (q) => Math.abs(y(q.estimate) - (e.clientY - r.top));
    return candidates.sort(
      (a, b) => dist(a) - dist(b) || +(b.target === selected) - +(a.target === selected),
    )[0];
  }
  $("chart").onclick = (e) => {
    const q = nearest(e);
    if (q) {
      $("tip").hidden = true;
      selectPoint(q.target, q.lag);
      if (innerWidth < 901) $("replay").scrollIntoView({ block: "start" });
    }
  };
  $("chart").onpointermove = (e) => {
    const q = nearest(e),
      t = $("tip");
    if (!q) {
      t.hidden = true;
      return;
    }
    t.hidden = false;
    txt(
      "tip",
      name(q.target) +
        "  +" +
        q.lag +
        "   " +
        fmt(q.estimate) +
        (q.low != null ? "   [" + fmt(q.low) + ", " + fmt(q.high) + "]" : "") +
        "   n=" +
        q.n,
    );
    const r = $("chart").getBoundingClientRect();
    t.style.left = Math.max(0, Math.min(r.width - t.offsetWidth, e.clientX - r.left + 12)) + "px";
    t.style.top = Math.max(0, e.clientY - r.top - 45) + "px";
  };
  $("chart").onpointerleave = () => ($("tip").hidden = true);
  new ResizeObserver(chart).observe($("chart"));

  function selectPoint(t, l, prefer) {
    stop();
    selected = t;
    lag = l;
    refTrial = false;
    offset = l;
    chart();
    caption();
    const q = point();
    const score = (i) => {
      const c = cache[i],
        mode = $("order").value;
      if (mode === "index") return 0;
      if (mode === "gap") return c.tv[lag];
      if (mode === "return") {
        let gap = 0;
        for (let j = lag - 1; j > 0 && !c.different[j]; j--) gap++;
        return c.different[lag] ? gap + 2 : +(c.last > lag);
      }
      return c.different[lag];
    };
    order = q.indices
      .map((i, j) => ({ i, other: q.reference_indices[j] }))
      .sort((a, b) => score(b.i) - score(a.i) || a.i - b.i);
    const index = order.findIndex((r) => r.i === prefer);
    choose(Math.max(0, index));
  }
  let cursor = 0;
  function choose(index) {
    stop();
    cursor = index;
    page = Math.floor(index / size);
    offset = lag;
    refTrial = false;
    trial = order[cursor]?.i ?? -1;
    $("empty").hidden = !!order.length;
    $("evidence").hidden = !order.length;
    $("older").disabled = $("newer").disabled = order.length < 2;
    txt("ordinal", order.length ? index + 1 + " / " + order.length : "—");
    table();
    if (order.length) details();
  }
  function details() {
    const index = refTrial ? order[cursor].other : trial;
    const r = study.trials[index],
      c = cache[index],
      p = plan.prompts.indexOf(r.prompt);
    txt("meta", tag(r.model) + " · Seed " + r.seed + " · Trial " + index);
    txt("question", "P" + (p + 1) + "   " + r.prompt);
    $("question").title = r.prompt;
    $("question").onclick = () =>
      dialog(
        "Prompt " + (p + 1),
        el("p", r.prompt),
        el("h3", "Shared prefix"),
        el("p", r.prefix_text || "Start of completion"),
        el("h3", "Recorded source"),
        el("p", r.a_text),
        el("h3", name(r.target) + " for one token"),
        el("p", r.b_text),
      );
    const swap = clear("swap");
    swap.hidden = !ref();
    if (ref())
      for (const [b, k] of [
        [false, selected],
        [true, ref()],
      ]) {
        const toggle = btn(name(k), () => {
          refTrial = b;
          offset = lag;
          stop();
          details();
        });
        toggle.setAttribute("aria-pressed", b === refTrial);
        swap.append(toggle);
      }
    const pre = r.prefix_text || "Start of completion";
    txt("prefix", (pre.length > 64 ? "…" : "") + pre.slice(-64));
    txt("nameA", "A   " + name(r.source));
    txt("nameB", "B   " + name(r.target) + " at #" + (r.at + 1) + " → " + name(r.source));
    for (const k of ["a", "b"]) {
      const box = clear(k === "a" ? "wordsA" : "wordsB");
      let group;
      for (const [j, f] of r.steps.entries()) {
        if (!f[k]) break;
        const raw = r.labels[f[k].id],
          space = /^ +(?=\S)/.exec(raw)?.[0] || "";
        if (!group || space || /^\s+$/.test(raw)) {
          group = el("span");
          box.append(space, group);
        }
        const b = btn(
          raw.slice(space.length).replaceAll("\n", "↵"),
          () => move(j),
          c.different[j] ? "diff" : j >= c.different.length ? "ended" : "",
        );
        b.title = "#" + (f.index + 1) + " · ID " + f[k].id;
        group.append(b);
      }
    }
    const track = clear("track");
    r.steps.forEach((f, j) => {
      const b = btn("", () => move(j), c.different[j] ? "diff" : j >= c.different.length ? "ended" : "");
      b.title = "+" + j + " · " + word(r, f.a) + " / " + word(r, f.b);
      b.setAttribute("aria-label", b.title);
      b.style.setProperty("--d", (c.tv[j] ?? 0) * 100 + "%");
      if (j === lag) b.classList.add("anchor");
      track.append(b);
    });
    move(offset);
  }
  const current = () => (refTrial ? order[cursor].other : trial);
  function move(j, pause = true) {
    if (pause) stop();
    const i = current(),
      r = study.trials[i],
      c = cache[i];
    offset = Math.max(0, Math.min(j, r.steps.length - 1));
    txt("clock", "#" + (r.at + offset + 1) + " · +" + offset);
    const d = r.steps[offset];
    const mismatch = d.a && d.b && d.a.id !== d.b.id;
    const next = c.different.indexOf(1, offset + 1);
    let gap = 0;
    for (let j = offset - 1; j > 0 && !c.different[j]; j--) gap++;
    const info = clear("splitNote");
    if (mismatch && gap > 0)
      info.textContent = "Split after " + gap + " matching token" + (gap === 1 ? "" : "s") + ".";
    else if (!mismatch && next > offset)
      info.append(btn("Same now · see the split at +" + next + " →", () => move(next), "link"));
    else if (!d.a || !d.b) info.textContent = "Unpaired after EOS.";
    else
      info.textContent =
        c.last < 0
          ? "The intervention kept the same token."
          : "Last observed difference at +" + c.last + ".";
    info.title =
      "Bar height shows total variation. Coral marks unequal IDs. The dot is the selected curve offset.";
    for (const k of ["A", "B"]) {
      const box = $("words" + k);
      const b = box.querySelectorAll("button")[offset];
      box.querySelector("[aria-current]")?.removeAttribute("aria-current");
      if (b) {
        b.setAttribute("aria-current", "step");
        if (
          b.offsetTop < box.scrollTop ||
          b.offsetTop + b.offsetHeight > box.scrollTop + box.clientHeight
        )
          box.scrollTop = b.offsetTop - box.clientHeight / 2;
      }
      const x = d[k.toLowerCase()];
      txt("prob" + k, x ? pct((k === "A" ? c.pa : c.pb)[offset]) : "Ended");
    }
    $("track").querySelector("[aria-current]")?.removeAttribute("aria-current");
    $("track").children[offset]?.setAttribute("aria-current", "step");
    $("prev").disabled = offset === 0;
    $("next").disabled = offset === r.steps.length - 1;
    $("play").disabled = r.steps.length < 2;
    $("clock").title = mismatch
      ? "Different token IDs"
      : d.a && d.b
        ? "Same token ID"
        : "Unpaired position";
  }
  function stop() {
    clearInterval(timer);
    timer = null;
    $("play").classList.remove("playing");
    $("play").setAttribute("aria-label", "Play");
  }
  $("play").onclick = () => {
    if (timer) return stop();
    const end = study.trials[current()].steps.length - 1;
    if (offset === end) move(0);
    $("play").classList.add("playing");
    $("play").setAttribute("aria-label", "Pause");
    timer = setInterval(() => {
      move(offset + 1, false);
      if (offset === end) stop();
    }, 710);
  };
  $("older").onclick = () => choose((cursor + order.length - 1) % order.length);
  $("newer").onclick = () => choose((cursor + 1) % order.length);
  $("prev").onclick = () => move(offset - 1);
  $("next").onclick = () => move(offset + 1);
  $("atlas").onclick = async () => {
    stop();
    const url = "#trial=" + current() + "&lag=" + offset;
    if (live) {
      window.open("/atlas" + url, "_blank", "noopener");
      return;
    }
    const tab = window.open("about:blank", "_blank");
    if (!tab) {
      note("Allow a new tab to explore the atlas.");
      return;
    }
    tab.opener = null;
    try {
      const bytes = Uint8Array.from(atob(config.atlas), (c) => c.charCodeAt(0));
      const html = await new Response(
        new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip")),
      ).text();
      const href = URL.createObjectURL(new Blob([html], { type: "text/html" }));
      tab.location.replace(href + url);
      setTimeout(() => URL.revokeObjectURL(href), 120000);
    } catch (e) {
      tab.close();
      note("Could not open this archive. " + e.message);
    }
  };
  $("expand").onclick = () => {
    stop();
    wmPulse.replay(
      study.trials[current()],
      offset,
      (_m, _s, _a, i) => move(i),
      live ? (p) => configure(p, "fork") : null,
    );
  };
  document.addEventListener("keydown", (e) => {
    if (
      wmPulse.active() ||
      $("dialog").open ||
      !points ||
      e.metaKey ||
      e.altKey ||
      e.ctrlKey ||
      ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)
    )
      return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      const dx = e.key === "ArrowLeft" ? -1 : 1;
      if (e.shiftKey || trial < 0)
        selectPoint(selected, Math.max(0, Math.min(plan.horizon - 1, lag + dx)), trial);
      else move(offset + dx);
    } else if (e.key === " " && trial >= 0 && e.target.tagName !== "BUTTON") $("play").click();
    else return;
    e.preventDefault();
  });
  function table() {
    for (const b of $("views").children) b.setAttribute("aria-pressed", b.dataset.breakdown === groupBy);
    $("table").hidden = $("order").hidden = !!groupBy;
    const sensitivityMode = groupBy === "sensitivity";
    $("nextPage").parentElement.hidden = sensitivityMode;
    $("breakdown").hidden = !groupBy || sensitivityMode || groupBy === "map";
    $("matrix").hidden = groupBy !== "map";
    $("sensitivity").hidden = !sensitivityMode;
    if (sensitivityMode) {
      showSensitivity();
      return;
    }
    if (groupBy === "map") {
      traceMap();
      return;
    }
    if (groupBy) {
      breakdown();
      return;
    }
    const box = clear("table"),
      n = order.length;
    txt("page", n ? page + 1 + " / " + Math.ceil(n / size) : "—");
    $("backPage").disabled = !page;
    $("nextPage").disabled = (page + 1) * size >= n;
    const q = point();
    txt(
      "population",
      n + " at +" + lag + "  ·  " + name(selected) + (ref() ? " vs " + name(ref()) : ""),
    );
    if (!n) return;
    const label = el("div", null, "line labels");
    for (const s of [
      "Trial",
      "Model",
      "Prompt",
      "Seed",
      "At +" + lag,
      "TV gap",
      "Mismatches by offset",
      "Last Δ",
      "",
    ])
      label.append(el("span", s));
    box.append(label);
    order.slice(page * size, page * size + size).forEach(({ i, other }, pos) => {
      const r = study.trials[i],
        c = cache[i],
        f = r.steps[lag];
      const row = btn(
        "",
        () => {
          choose(page * size + pos);
          if (innerWidth < 901) $("replay").scrollIntoView({ block: "start" });
        },
        "line",
      );
      row.setAttribute("aria-pressed", i === trial);
      row.title = r.prompt + (other == null ? "" : " · Reference trial " + other);
      const words = el("span", null, "choice");
      words.append(
        el("span", word(r, f.a)),
        el("small", c.different[lag] ? " → " : " = "),
        el("span", word(r, f.b)),
      );
      const raster = el("span", null, "raster");
      for (let l = 0; l < plan.horizon; l++) {
        const tick = el(
          "i",
          null,
          l >= c.different.length ? "absent" : c.different[l] ? "mismatch" : "",
        );
        if (l === lag) tick.classList.add("now");
        raster.append(tick);
      }
      row.append(
        el("span", i),
        el("span", tag(r.model)),
        el("span", "P" + (1 + plan.prompts.indexOf(r.prompt)) + " · " + r.prompt),
        el("span", r.seed),
        words,
        el("span", pct(c.tv[lag])),
        raster,
        el("span", c.last < 0 ? "—" : "+" + c.last),
        el("span", "›"),
      );
      box.append(row);
    });
  }
  $("backPage").onclick = () => {
    if (groupBy) groupPage--;
    else page--;
    table();
  };
  $("nextPage").onclick = () => {
    if (groupBy) groupPage++;
    else page++;
    table();
  };

  for (const tab of $("views").children)
    tab.onclick = () => {
      stop();
      groupBy = tab.dataset.breakdown;
      groupPage = 0;
      table();
    };
  // Align the same model, prompt, seed and position across targets.
  function traceMap() {
    const box = clear("matrix"),
      groups = new Map(),
      entries = [...lines.entries()];
    const cols = plan.horizon;
    for (const [target, s] of entries) {
      const q = s[0];
      q.indices.forEach((i, j) => {
        const key = cache[i].key;
        if (!groups.has(key)) groups.set(key, { cells: new Map(), score: 0, key, first: i });
        const row = groups.get(key);
        const other = q.reference_indices[j],
          a = cache[i].different,
          b = other == null ? null : cache[other].different;
        const n = b ? Math.min(a.length, b.length) : a.length;
        const values = a.slice(0, n).map((v, k) => (b ? v - b[k] : v));
        row.cells.set(target, { i, values, other });
        row.score += values.reduce((a, b) => a + Math.abs(b), 0);
      });
    }
    const rows = [...groups.values()].sort((a, b) => b.score - a.score || a.first - b.first);
    const per = Math.min(192, Math.max(12, Math.floor(12288 / cols)));
    groupPage = Math.max(0, Math.min(groupPage, Math.ceil(rows.length / per) - 1));
    const view = rows.slice(groupPage * per, (groupPage + 1) * per);
    $("backPage").disabled = groupPage === 0;
    $("nextPage").disabled = (groupPage + 1) * per >= rows.length;
    txt("page", rows.length ? groupPage + 1 + " / " + Math.ceil(rows.length / per) : "—");
    txt(
      "population",
      rows.length + " aligned rows · " + (ref() ? "vs " + name(ref()) : "token mismatches"),
    );
    if (!view.length) return;
    const caption = el("div", null, "matrixNote");
    const defaultNote =
      "Each row is the same model, prompt, seed and fork across plots. " +
      (ref()
        ? "Color means only the target differs. Charcoal means only " +
          name(ref()) +
          " differs. Gray means both outcomes agree."
        : "Color marks unequal IDs. Gray marks matching IDs.") +
      " White marks missing pairs. Select a cell to replay.";
    caption.textContent = defaultNote;
    const grid = el("div", null, "maps");
    box.append(caption, grid);
    const h = Math.max(4, Math.min(17, Math.floor(480 / view.length)));
    const w = Math.max(2, Math.min(20, Math.floor(480 / cols)));
    const panels = [];
    for (const [target, series] of entries) {
      const pane = el("div", null, "mapPane");
      const title = el("div", null, "flex");
      const titleName = el("b", name(target));
      titleName.style.color = color(target);
      title.append(titleName, el("span", "n = " + series[0].n, "push"));
      const area = el("div", null, "mapArea"),
        stripe = el("div", null, "mapStripe");
      const map = el("canvas");
      map.width = w * cols;
      map.height = h * view.length;
      map.style.height = Math.min(420, Math.max(20, view.length * 3)) + "px";
      map.setAttribute(
        "aria-label",
        name(target) + " token mismatch map. Select individual pairs in Contributing trials.",
      );
      const ctx = map.getContext("2d");
      view.forEach((row, j) => {
        const cell = row.cells.get(target);
        if (!cell) return;
        cell.values.forEach((v, k) => {
          ctx.fillStyle = v === 0 ? "#e5eaf3" : v > 0 ? color(target) : "#34394c";
          ctx.fillRect(k * w, j * h, w - (w >= 6 ? 1 : 0), h - (h > 3 ? 1 : 0));
        });
        if (cell.i === trial) {
          ctx.strokeStyle = "#121a32";
          ctx.lineWidth = 2;
          ctx.strokeRect(lag * w + 1, j * h + 1, Math.max(1, w - 2), h - 2);
        }
      });
      const axis = el("div", null, "flex");
      axis.append(el("span", "+0"));
      if (cols > 1) axis.append(el("span", "+" + (cols - 1), "push"));
      area.append(map, stripe);
      panels.push(stripe);
      pane.append(title, area, axis);
      grid.append(pane);
      const hit = (e) => {
        const rect = map.getBoundingClientRect();
        const k = Math.min(
          cols - 1,
          Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * cols)),
        );
        const j = Math.min(
          view.length - 1,
          Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * view.length)),
        );
        return { k, j, cell: view[j].cells.get(target) };
      };
      map.onpointermove = (e) => {
        const { k, j, cell } = hit(e);
        for (const line of panels) {
          line.style.top = (j / view.length) * 100 + "%";
          line.style.height = 100 / view.length + "%";
          line.style.display = "block";
        }
        if (cell?.values[k] == null) {
          caption.textContent = "No paired observation at this cell.";
          return;
        }
        const r = study.trials[cell.i],
          f = r.steps[k];
        caption.textContent =
          tag(r.model) +
          " · P" +
          (plan.prompts.indexOf(r.prompt) + 1) +
          " · Seed " +
          r.seed +
          " · Fork #" +
          (r.at + 1) +
          " · Trial " +
          cell.i +
          " · " +
          name(target) +
          "  +" +
          k +
          "    " +
          word(r, f.a) +
          " → " +
          word(r, f.b);
      };
      map.onpointerleave = () => {
        caption.textContent = defaultNote;
        for (const line of panels) line.style.display = "none";
      };
      map.onclick = (e) => {
        const { k, cell } = hit(e);
        if (cell?.values[k] == null) return;
        selectPoint(target, k, cell.i);
        $("replay").scrollIntoView({ block: "center" });
      };
    }
    box.append(
      el(
        "p",
        "Rows are sorted by the number of mismatches across algorithms, or by the number of discordant outcomes in paired comparisons. The maps always show token IDs, independent of the curve measurement.",
        "small",
      ),
    );
  }
  function sensitivity() {
    const filters = getFilters();
    return plan.targets.map((target) => {
      const indices = [],
        reappeared_indices = [];
      let flipped = 0,
        expected = 0,
        tv = 0,
        complete = 0,
        unresolved = 0,
        count = 0;
      let example = -1,
        resplit = 0,
        longest = 0;
      study.trials.forEach((r, i) => {
        if (r.target !== target || Object.entries(filters).some(([k, v]) => r[k] !== v)) return;
        indices.push(i);
        const c = cache[i],
          seq = c.different;
        flipped += seq[0];
        expected += c.flip;
        tv += c.tv[0];
        unresolved += seq[seq.length - 1];
        if (seq.length === plan.horizon) {
          complete++;
          count += seq.reduce((a, b) => a + b, 0);
        }
        let previous = -1,
          found = false;
        for (let j = 0; j < seq.length; j++) {
          if (!seq[j]) continue;
          const gap = j - previous - 1;
          if (previous >= 0 && gap) {
            found = true;
            if (gap > longest) {
              example = i;
              resplit = j;
              longest = gap;
            }
          }
          previous = j;
        }
        if (found) reappeared_indices.push(i);
      });
      const n = indices.length;
      return {
        target,
        n,
        flipped,
        flip_rate: n ? flipped / n : null,
        expected_flip: n ? expected / n : null,
        tv: n ? tv / n : null,
        reappeared: reappeared_indices.length,
        complete,
        unresolved,
        mean_differences: complete ? count / complete : null,
        indices,
        reappeared_indices,
        example,
        resplit,
        longest,
      };
    });
  }
  function openSensitivity(r, resplit) {
    groupBy = "";
    selected = r.target;
    $("metric").value = "different";
    $("reference").value = "";
    $("conditional").checked = $("complete").checked = false;
    lag = resplit ? r.resplit : 0;
    calculate(resplit ? r.example : undefined);
    $(resplit ? "replay" : "plotPanel").scrollIntoView({ block: "center" });
  }
  function showSensitivity() {
    const box = clear("sensitivity"),
      data = sensitivity();
    txt("population", "All switches · respects model, prompt, seed and position");
    const scroll = el("div", null, "wideTable");
    const table = el("table");
    const head = table.createTHead().insertRow();
    for (const k of [
      "One-step switch",
      "Trials",
      "Mean TV",
      "Expected flip",
      "Observed flip",
      "Split again",
      "End split",
      "Full pairs",
      "Mean changes",
    ])
      head.append(el("th", k));
    const body = table.createTBody();
    for (const r of data) {
      const row = body.insertRow();
      row.style.setProperty("--tone", color(r.target));
      const first = btn(name(r.target), () => openSensitivity(r, false), "link");
      first.disabled = !r.n;
      row.insertCell().append(first);
      row.insertCell().textContent = r.n;
      for (const k of ["tv", "expected_flip", "flip_rate"]) {
        const cell = row.insertCell();
        cell.textContent = pct(r[k]);
        if (r.n) {
          const bar = el("span", null, "dist");
          bar.style.setProperty("--length", 100 * r[k] + "%");
          cell.append(bar);
        }
      }
      const jump = btn(
        r.reappeared + (r.reappeared ? "  ↗" : ""),
        () => openSensitivity(r, true),
        "link",
      );
      jump.disabled = !r.reappeared;
      if (r.reappeared)
        jump.title = "Open trial " + r.example + " after " + r.longest + " matching tokens";
      row.insertCell().append(jump);
      row.insertCell().textContent = r.unresolved;
      row.insertCell().textContent = r.complete;
      row.insertCell().textContent = r.mean_differences == null ? "—" : r.mean_differences.toFixed(2);
    }
    scroll.append(table);
    box.append(scroll);
    const notes = el("div", null, "readout");
    const note = (title, body) => {
      const p = el("p");
      p.append(el("b", title + "  "), body);
      notes.append(p);
    };
    note(
      "How often should it flip?",
      "Mean total variation is a lower bound. Expected flip integrates over a fresh shared Gumbel draw at each recorded prefix. Observed flip counts what happened at +0.",
    );
    note(
      "Can a match be temporary?",
      "Split again counts trials that differ, match, then differ again. Select a count to replay the longest gap. End split counts mismatches on the last paired draw, including early stops.",
    );
    note(
      "How much text changed?",
      "Mean changes counts unequal positions per full pair, including +0. The other columns use all eligible forks before conditioning, window restrictions or reference matching.",
    );
    box.append(notes);
  }
  function sensitivityCSV() {
    const fields = [
      "target",
      "n",
      "flipped",
      "flip_rate",
      "expected_flip",
      "tv",
      "reappeared",
      "complete",
      "unresolved",
      "mean_differences",
      "indices",
      "reappeared_indices",
    ];
    const data = sensitivity().map((r) =>
      fields
        .map((k) => (Array.isArray(r[k]) ? '"' + JSON.stringify(r[k]) + '"' : (r[k] ?? "")))
        .join(","),
    );
    download("sensitivity.csv", [fields.join(","), ...data].join("\n"), "text/csv");
  }
  function breakdown() {
    const box = clear("breakdown"),
      all = plan[groupBy + "s"],
      per = 6;
    const strata = all.slice(per * groupPage, per * (groupPage + 1));
    $("backPage").disabled = groupPage === 0;
    $("nextPage").disabled = (groupPage + 1) * per >= all.length;
    txt("page", groupPage + 1 + " / " + Math.ceil(all.length / per));
    txt("population", "All " + groupBy + "s · " + name(selected) + " at +" + lag);
    const groups = strata.map((value, i) => {
      const filters = { ...getFilters(), [groupBy]: value };
      const series = seriesBy(filters);
      return { value, index: per * groupPage + i, series };
    });
    const extent = groups.reduce(
      (v, g) =>
        [...g.series.values()]
          .flat()
          .reduce(
            (v, q) =>
              Math.max(v, Math.abs(q.estimate ?? 0), Math.abs(q.low ?? 0), Math.abs(q.high ?? 0)),
            v,
          ),
      0.1,
    );
    const top = Math.min(1, Math.ceil(extent * 10 + 0.15) / 10),
      bottom = ref() ? -top : 0;
    for (const { value, index, series } of groups) {
      const group = el("section", null, "stratum"),
        focus = series.get(selected);
      const title = groupBy === "model" ? tag(value) : "P" + (index + 1) + " · " + value;
      const open = (t, l) => {
        $(groupBy).value = String(index);
        selected = t;
        lag = l;
        groupBy = "";
        calculate();
        $("filters").scrollIntoView({ block: "start" });
      };
      const button = btn(title, () => open(selected, lag), "stratumTitle");
      button.title = title;
      const mini = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      mini.setAttribute("viewBox", "0 0 330 122");
      const x = (i) => (plan.horizon === 1 ? 171 : 35 + (279 * i) / (plan.horizon - 1)),
        y = (v) => 100 - (87 * (v - bottom)) / (top - bottom);
      const text = (a, b, t) =>
        svg(mini, "text", { x: a, y: b, "font-size": 10, "text-anchor": "end", fill: "#6a7490" }, t);
      for (const v of ref() ? [top, 0, bottom] : [top, bottom]) {
        svg(mini, "line", {
          x1: 35,
          y1: y(v),
          x2: 314,
          y2: y(v),
          stroke: "#d9dfec",
          "stroke-dasharray": v ? "2 4" : "",
        });
        text(31, y(v) + 3, Math.round(v * 100) + (ref() ? "" : "%"));
      }
      text(41, 116, "+0");
      if (plan.horizon > 1) text(318, 116, "+" + (plan.horizon - 1));
      const trace = (s, key) => s.map((q) => x(q.lag) + "," + y(q[key])).join(" L");
      if ($("ci").checked)
        for (let j = 1; j < focus.length; j++) {
          const seg = focus.slice(j - 1, j + 1);
          if (seg.every((q) => q.low != null))
            svg(mini, "path", {
              d: "M" + trace(seg, "high") + " L" + trace(seg.reverse(), "low") + "Z",
              fill: color(selected),
              opacity: 0.13,
            });
        }
      svg(mini, "line", {
        x1: x(lag),
        x2: x(lag),
        y1: 8,
        y2: 102,
        stroke: "#8995b1",
        "stroke-dasharray": "2 3",
      });
      for (const [t, data] of series) {
        const segment = data.filter((q) => q.n > 0);
        if (!segment.length) continue;
        svg(mini, "path", {
          d: "M" + trace(segment, "estimate"),
          fill: "none",
          stroke: color(t),
          "stroke-width": t === selected ? 2.3 : 1.4,
          opacity: t === selected ? 1 : 0.63,
        });
        if (data[lag].n)
          svg(mini, "circle", {
            cx: x(lag),
            cy: y(data[lag].estimate),
            r: t === selected ? 4 : 2.6,
            fill: color(t),
            stroke: "white",
          });
      }
      mini.onclick = (e) => {
        const r = mini.getBoundingClientRect();
        const l = Math.max(
          0,
          Math.min(
            plan.horizon - 1,
            Math.round(((((e.clientX - r.left) * 330) / r.width - 35) * (plan.horizon - 1)) / 279),
          ),
        );
        const dist = (q) => Math.abs(y(q.estimate) - ((e.clientY - r.top) * 122) / r.height);
        const q = [...series.values()]
          .map((s) => s[l])
          .filter((v) => v.n)
          .sort((a, b) => dist(a) - dist(b))[0];
        if (q) open(q.target, l);
      };
      const q = focus[lag];
      const summary = el("div", null, "flex small");
      const rate = el("b", fmt(q.estimate));
      rate.style.color = color(selected);
      summary.append(
        rate,
        el(
          "span",
          q.low != null && $("ci").checked
            ? "CI " + fmt(q.low) + " – " + fmt(q.high)
            : $("ci").checked
              ? "CI unavailable"
              : "",
        ),
        el("span", "n = " + q.n, "push"),
      );
      group.append(button, mini, summary);
      box.append(group);
    }
  }
  let transfer = 0;
  $("agent").onclick = async () => {
    const ticket = ++transfer;
    const filters = getFilters();
    if (filters.prompt != null) {
      filters.prompt_index = plan.prompts.indexOf(filters.prompt);
      delete filters.prompt;
    }
    const query = {
      ...filters,
      target: selected,
      lag,
      metric: metric(),
      cluster: unit(),
      complete: $("complete").checked,
      conditional: $("conditional").checked,
    };
    if (ref()) query.reference = ref();
    const focus = trial >= 0 ? { trial: current(), lag: offset } : null;
    const requests = [
      ["point", query],
      ["influence", query],
      ["witness", { ...filters, target: selected, claim: "identical_distribution_absorbs", limit: 3 }],
    ];
    if (focus) {
      requests.push(["trial", focus], ["export", focus], ["atlas", focus]);
      if (!$("atlas").hidden) requests.push(["transport", { trial: focus.trial }]);
    }
    if (!$("atlas").hidden && metric() === "different" && !query.complete && !query.conditional)
      requests.push([
        "integrated",
        { ...filters, target: selected, reference: query.reference, lag, cluster: unit() },
      ]);
    if (
      metric() === "different" &&
      !Object.keys(filters).length &&
      !query.complete &&
      !query.conditional
    ) {
      const brief = { target: selected, lag };
      if (ref()) brief.reference = ref();
      requests.push(["brief", brief]);
    }
    const status = el("p", "Preparing an exact recording and pinned requests…");
    const buttons = el("div", null, "flex");
    dialog(
      "Hand off to an agent",
      el(
        "p",
        name(selected) +
          " at +" +
          lag +
          (focus ? " · Trial " + focus.trial + " at +" + offset : "") +
          " · " +
          requests.length +
          " requests",
      ),
      el(
        "pre",
        "wmtrace agent --study data.study.json.gz --output-dir evidence --jsonl < requests.jsonl",
      ),
      status,
      buttons,
      el(
        "p",
        "The recording includes prompts and candidate scores. The requests contain IDs and filters only. Keep the two files together. The claim check scans the selected panel before outcome conditioning.",
      ),
      el("h3", "Read-only MCP"),
      el(
        "pre",
        JSON.stringify(
          {
            mcpServers: {
              wmtrace: {
                command: "wmtrace",
                args: ["agent", "--mcp", "--study", "/absolute/path/data.study.json.gz"],
              },
            },
          },
          null,
          2,
        ),
      ),
    );
    try {
      const raw = await compressed();
      const fingerprint = Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", raw)), (x) =>
        x.toString(16).padStart(2, "0"),
      ).join("");
      if (ticket !== transfer) return;
      const body =
        requests
          .map(([tool, args], i) =>
            JSON.stringify({ id: i + 1, tool, arguments: { ...args, study_id: fingerprint } }),
          )
          .join("\n") + "\n";
      status.textContent =
        "SHA-256   " + fingerprint.slice(0, 18) + "…   ·   " + requests.map((r) => r[0]).join(" → ");
      buttons.append(
        btn("1   Recording", () => download("data.study.json.gz", raw, "application/gzip")),
        btn("2   Requests", () => download("requests.jsonl", body, "application/x-ndjson"), "solid"),
      );
    } catch (e) {
      status.textContent =
        "Could not prepare a pinned handoff. Open locally with a recent browser. " + e.message;
    }
  };
  $("methods").onclick = () =>
    dialog(
      "Reading a propagation study",
      el(
        "p",
        "Each fork starts from the same source prefix. One sampling decision uses the selected alternative. The next step restores the source on each path’s own history. Both paths reuse the Gumbel draw for each absolute step and token ID.",
      ),
      el("h3", "Three measurements"),
      el(
        "p",
        "Mismatch rate counts unequal token IDs at the selected offset. Distribution gap is mean total variation between the truncated sampling distributions. Mismatch here or later counts pairs with any observed difference from this offset through their paired window.",
      ),
      el(
        "p",
        "Offset +0 is the intervention. Each denominator includes only draws observed on both paths at that offset. EOS can change the composition of later points. A match can be followed by another split. The last observed mismatch is bounded by the window.",
      ),
      el("h3", "A point is a group of trials"),
      el(
        "p",
        "Select a curve or use Shift + ← / → to change offsets. The highlighted band is the active algorithm’s 95% pointwise percentile interval. Click a point to load its trials. By default, trials that split after the longest matching stretch at the chosen lag appear first. Sorting does not change the estimates. Play the selected pair, or open Time Machine for full candidate evidence.",
      ),
      el(
        "p",
        "Full windows holds the same pairs at every lag by keeping paths that both reach the end. This selects on survival after the switch. Only changed forks conditions on unequal IDs at +0. A comparison against a reference subtracts its value on the same model, prompt, seed and fork. With conditioning, both switches must change the first ID. This selects a different group for each contrast.",
      ),
      el("h3", "Uncertainty"),
      el(
        "p",
        "Each of 1,000 draws resamples complete seed blocks with prompts fixed, or complete prompt blocks with seeds fixed. The same block weights apply to every algorithm and lag. The bootstrap seed is 2026. Models are fixed. Intervals are pointwise and exploratory. Few blocks, shared templates and convenience samples limit generalization.",
      ),
      el(
        "p",
        "Missing bands indicate fewer than two contributing blocks, fewer than 900 nonempty resamples, or no spread in the central 95%. These estimates describe positional sensitivity in this design. They do not quantify semantic quality or the lifetime of a causal effect.",
      ),
    );
  $("plan").onclick = () =>
    dialog(
      "Study plan",
      el("p", "Fork positions in the plan are zero-based. The horizon includes the switched decision."),
      el("pre", JSON.stringify(plan, null, 2)),
      btn("Save plan", () => download("study.json", JSON.stringify(plan, null, 2))),
    );
  function download(name, data, mime = "application/json") {
    const link = el("a");
    link.download = name;
    link.href = URL.createObjectURL(new Blob([data], { type: mime }));
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 3000);
  }
  function csv() {
    const settings = [
      "metric",
      "cluster",
      "conditional",
      "complete",
      "reference",
      "model",
      "prompt",
      "seed",
      "at",
    ];
    const fields = [
      "target",
      "lag",
      "estimate",
      "low",
      "high",
      "n",
      "clusters",
      "status",
      "valid_reps",
      "indices",
      "reference_indices",
    ];
    const head = [...fields, "source", ...settings, "horizon", "bootstrap_seed", "reps"];
    const rows = [head.join(",")];
    const filters = getFilters();
    const opts = {
      ...filters,
      metric: metric(),
      cluster: unit(),
      conditional: +$("conditional").checked,
      complete: +$("complete").checked,
      reference: ref(),
      source: plan.source,
      horizon: plan.horizon,
      bootstrap_seed: 2026,
      reps: 1000,
    };
    if (filters.prompt) opts.prompt = plan.prompts.indexOf(filters.prompt);
    rows[0] = rows[0].replace(",prompt,", ",prompt_index,");
    for (const q of points) {
      const result = { ...opts, ...q };
      rows.push(
        head
          .map((k) =>
            Array.isArray(result[k]) ? '"' + JSON.stringify(result[k]) + '"' : (result[k] ?? ""),
          )
          .join(","),
      );
    }
    download("curves.csv", rows.join("\n"), "text/csv");
  }
  async function compressed() {
    if (!$("atlas").hidden) return Uint8Array.from(atob(embedded), (c) => c.charCodeAt(0));
    return new Uint8Array(
      await new Response(
        new Blob([JSON.stringify(study)]).stream().pipeThrough(new CompressionStream("gzip")),
      ).arrayBuffer(),
    );
  }
  async function portable() {
    const bytes = await compressed(),
      copy = template.cloneNode(true);
    const parts = [];
    for (let i = 0; i < bytes.length; i += 32766)
      parts.push(btoa(String.fromCharCode(...bytes.subarray(i, i + 32766))));
    copy.querySelector("#bank").textContent = parts.join("");
    copy.querySelector("#config").textContent = JSON.stringify({
      view: viewState(),
      atlas: $("atlas").hidden ? undefined : config.atlas,
    }).replaceAll("<", "\\u003c");
    download("propagation.html", "<!doctype html>\n" + copy.outerHTML, "text/html");
  }
  function figure() {
    const svgCopy = $("chart").cloneNode(true),
      w = $("chart").clientWidth,
      h = $("chart").clientHeight;
    const width = Math.max(850, w + 64),
      legendRows = Math.ceil(lines.size / 4);
    const outer = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    outer.setAttribute("width", width);
    outer.setAttribute("height", h + 158 + legendRows * 23);
    outer.setAttribute("font-family", "Arial, sans-serif");
    const text = (x, y, s, n = 13, fill = "#273550") =>
      svg(outer, "text", { x, y, "font-size": n, fill }, s);
    svg(outer, "rect", { width: "100%", height: "100%", fill: "#fff" });
    text(27, 30, $("metric").selectedOptions[0].textContent + (ref() ? " vs " + name(ref()) : ""), 20);
    text(
      27,
      54,
      plan.source +
        " → one token → " +
        plan.source +
        "   ·   " +
        ($("conditional").checked ? "Changed forks" : "All forks") +
        ($("complete").checked ? " · full windows" : "") +
        "   ·   " +
        ($("ci").checked
          ? "95% pointwise CI for " + name(selected) + " by " + unit()
          : "No interval shown"),
    );
    let i = 0;
    for (const t of lines.keys()) {
      text(
        27 + ((i % 4) * (width - 60)) / 4,
        82 + 23 * Math.floor(i / 4),
        "●  " + name(t),
        14,
        color(t),
      );
      i++;
    }
    svgCopy.setAttribute("x", (width - w) / 2);
    svgCopy.setAttribute("y", 74 + legendRows * 23);
    svgCopy.setAttribute("width", w);
    svgCopy.setAttribute("height", h);
    outer.append(svgCopy);
    text(width / 2, h + 98 + legendRows * 23, "Offset from intervention (tokens)").setAttribute(
      "text-anchor",
      "middle",
    );
    text(
      27,
      h + 126 + legendRows * 23,
      ["model", "prompt", "seed", "at"]
        .map((k) => $(k).selectedOptions[0].textContent.slice(0, 28))
        .join("   ·   "),
      12,
    );
    download("propagation.svg", new XMLSerializer().serializeToString(outer), "image/svg+xml");
  }
  $("export").onclick = () => {
    const buttons = [
      btn("Curves CSV", csv),
      btn("Sensitivity CSV", sensitivityCSV),
      btn("Figure SVG", figure),
      btn("Interactive HTML", portable),
      btn("Study JSON.gz", async () =>
        download("data.study.json.gz", await compressed(), "application/gzip"),
      ),
      btn("Plan JSON", () => download("study.json", JSON.stringify(plan, null, 2))),
    ];
    if (trial >= 0)
      buttons.push(
        btn("Selected fork JSON", () =>
          download("trial-" + current() + ".pulse.json", JSON.stringify(study.trials[current()])),
        ),
      );
    dialog(
      "Export study",
      el(
        "p",
        "CSV and SVG use the current filters. The interactive HTML and study file include every prompt, continuation, candidate logit and draw. Review them before sharing.",
      ),
      ...buttons,
    );
  };
  $("open").onclick = () => $("file").click();
  $("file").onchange = async () => {
    const file = $("file").files[0];
    $("file").value = "";
    if (!file) return;
    try {
      const s = await unpack(new Uint8Array(await file.arrayBuffer()));
      if (s.schema) mount(s, "Local recording");
      else configure(s);
    } catch (e) {
      note(e.message);
    }
  };

  function configure(p, from) {
    const cat = config.catalog;
    if (!live) {
      dialog(
        "Run with local models",
        el(
          "p",
          "Save this study plan and use it from a checkout with the two local checkpoints. You can also open another .study.json.gz here.",
        ),
        el(
          "pre",
          "wmtrace arena --live --study --open --snapshot ./smol-135m --model smol-360m=./smol-360m --plugin adaptive=examples/my_watermark.py:mark",
        ),
        btn("Save plan", () => download("study.json", JSON.stringify(p || plan, null, 2))),
      );
      return;
    }
    if (job) return note("Finish or discard the current batch first.");
    const ids = cat.algorithms.map((a) => a.id);
    const form = el("div", null, "form");
    if (
      p &&
      (!p.models?.every((id) => cat.models.includes(id)) ||
        !ids.includes(p.source) ||
        !p.targets?.every((id) => ids.includes(id)))
    ) {
      dialog(
        "Registration required",
        el("p", "Open this plan with the same model and algorithm IDs registered on the local server."),
        btn("Save plan", () => download("study.json", JSON.stringify(p, null, 2))),
      );
      return;
    }
    if (from)
      form.append(
        el(
          "p",
          "Starting from one fork. Add seeds, prompts, models or alternatives to expand it. Each run uses the registered models and algorithms." +
            (from === "time"
              ? " The source and sampler at the switch apply throughout the batch. Earlier Time Machine edits are not replayed."
              : ""),
        ),
      );
    const prompts = p?.prompts || plan.prompts.slice(0, 2);
    const multiline = prompts.some((v) => /[\r\n]/.test(v));
    function field(title, id, value, multi = false) {
      const label = el("label", title);
      const input = el(multi ? "textarea" : "input");
      input.id = id;
      input.value = value;
      label.append(input);
      return label;
    }
    function flags(title, id, items, active) {
      const box = el("fieldset");
      box.id = id;
      box.append(el("legend", title));
      for (const v of items) {
        const l = el("label"),
          c = el("input");
        c.value = v;
        c.type = "checkbox";
        c.checked = active.includes(v);
        l.append(c, id === "models" ? tag(v) : name(v));
        box.append(l);
      }
      return box;
    }
    const source = el("select");
    source.id = "source";
    for (const v of ids) source.add(new Option(name(v), v));
    source.value = p?.source || (ids.includes("plain") ? "plain" : ids[0]);
    const label = el("label", "Source");
    label.append(source);
    const algs = flags("For one token", "targets", ids, p?.targets || ids.slice(0, 4));
    const update = () => {
      for (const c of algs.querySelectorAll("input")) {
        c.disabled = c.value === source.value;
        if (c.disabled) c.checked = false;
      }
    };
    source.onchange = update;
    update();
    const sampling = p?.sampling || plan.sampling;
    const grid = el("div", null, "formGrid");
    const axes = el("div", null, "formGrid");
    axes.append(
      label,
      field("Fork positions · from 1", "positions", p ? p.positions.map((i) => i + 1).join(", ") : "4"),
      field("Window · incl. switch", "horizon", p?.horizon || 16),
    );
    grid.append(
      field("Temperature", "temp", sampling.temperature),
      field("Top-k", "topk", sampling.top_k),
      field("Top-p", "topp", sampling.top_p),
    );
    const design = el("div", null, "small");
    design.id = "design";
    const run = btn(
      "Run study",
      () => {
        try {
          const v = readForm();
          if (!valid(v)) return;
          const todo = [];
          for (const m of v.models)
            for (const prompt of v.prompts)
              for (const seed of v.seeds)
                todo.push({ ...v, models: [m], prompts: [prompt], seeds: [seed] });
          job = {
            todo,
            next: 0,
            data: { schema: "wmtrace.study/1", plan: v, trials: [], skipped: [] },
            paused: false,
            running: false,
          };
          $("dialog").close();
          execute();
        } catch (e) {
          design.textContent = e.message;
        }
      },
      "solid",
    );
    run.id = "run";
    form.append(
      flags("Models", "models", cat.models, p?.models || [cat.models[0]]),
      axes,
      algs,
      field(
        multiline ? "Prompts · JSON array for multiline text" : "Prompts · one per line",
        "prompts",
        multiline ? JSON.stringify(prompts, null, 2) : prompts.join("\n"),
        true,
      ),
      field("Shared seeds", "seeds", (p?.seeds || [11, 42, 2026]).join(", ")),
      grid,
      design,
      run,
      btn("Use current plan", () => configure(plan), "link"),
    );
    dialog("New propagation study", form);
    function numbers(id) {
      return $(id)
        .value.trim()
        .split(/[,\s]+/)
        .filter(Boolean)
        .map(Number);
    }
    function readForm() {
      const checked = (id) => Array.from($(id).querySelectorAll("input:checked"), (c) => c.value);
      return {
        models: checked("models"),
        targets: checked("targets"),
        source: source.value,
        seeds: numbers("seeds"),
        prompts: multiline
          ? JSON.parse($("prompts").value)
          : $("prompts")
              .value.split("\n")
              .filter((v) => v.trim()),
        positions: numbers("positions").map((i) => i - 1),
        horizon: +$("horizon").value,
        sampling: { temperature: +$("temp").value, top_k: +$("topk").value, top_p: +$("topp").value },
      };
    }
    function valid(v) {
      let n = 1;
      function reject(t) {
        design.textContent = t;
        run.disabled = true;
        return false;
      }
      if (!Array.isArray(v.prompts) || !v.prompts.every((x) => typeof x === "string" && x.trim()))
        return reject("Check prompt text.");
      for (const k of ["models", "targets", "seeds", "prompts", "positions"]) {
        if (!v[k].length || new Set(v[k]).size !== v[k].length)
          return reject("Choose distinct, nonempty " + k + ".");
        n *= v[k].length;
      }
      if (
        !v.source ||
        ![...v.positions, ...v.seeds].every((x) => Number.isSafeInteger(x) && x >= 0) ||
        v.prompts.some((s) => s.length > 2048)
      )
        return reject("Check positions, seeds, source and prompt lengths.");
      if (
        !Number.isInteger(v.horizon) ||
        v.horizon < 1 ||
        v.horizon > 128 ||
        v.positions.length > 8 ||
        v.targets.length > 8 ||
        Math.max(...v.positions) + v.horizon > 384 ||
        v.horizon * v.positions.length * v.targets.length > 1024 ||
        n * v.horizon * v.sampling.top_k > 600000
      )
        return reject("Reduce the plan or use wmtrace study with checkpoints for larger runs.");
      if (!(
        v.sampling.temperature >= 0.1 &&
        v.sampling.temperature <= 3 &&
        v.sampling.top_p > 0 &&
        v.sampling.top_p <= 1 &&
        Number.isInteger(v.sampling.top_k) &&
        v.sampling.top_k >= 1 &&
        v.sampling.top_k <= 64
      ))
        return reject("Use T 0.1–3, k 1–64 and p in (0,1].");
      design.textContent =
        n +
        " planned forks · up to " +
        n * v.horizon +
        " positions. The first cell loads the model on CPU.";
      run.disabled = false;
      return true;
    }
    form.oninput = () => {
      update();
      try {
        valid(readForm());
      } catch (e) {
        design.textContent = "Check the prompt JSON.";
        run.disabled = true;
      }
    };
    valid(readForm());
  }
  $("new").onclick = () => configure();
  async function execute() {
    const batch = job;
    if (!batch || batch.running) return;
    const { todo, data } = batch;
    batch.running = true;
    batch.paused = false;
    $("progress").hidden = false;
    $("discard").hidden = true;
    $("new").disabled = true;
    $("open").disabled = true;
    txt("pause", "Pause");
    $("pause").disabled = false;
    $("jobBar").max = todo.length;
    try {
      while (batch.next < todo.length && !batch.paused) {
        const p = todo[batch.next];
        txt("jobLabel", "Running " + tag(p.models[0]) + " · Seed " + p.seeds[0]);
        txt("jobCount", batch.next + " / " + todo.length + " cells");
        txt("jobNote", "The previous study stays available until the batch is complete.");
        $("jobBar").value = batch.next;
        const res = await fetch("/api", {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Wmtrace": config.auth },
          body: JSON.stringify({ action: "study-cell", plan: p }),
        });
        const result = await res.json();
        if (!res.ok) throw Error(result.error || "Generation failed.");
        data.trials.push(...result.trials);
        data.skipped.push(...result.skipped);
        batch.next++;
      }
      if (batch.next === todo.length) {
        mount(data, "Local study");
        job = null;
        $("progress").hidden = true;
        $("open").disabled = false;
        note("Study complete · " + data.trials.length + " forks");
        return;
      }
      txt("jobNote", "Completed cells stay in this tab.");
    } catch (e) {
      txt("jobNote", e.message);
    }
    batch.running = false;
    batch.paused = true;
    $("pause").disabled = false;
    txt("pause", "Resume");
    $("discard").hidden = false;
    txt("jobLabel", "Study paused");
    txt("jobCount", batch.next + " / " + todo.length + " cells");
    $("jobBar").value = batch.next;
  }
  $("pause").onclick = () => {
    if (job.running) {
      job.paused = true;
      $("pause").disabled = true;
      txt("pause", "Pausing…");
    } else execute();
  };
  $("discard").onclick = () => {
    if (!job?.running) {
      job = null;
      $("progress").hidden = true;
      $("new").disabled = false;
      $("open").disabled = false;
    }
  };
  unpack(embedded)
    .then((data) => {
      mount(data, live ? "Recorded study" : "Offline study", config.view);
      $("atlas").hidden = !config.atlas;
      if (live && /^#fork-[0-9a-f-]{36}$/.test(location.hash)) {
        const port = new BroadcastChannel(location.hash.slice(1));
        history.replaceState(null, "", location.pathname);
        const timeout = setTimeout(() => {
          port.close();
          note("Reopen Batch study from the original fork to import its settings.");
        }, 10000);
        port.onmessage = (e) => {
          clearTimeout(timeout);
          port.close();
          configure(e.data.plan, e.data.time ? "time" : "fork");
        };
        port.postMessage("ready");
      }
    })
    .catch((e) => txt("loading", e.message));
})();
