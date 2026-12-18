(() => {
  "use strict";
  const packet = JSON.parse(document.getElementById("pulse-data").textContent);
  let standalone = packet.recording;
  const catalog = packet.catalog;
  const host = document.createElement("div"),
    root = host.attachShadow({ mode: "open" });
  root.append(document.getElementById("pulse-template").content.cloneNode(true));
  const $ = (id) => root.getElementById(id);
  const txt = (id, t) => ($(id).textContent = t);
  const elem = (tag, s, c) => {
    const n = document.createElement(tag);
    if (s != null) n.textContent = s;
    if (c) n.className = c;
    return n;
  };
  const button = (s, click) => {
    const b = elem("button", s);
    b.onclick = click;
    return b;
  };
  const alias = new Map(
    Object.entries({
      kgw: "KGW",
      plain: "Unmarked",
      gamma: "Gamma",
      sweet: "SWEET",
      dipmark: "DiPmark",
      delta: "Delta-Reweight",
      synthid: "SynthID-Text",
      unigram: "Unigram",
      adaptive: "Adaptive",
    }),
  );
  const name = (v) => alias.get(v) || v;
  const token = (s) => s.replaceAll("\n", "↵").replaceAll("\t", "⇥").replace(/^ /, "·");
  const show = (s) => s.trim() || token(s);
  const percent = (p) => (p == null ? "—" : (100 * p).toFixed(1) + "%");
  const fix = (x) => (x == null ? "—" : x.toFixed(3));
  const select = (id, items, value) => {
    const s = $(id);
    s.replaceChildren(...items.map(([key, t]) => new Option(t, key)));
    s.value = value;
    if (s.selectedIndex < 0) s.selectedIndex = 0;
    s.disabled = items.length < 2;
    return s.value;
  };
  const lastPair = new WeakMap();
  const banks = new Map(),
    history = new WeakMap();
  let panel,
    ctx,
    model,
    source,
    target,
    anchor,
    horizon,
    trace,
    rows = [],
    offset = 0,
    timer,
    selection = 0,
    scanning = false,
    bank,
    records,
    forks,
    scrollLock,
    metric = "tv";
  const live = () => !!(ctx?.auth && ctx.parent);
  const isTime = () => !!ctx.time;
  const base = () => ctx.time || ctx.arena || standalone;
  const current = () => ctx.arena?.models.find((m) => m.id === model);
  const path = () =>
    isTime()
      ? ctx.time.steps.map((s) => s.id)
      : current()?.paths.find((p) => p.algorithm === source).ids;
  const timeSource = (i) =>
    ctx.time.steps[Math.min(i, ctx.time.steps.length - 1)].policy.bias ? "kgw" : "plain";
  const key = (at = anchor) => [model, source, target, horizon, at].join("/");
  function stop() {
    clearInterval(timer);
    timer = null;
    $("pPlay").classList.remove("pause");
    $("pPlay").setAttribute("aria-label", "Play");
  }
  function cancel() {
    stop();
    scanning = false;
    selection++;
  }
  function close() {
    cancel();
    panel.close();
    panel.remove();
    document.documentElement.style.overflow = scrollLock;
    lastPair.set(base(), { model, source, target, horizon });
    if (ctx.sync) ctx.sync(model, source, anchor, offset);
  }
  async function demoBank() {
    if (!ctx.demo || !packet.banks) return;
    const selectedSource = source,
      selectedTarget = target;
    const id = model + "-" + source,
      b64 = packet.banks[id];
    if (!b64 || !window.DecompressionStream) return;
    if (!banks.has(id)) {
      const zipped = Uint8Array.from(atob(b64), (s) => s.charCodeAt(0));
      banks.set(
        id,
        new Response(new Blob([zipped]).stream().pipeThrough(new DecompressionStream("gzip"))).json(),
      );
    }
    const b = await banks.get(id);
    if (!Object.hasOwn(b.starts, selectedTarget) || horizon > b.horizon) return;
    if (live()) {
      // A changed local plugin must never be silently replaced by the demo.
      const saved = b.algorithms.filter((a) => [selectedSource, selectedTarget].includes(a.id));
      if (saved.some((a) => !catalog.algorithms.some((d) => JSON.stringify(d) === JSON.stringify(a))))
        return;
    }
    return b;
  }
  function recorded(at) {
    if (!bank || !bank.starts[target]?.[at]) return;
    const { info, seed, coupling, key_mode, prompt, prompt_ids, base: a, sampling, labels } = bank;
    const first = bank.starts[target][at];
    const tail = first.id === a[at].id ? a.slice(at + 1) : bank.tails[at + "." + first.id];
    const b = [first, ...tail],
      steps = [];
    const prefix_ids = a.slice(0, at).map((z) => z.id),
      used = new Set(prefix_ids);
    for (let j = 0; j < horizon && (a[at + j] || b[j]); j++) {
      const f = { index: at + j, sampling, a: a[at + j] || null, b: b[j] || null };
      if (isTime()) f.time_policy = ctx.time.steps[f.index].policy;
      for (const d of [f.a, f.b]) if (d) for (const row of d.rows) used.add(row[0]);
      steps.push(f);
    }
    const suffix = (k) => steps.map((f) => (f[k] ? labels[f[k].id] : "")).join("");
    return {
      schema: "wmtrace.pulse/1",
      parent_schema: base().schema,
      model,
      info,
      seed,
      coupling,
      key_mode,
      prompt,
      prompt_ids,
      ...(isTime() ? { gamma: ctx.time.gamma } : {}),
      source,
      target,
      at,
      horizon,
      steps,
      prefix_ids,
      labels: Object.fromEntries([...used].map((i) => [i, labels[i]])),
      noise_sha256: bank.noise.slice(at, at + steps.length),
      algorithms: [source, target].map((id) => bank.algorithms.find((a) => a.id === id)),
      prefix_text: prefix_ids.map((i) => labels[i]).join(""),
      a_text: suffix("a"),
      b_text: suffix("b"),
    };
  }
  async function infer(at) {
    const response = await fetch("/api", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Wmtrace": ctx.auth },
      body: JSON.stringify({ action: "pulse", parent: ctx.parent, model, source, target, at, horizon }),
    });
    const result = await response.json();
    if (!response.ok) throw Error(result.error || "Generation failed");
    return result;
  }
  function draw(d, s) {
    if (!d) return null;
    const z = d.rows[0][2] / s.temperature;
    const items = d.rows.map(([id, raw, m, g]) => ({
      id,
      raw,
      m,
      g,
      score: m / s.temperature + g,
      w: Math.exp(m / s.temperature - z),
    }));
    let total = items.reduce((r, x) => r + x.w, 0),
      sum = 0,
      n = items.length;
    if (s.top_p < 1)
      for (let j = 0; j < items.length; j++) {
        sum += items[j].w / total;
        if (sum >= s.top_p) {
          n = j + 1;
          break;
        }
      }
    const active = items.slice(0, n);
    total = active.reduce((r, x) => r + x.w, 0);
    const probs = new Map(active.map((x) => [x.id, x.w / total]));
    const winner = active.reduce((a, b) =>
      a.score > b.score || (a.score === b.score && a.id < b.id) ? a : b,
    );
    if (winner.id !== d.id) throw Error("This decision did not replay at browser precision.");
    return { ...d, items, probs, p: probs.get(d.id), g: winner.g };
  }
  function measure(frame) {
    const a = draw(frame.a, frame.sampling),
      b = draw(frame.b, frame.sampling);
    if (!a || !b) return { a, b, tv: null, change: null, flip: null };
    const ids = [...new Set([...a.probs.keys(), ...b.probs.keys()])];
    const p = (i) => a.probs.get(i) || 0,
      q = (i) => b.probs.get(i) || 0;
    const tv = Math.min(1, ids.reduce((sum, i) => sum + Math.abs(p(i) - q(i)), 0) / 2);
    let agree = 0;
    if (tv > 0)
      for (const i of ids)
        if (p(i) && q(i))
          agree += 1 / ids.reduce((sum, j) => sum + Math.max(p(j) / p(i), q(j) / q(i)), 0);
    return { a, b, tv, change: a.id !== b.id, flip: tv ? Math.max(0, 1 - agree) : 0 };
  }

  function controls() {
    const options = ctx.arena?.models || [{ id: model, info: base().info }];
    select(
      "pModel",
      options.map((m) => [m.id, (m.info.model || m.id).split("/").pop()]),
      model,
    );
    const info = current()?.info || base().info;
    txt("pSeed", "Seed " + base().seed + "  ·  Shared Gumbels");
    $("pModel").title = info.model || model;
    $("pBack").hidden = !!standalone && !ctx.study;
    txt("pBack", ctx.study ? ctx.label || "‹ Study" : isTime() ? "‹ Time Machine" : "‹ Arena");
    $("pRerun").hidden = !live();
    $("pStudy").hidden = !(live() || ctx.batch);
    $("pGuide").classList.toggle("push", $("pStudy").hidden);
    $("pStudy").onclick = () => {
      if (!trace) return;
      const t = trace;
      const plan = {
        models: [t.model],
        prompts: [t.prompt],
        seeds: [t.seed],
        positions: [t.at],
        horizon: t.horizon,
        source: t.source,
        targets: [t.target],
        sampling: t.steps[0].sampling,
      };
      if (ctx.batch) {
        const edit = ctx.batch;
        close();
        edit(plan);
        return;
      }
      // Only a random channel ID travels in the URL. The prompt stays in memory.
      const key = "fork-" + crypto.randomUUID();
      const port = new BroadcastChannel(key);
      const timeout = setTimeout(() => port.close(), 60000);
      const time = isTime();
      port.onmessage = (e) => {
        if (e.data !== "ready") return;
        port.postMessage({ plan, time });
        clearTimeout(timeout);
        port.close();
      };
      window.open("/study#" + key, "_blank", "noopener");
    };
    if (isTime()) source = timeSource(anchor);
    const sources = ctx.arena?.algorithms.map((v) => v.id) || [source];
    const targets = standalone
      ? [target]
      : [
          ...new Set([
            ...(catalog?.algorithms || []).map((v) => v.id),
            ...(ctx.arena?.algorithms || []).map((v) => v.id),
            ...(isTime() ? ["plain", "kgw", "gamma", "unigram", "adaptive"] : []),
          ]),
        ];
    const optionsForSource = sources.filter(
      (a) =>
        a === source ||
        live() ||
        !ctx.demo ||
        !packet.banks?.[model + "-kgw"] ||
        packet.banks?.[model + "-" + a],
    );
    select(
      "pSource",
      optionsForSource.map((a) => [a, name(a)]),
      source,
    );
    const bundled = !live() && ctx.demo && packet.banks?.[model + "-" + source];
    const choices = targets.filter(
      (a) =>
        a !== source &&
        (!bundled || source !== "plain" || a === "kgw") &&
        (standalone || !live() || catalog.algorithms.some((v) => v.id === a)),
    );
    target = select(
      "pTarget",
      choices.map((a) => [a, name(a)]),
      target,
    );
    const labels = current()?.labels || base().labels;
    if (!standalone) anchor = Math.min(anchor, path().length - 1);
    const positions = standalone ? [[anchor, standalone.steps[0].a.id]] : path().map((v, i) => [i, v]);
    select(
      "pAt",
      positions.map(([i, id]) => [i, "#" + (i + 1) + "   " + show(labels[id])]),
      anchor,
    );
    const horizons = standalone ? [horizon] : live() ? [1, 8, 16, 32, 64, 96, 128] : [1, 8, 16, 32];
    horizon = +select(
      "pWindow",
      horizons.map((v) => [v, v + " token" + (v === 1 ? "" : "s")]),
      horizon,
    );
    const after = isTime() ? timeSource(anchor + 1) : standalone?.steps[1]?.a?.algorithm || source;
    txt("pRestore", horizon > 1 ? "↳ " + name(after) + " at #" + (anchor + 2) : "One decision");
    if (!standalone && !target) throw Error("Register a second algorithm to run this fork.");
    if (!history.has(base())) history.set(base(), new Map());
    records = history.get(base());
  }
  function loading(msg) {
    $("pLoading").hidden = false;
    txt("pLoading", msg);
    $("pResult").hidden = true;
    $("pMicro").hidden = true;
    $("pExport").disabled = true;
    $("pStudy").disabled = true;
  }
  function showError(err) {
    loading(err.message);
    if (ctx.demo && !standalone && packet.banks?.["smol-135m-kgw"]) {
      $("pLoading").append(
        button("Open recorded fork", () => {
          model = "smol-135m";
          source = "kgw";
          target = "plain";
          anchor = 11;
          horizon = 32;
          run();
        }),
      );
    }
  }
  async function run(lag = 0, force = false) {
    cancel();
    const request = selection;
    $("pRerun").disabled = true;
    txt("pOrigin", "");
    $("pMapBox").hidden = true;
    loading("Opening paired decisions…");
    try {
      trace = null;
      controls();
      const loaded = standalone ? null : await demoBank();
      if (request !== selection) return;
      bank = loaded;
      prepareMap();
      let r = standalone || (!force && (records.get(key()) || recorded(anchor)));
      let origin = standalone
        ? "Portable replay"
        : records.has(key())
          ? "Session replay"
          : "Recorded fork";
      if (!r) {
        if (!live())
          throw Error(
            ctx.parent && packet.banks?.["smol-135m-kgw"]
              ? "This fork needs a local model. The offline demo includes KGW switches at #1–48, up to 32 tokens."
              : "To generate new forks, open your saved JSON with wmtrace arena FILE --live or wmtrace debug FILE --live.",
          );
        if (!catalog.models.includes(model))
          throw Error("Register this model when launching wmtrace arena --live.");
        loading("Generating from #" + (anchor + 1) + " on the local CPU…");
        r = await infer(anchor);
        if (request !== selection) return;
        remember(anchor, r);
        origin = "Local model";
      }
      trace = r;
      rows = r.steps.map(measure);
      if (!standalone) {
        const ids = path();
        if (
          r.at !== anchor ||
          r.model !== model ||
          r.target !== target ||
          r.source !== source ||
          r.seed !== base().seed ||
          r.prefix_ids.some((t, i) => ids[i] !== t) ||
          r.steps.some((f, i) => ids[i + anchor] != null && ids[i + anchor] !== f.a?.id)
        )
          throw Error("Reference path mismatch. Run a new comparison.");
      }
      txt("pOrigin", origin + "  ·  " + rows.length + " steps");
      $("pResult").hidden = false;
      $("pLoading").hidden = true;
      $("pMicro").hidden = false;
      $("pExport").disabled = false;
      $("pStudy").disabled = false;
      render(lag);
    } catch (e) {
      if (request === selection) showError(e);
    } finally {
      if (request === selection) $("pRerun").disabled = false;
    }
  }
  function remember(at, r) {
    records.set(key(at), r);
    if (records.size > 512) records.delete(records.keys().next().value);
  }
  function open(o) {
    ctx = o;
    standalone = o.study || packet.recording;
    ({ model, source, target, at: anchor } = o);
    const previous = lastPair.get(base());
    if (previous?.model === model && previous.source === source) target = previous.target;
    horizon = o.horizon || previous?.horizon || 32;
    panel = document.createElement("dialog");
    panel.id = "pulseWorkspace";
    panel.setAttribute("aria-label", "One-step fork");
    panel.style.cssText =
      "padding:0;margin:0;border:0;width:100%;height:100%;max-width:none;max-height:none;border-radius:0;background:#fdfdfe;overscroll-behavior:contain";
    panel.append(host);
    document.body.append(panel);
    if (!standalone) $("pBack").hidden = false;
    scrollLock = document.documentElement.style.overflow;
    document.documentElement.style.overflow = "hidden";
    panel.oncancel = (e) => {
      e.preventDefault();
      if (!standalone || ctx.study) close();
    };
    panel.showModal();
    panel.focus({ preventScroll: true });
    run(o.lag || 0);
  }
  $("pBack").onclick = close;
  $("pRerun").onclick = () => run(0, true);
  $("pModel").onchange = (e) => {
    model = e.target.value;
    run();
  };
  $("pSource").onchange = (e) => {
    const old = source;
    source = e.target.value;
    if (target === source) target = old;
    run();
  };
  $("pTarget").onchange = (e) => {
    target = e.target.value;
    run();
  };
  $("pAt").onchange = (e) => {
    anchor = +e.target.value;
    run();
  };
  $("pWindow").onchange = (e) => {
    horizon = +e.target.value;
    run();
  };
  function word(d) {
    return d ? show(trace.labels[d.id]) : "Ended";
  }
  function prose(k, id) {
    const box = $(id);
    box.replaceChildren();
    let group;
    for (const [i, d] of rows.entries()) {
      if (!d[k]) break;
      const raw = trace.labels[d[k].id],
        space = /^ +(?=\S)/.exec(raw)?.[0] || "";
      if (!group || space || /^\s+$/.test(raw)) {
        group = elem("span");
        box.append(space, group);
      }
      const b = button(raw.slice(space.length).replaceAll("\n", "↵"), () => jump(i));
      b.title = "#" + (anchor + i + 1) + " · " + d[k].id + " · " + percent(d[k].p);
      b.className = d.change == null ? "ended" : d.change ? "diff" : "";
      group.append(b);
    }
  }
  function render(lag) {
    const pre = trace.prefix_text ?? trace.prefix_ids.map((t) => trace.labels[t]).join("");
    txt("pPrefix", (pre.length > 105 ? "…" + pre.slice(-105) : pre) || "Start of completion");
    $("pPrefix").title = pre;
    const varying = trace.steps.some(
      (f) => f.time_policy && f.time_policy.bias !== trace.steps[0].time_policy.bias,
    );
    txt("pNameA", varying ? "Recorded schedule" : name(source) + " throughout");
    txt(
      "pNameB",
      name(target) +
        " at #" +
        (anchor + 1) +
        (rows[1]?.b ? "  →  " + (varying ? "Recorded schedule" : name(source)) : ""),
    );
    for (const side of ["A", "B"]) {
      const k = side.toLowerCase(),
        decisions = rows.map((r) => r[k]).filter(Boolean);
      txt(
        "pEnd" + side,
        trace.info.eos_ids.includes(decisions.at(-1).id) ? "EOS at #" + (anchor + decisions.length) : "",
      );
      prose(k, "pText" + side);
    }
    const paired = rows.filter((r) => r.change !== null).length;
    const flips = rows.map((r, i) => (r.change ? i : -1)).filter((i) => i >= 0);
    const last = flips.at(-1);
    txt("pEnding", flips.length + "/" + paired + " paired tokens differ");
    const m = $("pSummary");
    m.replaceChildren();
    let event;
    if (!flips.length) {
      m.append(
        elem("b", "Same first token. "),
        paired > 1
          ? "The restored algorithm sees the same history on both paths."
          : "No change in the sampled ID.",
      );
    } else {
      let gap = 0;
      for (let j = 1; j < flips.length; j++) {
        const n = flips[j] - flips[j - 1] - 1;
        if (n > gap) {
          gap = n;
          event = flips[j];
        }
      }
      m.append(
        elem(
          "b",
          paired === 1
            ? "The switch changed the first token. "
            : flips.length - 1 + " of " + (paired - 1) + " later tokens differ. ",
        ),
      );
      if (event)
        m.append(
          "After " +
            gap +
            " matching token" +
            (gap === 1 ? "" : "s") +
            ", the paths split again at #" +
            (anchor + event + 1) +
            ". ",
        );
      m.append("Last difference at +" + last + (last === paired - 1 ? " (paired window ends)." : "."));
      if (!event && last > 0) event = last;
    }
    $("pEvent").hidden = !event;
    if (event) {
      txt("pEvent", "Jump to #" + (anchor + event + 1) + " →");
      $("pEvent").onclick = () => jump(event);
    }
    $("pSeek").max = rows.length - 1;
    $("pPlay").disabled = rows.length <= 1;
    $("pSkip").disabled = !flips.some((x) => x > 0);
    offset = Math.min(lag, rows.length - 1);
    curve();
    jump(offset);
    prepareMap();
  }

  function curve() {
    const svg = $("pCurve");
    if (!rows.length || !svg.clientWidth) return;
    const w = svg.clientWidth,
      h = 146,
      n = rows.length,
      dx = w / n,
      cy = 63;
    svg.setAttribute("viewBox", "0 0 " + w + " " + h);
    svg.replaceChildren();
    function make(tag, attrs) {
      const shape = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [k, v] of Object.entries(attrs)) shape.setAttribute(k, v);
      svg.append(shape);
      return shape;
    }
    const x = (i) => dx * (i + 0.5),
      y = (i, sign) => cy + sign * rows[i][metric] * 47;
    for (const v of [-1, 0, 1])
      make("line", {
        x1: 0,
        y1: cy + 47 * v,
        x2: w,
        y2: cy + 47 * v,
        stroke: v ? "#cfd7e9" : "#bcc8e0",
        "stroke-dasharray": v ? "2 5" : "none",
      });
    const pairs = rows.filter((r) => r.tv != null);
    for (const sign of [-1, 1]) {
      const ink = sign < 0 ? "#516fb9" : "#ca6349";
      let path = "M" + x(0) + " " + y(0, sign);
      for (let i = 1; i < pairs.length; i++) {
        const mid = dx * i;
        path +=
          " C " +
          mid +
          " " +
          y(i - 1, sign) +
          " " +
          mid +
          " " +
          y(i, sign) +
          " " +
          x(i) +
          " " +
          y(i, sign);
      }
      make("path", { d: path + " V" + cy + " H" + x(0) + " Z", fill: ink, opacity: 0.13 });
      make("path", { d: path, stroke: ink, fill: "none", "stroke-width": 1.65 });
      pairs.forEach((r, i) => {
        if (dx > 7)
          make("circle", {
            cx: x(i),
            cy: y(i, sign),
            r: r.change ? 2.9 : 1.9,
            fill: r.change ? ink : "#f5f7fb",
            stroke: ink,
            "stroke-width": 1.1,
          });
      });
    }
    const every = Math.max(1, Math.ceil(42 / dx));
    rows.forEach((r, i) => {
      const width = Math.min(38, Math.max(0.7, dx * 0.82));
      make("rect", {
        x: x(i) - width / 2,
        y: 118,
        width,
        height: 6,
        rx: Math.min(2, width / 3),
        fill: r.change === null ? "none" : r.change ? "#d77559" : "#bdc9e0",
      });
      if (i % every === 0 || (i === n - 1 && (n - 1) % every >= every * 0.8)) {
        make("text", {
          x: Math.max(12, Math.min(w - 14, x(i))),
          y: 142,
          "text-anchor": "middle",
          fill: "#63718c",
          "font-size": 11,
        }).textContent = "+" + i;
      }
    });
    make("line", {
      id: "pCursor",
      x1: 0,
      y1: 3,
      x2: 0,
      y2: 128,
      stroke: "#253554",
      "stroke-width": 1.25,
    });
    for (const k of [1, -1])
      make("circle", {
        id: "pDot" + k,
        r: 5.4,
        stroke: "white",
        fill: k < 0 ? "#405dab" : "#bd523a",
        "stroke-width": 2,
      });
    cursor();
  }
  function cursor() {
    if (!$("pCursor")) return;
    const x = ($("pCurve").clientWidth * (offset + 0.5)) / rows.length;
    $("pCursor").setAttribute("transform", "translate(" + x + " 0)");
    for (const k of [-1, 1]) {
      const d = $("pDot" + k);
      d.setAttribute("cx", x);
      d.setAttribute("cy", 63 + k * 47 * rows[offset][metric]);
      d.style.display = rows[offset].tv == null ? "none" : "";
    }
  }
  function jump(i, pause = true) {
    if (!rows.length) return;
    if (pause) stop();
    offset = Math.max(0, Math.min(i, rows.length - 1));
    const d = rows[offset];
    txt("pTime", "#" + (anchor + offset + 1) + "  /  +" + offset);
    txt("pWordA", word(d.a));
    txt("pWordB", word(d.b));
    txt("pDivider", d.change === false ? "=" : "→");
    txt("pTV", (metric === "tv" ? "TV  " : "P(≠)  ") + percent(d[metric]));
    $("pPrev").disabled = !offset;
    $("pNext").disabled = offset === rows.length - 1;
    $("pSeek").value = offset;
    for (const id of ["pTextA", "pTextB"]) {
      const box = $(id);
      box.querySelector("[aria-current]")?.removeAttribute("aria-current");
      const b = box.querySelectorAll("button")[offset];
      if (b) {
        b.setAttribute("aria-current", "step");
        if (
          b.offsetTop < box.scrollTop ||
          b.offsetTop + b.offsetHeight > box.scrollTop + box.clientHeight
        )
          box.scrollTop = b.offsetTop - box.clientHeight / 2;
      }
    }
    cursor();
    inspect();
    readCell(anchor, offset);
  }
  $("pMetric").onchange = (e) => {
    metric = e.target.value;
    curve();
    jump(offset);
  };
  $("pSeek").oninput = (e) => jump(+e.target.value);
  // Range thumbs have browser-dependent widths. Map pointer events to the
  // exact plotted columns and keep native range behavior for the keyboard.
  function scrub(event) {
    const box = event.currentTarget.getBoundingClientRect();
    jump(Math.floor(((event.clientX - box.left) * rows.length) / box.width));
  }
  $("pSeek").onpointerdown = (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    scrub(e);
  };
  $("pSeek").onpointermove = (e) => {
    if (e.currentTarget.hasPointerCapture(e.pointerId)) scrub(e);
    const rect = e.target.getBoundingClientRect(),
      x = e.clientX - rect.left;
    const i = Math.min(rows.length - 1, Math.max(0, Math.floor((x * rows.length) / rect.width))),
      d = rows[i];
    const tip = $("pHover");
    txt(
      "pHover",
      "+" +
        i +
        "   " +
        word(d.a) +
        " / " +
        word(d.b) +
        (metric === "tv" ? "   TV " : "   P(≠) ") +
        percent(d[metric]),
    );
    tip.hidden = false;
    tip.style.left = Math.max(0, Math.min(rect.width - tip.offsetWidth, x + 8)) + "px";
  };
  $("pSeek").onpointerleave = () => ($("pHover").hidden = true);
  $("pPrev").onclick = () => jump(offset - 1);
  $("pNext").onclick = () => jump(offset + 1);
  $("pSkip").onclick = () => {
    for (let j = 1; j <= rows.length; j++) {
      const i = (offset + j) % rows.length;
      if (rows[i].change) {
        jump(i);
        return;
      }
    }
  };
  $("pPlay").onclick = () => {
    if (timer) return stop();
    if (offset === rows.length - 1) jump(0);
    $("pPlay").classList.add("pause");
    $("pPlay").setAttribute("aria-label", "Pause");
    timer = setInterval(() => {
      jump(offset + 1, false);
      if (offset === rows.length - 1) stop();
    }, 720);
  };
  host.addEventListener("keydown", (e) => {
    if (
      $("pModal").open ||
      $("pResult").hidden ||
      e.ctrlKey ||
      e.metaKey ||
      e.altKey ||
      ["SELECT", "INPUT"].includes(root.activeElement?.tagName)
    )
      return;
    if (e.key === "ArrowLeft") jump(offset - 1);
    else if (e.key === "ArrowRight") jump(offset + 1);
    else if (e.key === " " && (!root.activeElement || root.activeElement.closest(".transport,.prose")))
      $("pPlay").click();
    else if (e.key === "n") $("pSkip").click();
    else return;
    e.preventDefault();
  });
  function table(all = false) {
    const { a, b } = rows[offset],
      t = elem("table");
    const header = t.createTHead().insertRow();
    const titles = all
      ? [
          "Token",
          "ID",
          "A · p",
          "B · p",
          "Gumbel",
          "Raw A",
          "Raw B",
          "Marked A",
          "Marked B",
          "A · score",
          "B · score",
        ]
      : ["Candidate", "A · p", "B · p", "Gumbel"];
    for (const title of titles) header.append(elem("th", title));
    const body = t.createTBody();
    const pa = (i) => a?.probs.get(i),
      pb = (i) => b?.probs.get(i);
    const priority = (i) => +(i === a?.id || i === b?.id) * 2 + Math.max(pa(i) || 0, pb(i) || 0);
    const ids = [...new Set([...(a?.items || []), ...(b?.items || [])].map((r) => r.id))].sort(
      (i, j) => priority(j) - priority(i),
    );
    for (const i of ids.slice(0, all ? ids.length : 5)) {
      const x = a?.items.find((r) => r.id === i),
        y = b?.items.find((r) => r.id === i);
      const r = body.insertRow();
      r.insertCell().textContent = token(trace.labels[i]);
      if (all) r.insertCell().textContent = i;
      for (const [k, z, p] of [
        ["orig", a, pa(i)],
        ["forked", b, pb(i)],
      ]) {
        const cell = r.insertCell();
        cell.textContent = (i === z?.id ? "◆ " : "") + percent(p);
        cell.className = k;
        if (p) cell.style.setProperty("--share", 100 * p + "%");
      }
      r.insertCell().textContent = fix((x || y).g);
      if (all)
        for (const v of [
          x?.raw,
          y?.raw,
          x?.m,
          y?.m,
          pa(i) == null ? null : x.score,
          pb(i) == null ? null : y.score,
        ])
          r.insertCell().textContent = fix(v);
    }
    return t;
  }
  function inspect() {
    const d = rows[offset];
    txt("pHeadline", "Token #" + (anchor + offset + 1));
    const i = anchor + offset;
    $("pShift").hidden = !!standalone || !offset || i >= path().length || (!live() && !forks?.[i]);
    $("pShift").onclick = () => {
      anchor = i;
      run();
      panel.scrollTo({ top: 0 });
    };
    $("pShift").title = "Move the intervention to #" + (i + 1) + " on A";
    const policy = [d.a, d.b].map((v) => (v ? name(v.algorithm) : "Ended"));
    txt(
      "pStat",
      policy.join(" / ") +
        "   ·   " +
        (offset ? "After the switch" : "Intervention") +
        "   ·   P(different) " +
        percent(d.flip),
    );
    $("pCandidates").replaceChildren(table());
  }
  $("pInspect").onclick = () => {
    const s = trace.steps[offset].sampling;
    modal(
      "Decision at #" + (anchor + offset + 1),
      elem(
        "p",
        "Temperature " +
          s.temperature +
          " · top-k " +
          s.top_k +
          " · top-p " +
          s.top_p +
          ". Scores add the shared Gumbel to the temperature-scaled, watermarked logit. A dash marks an unavailable or excluded value.",
      ),
      table(true),
      elem("p", "Gumbel field SHA-256  " + trace.noise_sha256[offset]),
    );
  };

  function prepareMap() {
    $("pMapBox").hidden = !!standalone;
    $("pScan").disabled = $("pResult").hidden;
    if (standalone) return;
    forks = path().map((_, i) => {
      const cached = records.get(key(i));
      if (cached) return cached.steps.map((f) => (f.a && f.b ? Number(f.a.id !== f.b.id) : null));
      const first = bank?.starts[target]?.[i];
      if (!first) return null;
      const a = bank.base;
      const tail = first.id === a[i].id ? a.slice(i + 1) : bank.tails[i + "." + first.id];
      return [first, ...tail]
        .slice(0, horizon)
        .map((b, j) => (a[i + j] ? Number(b.id !== a[i + j].id) : null));
    });
    $("pMapBox").hidden = !live() && !forks.some(Boolean);
    const done = forks.filter(Boolean).length;
    const canScan = (i) =>
      !isTime() ||
      (timeSource(i) === source && !ctx.time.steps.slice(i, i + horizon).some((s) => s.forced));
    const remaining = forks.reduce((n, v, i) => n + (!v && canScan(i) ? 1 : 0), 0);
    $("pScan").hidden = !live() || (!remaining && !scanning);
    txt(
      "pScan",
      scanning
        ? "Stop scan"
        : remaining === forks.length
          ? "Scan all tokens"
          : "Scan " + remaining + " more",
    );
    txt(
      "pMapInfo",
      done +
        " of " +
        forks.length +
        " forks  ·  " +
        name(source) +
        " → " +
        name(target) +
        " once  ·  Blank cells have no pair",
    );
    map();
    readCell(anchor, offset);
  }
  function map() {
    const canvas = $("pMap");
    if (!forks || !canvas.clientWidth) return;
    const w = canvas.clientWidth,
      h = canvas.clientHeight,
      scale = window.devicePixelRatio || 1;
    canvas.width = w * scale;
    canvas.height = h * scale;
    const c = canvas.getContext("2d");
    c.scale(scale, scale);
    const dx = (w - 42) / forks.length,
      dy = (h - 25) / horizon;
    c.font = "11px monospace";
    c.fillStyle = "#66718c";
    for (let j = 0; j < horizon; j += Math.ceil(22 / dy))
      c.fillText("+" + j, 0, Math.max(10, dy * (j + 0.5) + 4));
    c.textAlign = "center";
    for (let i = 0; i < forks.length; i++) {
      const x = 34 + i * dx;
      if (i % Math.ceil(43 / dx) === 0) {
        c.fillStyle = "#66718c";
        c.fillText("#" + (i + 1), x + dx / 2, h - 4);
      }
      c.fillStyle = "#f5f6fa";
      c.fillRect(x, 0, dx - 0.35, h - 25);
      forks[i]?.forEach((v, j) => {
        if (v === null) return;
        c.fillStyle = v ? "#d97960" : "#c9d3e9";
        c.fillRect(x, j * dy, Math.max(0.55, dx - Math.min(1, dx * 0.14)), Math.max(0.6, dy - 0.65));
      });
    }
    c.lineWidth = 1.7;
    c.strokeStyle = "#222e50";
    c.strokeRect(34 + anchor * dx - 0.5, 1, Math.max(dx, 1.5), h - 26);
  }
  function readCell(i, j) {
    if (!forks || standalone) return;
    const val = forks[i]?.[j];
    const original = path(),
      labels = current()?.labels || base().labels;
    if (i < 0 || i >= original.length) return;
    const paired = forks.filter((v) => v?.[j] != null);
    txt(
      "pRead",
      "#" +
        (i + 1) +
        " " +
        token(labels[original[i]]) +
        "  ·  +" +
        j +
        "  " +
        (val == null ? "No pair" : val ? "Different" : "Same") +
        "   ·   " +
        paired.filter((v) => v[j]).length +
        "/" +
        paired.length +
        " forks differ at this offset",
    );
  }
  function cell(e) {
    const r = $("pMap").getBoundingClientRect();
    return [
      Math.min(
        forks.length - 1,
        Math.max(0, Math.floor(((e.clientX - r.left - 34) * forks.length) / (r.width - 42))),
      ),
      Math.max(0, Math.min(horizon - 1, Math.floor(((e.clientY - r.top) * horizon) / (r.height - 25)))),
    ];
  }
  $("pMap").onpointermove = (e) => readCell(...cell(e));
  $("pMap").onpointerleave = () => readCell(anchor, offset);
  $("pMap").onclick = (e) => {
    const [i, j] = cell(e);
    if (forks[i]?.[j] == null && !live()) return;
    if (i === anchor && !$("pResult").hidden) {
      jump(j);
      return;
    }
    anchor = i;
    run(j);
  };
  $("pScan").onclick = async () => {
    if (scanning) {
      cancel();
      prepareMap();
      return;
    }
    stop();
    scanning = true;
    const request = selection;
    prepareMap();
    try {
      for (let i = 0; i < forks.length; i++) {
        if (
          forks[i] ||
          (isTime() &&
            (timeSource(i) !== source || ctx.time.steps.slice(i, i + horizon).some((s) => s.forced)))
        )
          continue;
        const r = await infer(i);
        if (request !== selection) return;
        remember(i, r);
        prepareMap();
      }
    } catch (e) {
      if (request === selection) modal("Scan paused", elem("p", e.message));
    } finally {
      if (request === selection) {
        scanning = false;
        prepareMap();
      }
    }
  };
  new ResizeObserver(() => {
    if (panel?.open) {
      curve();
      map();
    }
  }).observe($("pCurve"));
  function modal(title, ...nodes) {
    stop();
    txt("pTitle", title);
    $("pBody").replaceChildren(...nodes);
    if (!$("pModal").open) $("pModal").showModal();
  }
  $("pClose").onclick = () => $("pModal").close();
  $("pGuide").onclick = () =>
    modal(
      "How to read a fork",
      elem(
        "p",
        "A follows the recorded algorithm. B uses the substitute for exactly one draw, then returns to the original schedule on its own prefix. Both paths use the same prompt, sampler and Gumbel value for each absolute position and token ID.",
      ),
      elem(
        "p",
        "The curves mirror one quantity on a 0–100% scale. Choose distribution gap for the total variation distance between the two truncated sampling distributions, or P(different token) for their shared-draw disagreement probability. Colored ticks below compare the sampled token IDs. A match can hide a distribution shift.",
      ),
      elem(
        "p",
        "P(different) is the probability of choosing different IDs under a fresh shared Gumbel field, conditional on these two prefixes. It is distinct from the observed outcome.",
      ),
      elem(
        "p",
        "Each map column switches at a different token. Select a cell to replay that fork at the corresponding offset. Columns reuse one seed and are dependent. The last observed difference is bounded by the paired window and does not estimate a causal lifetime or semantic quality.",
      ),
      elem(
        "p",
        "Click a word or scrub the curve. Use ← and → to step, N for the next change, and Esc to return. Display positions start at #1. JSON and CSV indices start at 0. Exports include prompt and candidate data.",
      ),
    );
  $("pPrompt").onclick = () =>
    modal(
      "Prompt and context",
      elem("p", base().prompt),
      elem("h3", "Generated prefix"),
      elem("p", trace?.prefix_text || (anchor ? "See the parent recording." : "Start of completion")),
      ...(trace?.a_text && trace?.b_text
        ? [
            elem("h3", "A · Decoded continuation"),
            elem("p", trace.a_text),
            elem("h3", "B · Decoded continuation"),
            elem("p", trace.b_text),
          ]
        : []),
      elem("p", "Seed " + base().seed + " · " + model),
    );
  function download(name, content, mime) {
    const a = elem("a");
    a.download = name;
    a.href = URL.createObjectURL(new Blob([content], { type: mime }));
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }
  function csv() {
    const out = [
      "model,source,target,index,lag,algorithm_a,algorithm_b,id_a,id_b,different,tv,switch_probability,p_a,p_b,gumbel_a,gumbel_b,noise_sha256",
    ];
    rows.forEach(({ a, b, change, tv, flip }, i) =>
      out.push(
        [
          model,
          source,
          target,
          anchor + i,
          i,
          a?.algorithm,
          b?.algorithm,
          a?.id,
          b?.id,
          change == null ? null : +change,
          tv,
          flip,
          a?.p,
          b?.p,
          a?.g,
          b?.g,
          trace.noise_sha256[i],
        ].join(","),
      ),
    );
    download("fork.csv", out.join("\n"), "text/csv");
  }
  function portable() {
    const csp = document.querySelector("meta[http-equiv]").cloneNode();
    csp.content = csp.content.replace("connect-src 'self'", "connect-src 'none'");
    const data = document.getElementById("pulse-data").cloneNode();
    data.textContent = JSON.stringify({ recording: trace }).replaceAll("<", "\\u003c");
    const html =
      '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">' +
      csp.outerHTML +
      "<title>One-step fork · wmtrace</title></head><body>" +
      document.getElementById("pulse-template").outerHTML +
      data.outerHTML +
      document.getElementById("pulse-script").outerHTML +
      "</body></html>";
    download("fork.html", html, "text/html");
  }
  $("pExport").onclick = () => {
    const choices = [
      button("Interactive HTML", portable),
      button("Recording JSON", () =>
        download("fork.pulse.json", JSON.stringify(trace), "application/json"),
      ),
      button("Steps CSV", csv),
    ];
    if (forks)
      choices.push(
        button("Fork map CSV", () => {
          const lines = ["model,source,target,at,lag,different"];
          forks.forEach((col, i) =>
            col?.forEach((v, j) => {
              if (v != null) lines.push([model, source, target, i, j, v].join(","));
            }),
          );
          download("fork-map.csv", lines.join("\n"), "text/csv");
        }),
      );
    modal(
      "Export this fork",
      elem(
        "p",
        "HTML and JSON include the prompt, shared prefix, candidate logits and draws for this fork. The map CSV contains only paired observations. Indices begin at zero.",
      ),
      ...choices,
    );
  };
  window.wmPulse = {
    open,
    active: () => !!panel?.open,
    measure,
    replay(study, lag = 0, sync, batch, label) {
      open({
        study,
        lag,
        sync,
        batch,
        label,
        model: study.model,
        source: study.source,
        target: study.target,
        at: study.at,
        horizon: study.horizon,
      });
    },
  };
  if (standalone)
    open({
      model: standalone.model,
      source: standalone.source,
      target: standalone.target,
      at: standalone.at,
      horizon: standalone.horizon,
      lag: packet.lag || 0,
    });
})();
