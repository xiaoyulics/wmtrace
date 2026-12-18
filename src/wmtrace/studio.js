"use strict";
const $ = (id) => document.getElementById(id),
  txt = (id, x) => ($(id).textContent = x);
const payload = JSON.parse($("payload").textContent);
let zh = payload.lang === "zh",
  live = !!payload.auth;
$("openArena").hidden = !live;
$("study").hidden = !live;
const T = (a, b) => (zh ? b : a),
  pct = (v, d = 1) => (100 * v).toFixed(d) + "%",
  num = (n) => String(n).padStart(2, "0");
const profiles = {
  off: ["Watermark off", "关闭水印"],
  pulse: ["One step off", "仅关一步"],
  strong: ["Stronger bias · δ 3.6", "增强 · δ 3.6"],
  cold: ["Cooler · T 0.35", "降温 · T 0.35"],
  force: ["Force alternate", "强制换词"],
  custom: ["Custom", "自定义"],
};
const title = (k) => profiles[k][Number(zh)];
const el = (tag, v, cls) => {
  const b = document.createElement(tag);
  if (v != null) b.textContent = v;
  if (cls) b.className = cls;
  return b;
};
const btn = (v, fn) => {
  const b = el("button", v);
  b.onclick = fn;
  return b;
};
const clr = (id) => {
  const h = $(id);
  h.replaceChildren();
  return h;
};
const param = [
  ["bias", "Bias δ", "水印偏置 δ", 0, 8, 0.05],
  ["temperature", "Temperature", "温度 T", 0.1, 3, 0.05],
  ["top_k", "Top-k", "Top-k", 1, 64, 1],
  ["top_p", "Top-p", "Top-p", 0.01, 1, 0.01],
];
let tape,
  session,
  report,
  at = 0,
  mode = "off",
  B,
  once = false,
  force = null,
  states,
  labels,
  branch = null,
  outcome,
  timer,
  busy = false,
  showAll = false,
  stack = [],
  noticeTimer,
  trackVersion = 0;
const label = (id) => labels[id] ?? "<" + id + ">",
  token = (id) => label(id).replace(/^ /, "·").replaceAll("\n", "↵").replaceAll("\t", "⇥");
const gap = (u, v) => Math.abs(u - v) < 1e-10;
function race(rows, p) {
  const sorted = rows
    .map(([id, x, g, r]) => ({ id, g, r, s: (x + g * p.bias) / p.temperature }))
    .sort((a, b) => b.s - a.s || a.id - b.id)
    .slice(0, p.top_k);
  const top = sorted[0].s;
  let z = 0;
  for (const c of sorted) {
    c.w = Math.exp(c.s - top);
    z += c.w;
  }
  if (p.top_p < 1) {
    let total = 0;
    for (let i = 0; i < sorted.length; i++) {
      total += sorted[i].w / z;
      if (total >= p.top_p) {
        sorted.length = i + 1;
        break;
      }
    }
    z = 0;
    for (const c of sorted) z += c.w;
  }
  let winner,
    entropy = 0,
    mass = 0,
    best = -Infinity;
  const probs = new Map();
  for (const c of sorted) {
    const v = c.w / z;
    probs.set(c.id, v);
    mass += c.g * v;
    if (v) entropy -= v * Math.log2(v);
    if (c.s + c.r > best || (c.s + c.r === best && c.id < winner)) {
      winner = c.id;
      best = c.s + c.r;
    }
  }
  return { winner, entropy, mass, probs };
}
function switchProb(a, b) {
  let eq = 0;
  const ids = new Set([...a.keys(), ...b.keys()]);
  for (const [id, x] of a) {
    const y = b.get(id);
    if (!x || !y) continue;
    let scale = 0;
    for (const j of ids) scale += Math.max((a.get(j) || 0) / x, (b.get(j) || 0) / y);
    eq += 1 / scale;
  }
  return Math.max(0, Math.min(1, 1 - eq));
}
function entry(s, id, r) {
  return [id, s.rows.find((v) => v[0] === id)[2], r.probs.get(id) || 0, r.mass, r.entropy];
}
function summary(s) {
  return entry(s, s.id, race(s.rows, s.policy));
}
function load(data, idx = 0) {
  stop();
  tape = data.tape;
  session = data.id;
  report = data.report;
  labels = { ...tape.labels, ...tape.atlas?.labels };
  states = tape.steps.map((s) => {
    const a = race(s.rows, s.policy),
      b = race(s.rows, { ...s.policy, bias: 0 });
    return {
      a,
      b,
      local: s.id !== b.winner,
      p: s.forced ? null : switchProb(a.probs, b.probs),
      ev: entry(s, s.id, a),
    };
  });
  at = Math.min(idx, states.length - 1);
  mode = "off";
  branch = null;
  showAll = false;
  $("scrub").max = states.length - 1;
  $("horizon").value = "32";
  $("env").classList.toggle("live", live);
  $("prompt").hidden = true;
  $("promptbtn").setAttribute("aria-expanded", "false");
  $("back").hidden = !stack.length;
  $("prompt").textContent = tape.prompt;
  $("sentence").scrollTop = 0;
  init();
}
function offId(s) {
  return (
    [...s.rows]
      .filter((r) => r[0] !== s.id)
      .sort(
        (a, b) => b[1] + b[2] * s.policy.bias - (a[1] + a[2] * s.policy.bias) || a[0] - b[0],
      )[0]?.[0] ?? s.id
  );
}
function settings(s, m) {
  const p = { ...s.policy };
  if (m === "off" || m === "pulse") p.bias = 0;
  if (m === "strong") p.bias = 3.6;
  if (m === "cold") p.temperature = 0.35;
  return { p, one: m === "pulse" || m === "force", f: m === "force" ? offId(s) : null };
}
function apply(m) {
  mode = m;
  branch = null;
  if (m !== "custom") {
    const x = settings(tape.steps[at], m);
    B = x.p;
    once = x.one;
    force = x.f;
  }
  $("once").checked = once;
  for (const [k] of param) {
    $(k).value = B[k];
    txt(k + "Val", k === "top_k" ? B[k] : B[k].toFixed(2));
  }
  txt("presetName", title(mode));
  for (const [k] of param) {
    const slider = $(k);
    slider.style.setProperty(
      "--amount",
      (100 * (+slider.value - slider.min)) / (slider.max - slider.min) + "%",
    );
  }
  for (const b of $("presets").children) b.setAttribute("aria-pressed", b.dataset.mode === mode);
  refresh();
}
function init() {
  configureEcho();
  document.documentElement.lang = zh ? "zh-CN" : "en";
  document.querySelectorAll("[data-i]").forEach((e) => (e.textContent = e.dataset.i.split("|")[+zh]));
  txt("lang", zh ? "English" : "Chinese");
  txt("env", live ? T("Local CPU", "本地模型") : T("Offline", "离线回放"));
  txt("model", String(tape.info.model).split("/").pop());
  txt(
    "runmeta",
    "HF lefthash  ·  γ " +
      tape.gamma +
      "  ·  seed " +
      tape.seed +
      "  ·  " +
      tape.steps.length +
      " tokens",
  );
  txt("back", T("← Back", "← 返回父轨迹"));
  const checks = states.filter(
    (x, i) => !tape.steps[i].forced && x.a.winner !== tape.steps[i].id,
  ).length;
  txt(
    "check",
    checks
      ? T("Replay mismatch", "回放不一致")
      : T("✓ Replayed ", "✓ 回放 ") +
          (states.length - report.forced) +
          "/" +
          (states.length - report.forced) +
          (report.forced ? T(" · forced ", " · 强制 ") + report.forced : ""),
  );
  txt(
    "foot",
    T(
      "Shared Gumbel draws · Exploratory paired sample · No authorship inference",
      "共用 Gumbel 随机数 · 单条配对轨迹仅供探索，不用于作者身份判定",
    ),
  );
  const opts = clr("order");
  [
    T("Selected first", "选中优先"),
    T("Model logit", "原始分数"),
    T("Probability A", "概率 A"),
    T("Probability B", "概率 B"),
  ].forEach((v, i) => opts.add(new Option(v, i)));
  const box = clr("presets");
  for (const m of Object.keys(profiles).slice(0, -1)) {
    const b = btn(title(m), () => {
      stop();
      apply(m);
    });
    b.dataset.mode = m;
    box.append(b);
  }
  const inputs = clr("sliders");
  for (const [k, en, cn, min, max, inc] of param) {
    const row = el("div", null, "slider"),
      lb = el("label", T(en, cn)),
      output = el("output"),
      input = el("input");
    output.id = k + "Val";
    lb.htmlFor = k;
    lb.append(output);
    input.id = k;
    input.type = "range";
    input.min = min;
    input.max = k === "top_k" ? tape.capacity : max;
    input.step = inc;
    input.oninput = () => {
      stop();
      B[k] = Number(input.value);
      force = null;
      apply("custom");
    };
    row.append(lb, input);
    inputs.append(row);
  }
  for (const option of $("horizon").options) {
    const n = option.value.split(" ")[0];
    option.value = n;
    option.textContent = n + " tokens";
    option.disabled = !live && n > (tape.atlas?.horizon ?? 32);
  }
  if (payload.pair && session === "root") {
    box.append(btn(T("Return to saved comparison", "已存对照"), restorePair));
  }
  const sent = clr("sentence");
  let word;
  tape.steps.forEach((s, i) => {
    const piece = label(s.id),
      newline = /^\n+$/.test(piece);
    const space = /^ +(?=\S)/.exec(piece)?.[0] || "";
    if (!word || space || newline) {
      if (space) sent.append(space);
      word = el("span", null, "word");
      sent.append(word);
    }
    const b = btn(piece.slice(space.length), () => jump(i));
    b.title = "#" + (i + 1) + " · id " + s.id + " · " + token(s.id);
    b.setAttribute("aria-label", b.title);
    if (newline) b.dataset.newline = "true";
    word.append(b);
    if (newline) {
      for (let j = 0; j < piece.length; j++) sent.append(el("br"));
      word = null;
    }
  });
  jump(at, false);
}
function jump(i, pause = true) {
  if (pause) stop();
  at = Math.min(states.length - 1, Math.max(0, i));
  trackVersion++;
  if (mode === "custom" && force != null) mode = "off";
  $("scrub").value = at;
  $("prev").disabled = !at;
  $("next").disabled = at === states.length - 1;
  txt("clock", num(at + 1) + " / " + states.length);
  txt("forkLabel", "Switch algorithm at #" + (at + 1));
  paintText();
  timeline();
  echo();
  apply(mode);
}
function paintText() {
  const box = $("sentence"),
    items = box.querySelectorAll("button");
  for (let i = 0; i < items.length; i++) {
    if (i === at) items[i].setAttribute("aria-current", "step");
    else items[i].removeAttribute("aria-current");
    items[i].className = [
      i === at ? "selected" : i > at ? "after" : "",
      states[i].local && !tape.steps[i].forced ? "changed" : "",
      $("color").checked && states[i].ev[1] ? "green" : "",
    ].join(" ");
  }
  const b = items[at],
    y = b.getBoundingClientRect().top - box.getBoundingClientRect().top;
  if (y < 0 || y + 30 > box.clientHeight) box.scrollTop += y - box.clientHeight / 2;
  const s = tape.steps[at];
  txt(
    "read",
    "ID " +
      s.id +
      "  ·  " +
      (s.forced
        ? T("forced", "强制选取")
        : states[at].ev[1]
          ? T("green", "绿名单")
          : T("unmarked set", "非绿名单")) +
      "  ·  δ " +
      s.policy.bias +
      "   T " +
      s.policy.temperature +
      "  k " +
      s.policy.top_k +
      "  p " +
      s.policy.top_p,
  );
}
function timeline() {
  const svg = clr("timeline"),
    w = svg.clientWidth,
    n = states.length,
    dx = w / n;
  svg.setAttribute("viewBox", "0 0 " + w + " 107");
  svg.setAttribute("preserveAspectRatio", "none");
  const draw = (tag, attrs, v) => {
    const obj = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const k in attrs) obj.setAttribute(k, attrs[k]);
    if (v != null) obj.textContent = v;
    svg.append(obj);
  };
  const flips = states.filter((s, i) => s.local && !tape.steps[i].forced).length;
  txt("flips", T(flips + " switches with bias off", "关闭偏置后实际改选 " + flips + " 处"));
  $("nextflip").disabled = !flips;
  txt(
    "position",
    T("Token ", "位置 ") +
      "#" +
      (at + 1) +
      "    ·    " +
      (states[at].p == null ? T("forced", "强制") : pct(states[at].p)),
  );
  const scale = 36 / Math.max(0.5, ...states.map((v) => v.p ?? 0));
  draw("line", { x1: 0, x2: w, y1: 46, y2: 46, stroke: "#e1e4ed" });
  states.forEach((s, i) => {
    const h = 1.5 + scale * (s.p ?? 0),
      x = dx * (i + 0.5),
      width = Math.min(dx * 0.62, 5);
    draw("rect", {
      x: x - width / 2,
      y: 46 - h,
      width,
      height: h * 2,
      rx: width / 2,
      fill: s.p == null ? "#aaaaae" : s.local ? "var(--rose)" : "var(--periwinkle)",
      opacity: i <= at ? 1 : 0.82,
    });
  });
  const x = dx * (at + 0.5);
  draw("line", { x1: x, x2: x, y1: 5, y2: 87, stroke: "var(--ink)", "stroke-width": 1.3 });
  draw("circle", { cx: x, cy: 6, r: 3.5, fill: "var(--ink)" });
  const step = Math.max(1, Math.ceil(n / (w / 70)));
  for (let i = 0; i < n; i += step)
    if (dx * i < w - 10)
      draw(
        "text",
        {
          x: Math.max(1, dx * (i + 0.5)),
          y: 103,
          "font-family": "monospace",
          "font-size": Math.min(16, (11 * 107) / svg.clientHeight),
          "text-anchor": i === 0 ? "start" : "middle",
          fill: "#717790",
        },
        i + 1,
      );
}
function stop() {
  clearInterval(timer);
  timer = null;
  $("play").classList.remove("playing");
}
function play() {
  if (timer) {
    stop();
    return;
  }
  if (at === states.length - 1) jump(0);
  $("play").classList.add("playing");
  timer = setInterval(() => {
    if (at + 1 >= states.length) stop();
    else jump(at + 1, false);
  }, +$("speed").value);
}
function nextFlip() {
  for (let i = 1; i <= states.length; i++) {
    const j = (at + i) % states.length;
    if (states[j].local && !tape.steps[j].forced) {
      jump(j);
      return;
    }
  }
}
function policyMatch(p, q) {
  return param.every(([k]) => gap(p[k], q[k]));
}
function findPath(s, id, r) {
  const branches = tape.atlas?.branches || {};
  const first = entry(s, id, r);
  if (!branch && session === "root" && payload.pair) {
    const child = payload.pair.tape,
      f = child.fork;
    if (
      f.at === at &&
      once === f.once &&
      force === f.force &&
      policyMatch(B, child.steps[at].policy) &&
      child.steps.length >= at + Number($("horizon").value)
    )
      branch = payload.pair;
  }
  if (branch)
    return {
      path: branch.tape.steps.slice(at).map(summary),
      source: live ? T("Live generation", "现场生成") : T("Saved pair", "已存对照"),
    };
  for (const key of Object.keys(branches)) {
    const cfg = settings(s, key);
    if (once === cfg.one && force === cfg.f && policyMatch(cfg.p, B))
      return { path: branches[key][at], source: T("Precomputed", "已录制分支") };
  }
  // An impulse with the same first token reaches exactly the same prefix.
  // Never carry over a suffix for a different persistent policy.
  if (once && tape.atlas) {
    if (id === s.id)
      return {
        path: [first, ...states.slice(at + 1).map((v) => v.ev)],
        source: T("Identical prefix", "前缀相同"),
      };
    for (const key of ["pulse", "force"]) {
      const tail = branches[key]?.[at];
      if (tail?.[0][0] === id)
        return {
          path: [first, ...tail.slice(1)],
          source: T("Shared prefix · policy restored", "相同前缀 · 已恢复原策略"),
        };
    }
  }
  return { path: [first], source: T("One-step preview", "仅预览下一词"), preview: true };
}
function arm(key, seq, idx, names) {
  const body = clr(key.toLowerCase()),
    meter = clr("evidence" + key);
  let count = 0;
  const v = (id) => names[id] ?? label(id);
  seq.forEach(([id, g, p], j) => {
    const node = el(j === idx ? "em" : "span", v(id));
    node.title = "#" + (at + j + 1) + " · " + id + " · " + pct(p);
    body.append(node);
    count += g;
    const bar = el("i", null, g ? "g" : "");
    bar.style.height = 3 + 12 * Math.sqrt(p) + "px";
    bar.title = node.title + (g ? T(" · green", " · 绿名单") : T(" · outside greenlist", " · 非绿名单"));
    meter.append(bar);
  });
  txt(key.toLowerCase() + "Foot", count + " / " + seq.length + T(" green", " 绿名单 · 柱高随 √p 增加"));
}
function compare() {
  const s = tape.steps[at],
    a = states[at].a,
    r = race(s.rows, B),
    id = force ?? r.winner;
  const width = +$("horizon").value;
  const { path, source, preview } = findPath(s, id, r);
  const available = !preview && !branch && tape.atlas ? Math.min(width, tape.atlas.horizon) : width;
  const x = states.slice(at, at + available).map((v) => v.ev),
    y = path.slice(0, available);
  const m = Math.min(x.length, y.length);
  let diff = -1,
    unequal = 0;
  for (let j = 0; j < m; j++)
    if (x[j][0] !== y[j][0]) {
      if (diff < 0) diff = j;
      unequal++;
    }
  if (!preview && x.length !== y.length && diff < 0) diff = m;
  const tags = branch?.tape.labels ?? labels;
  txt(
    "prefix",
    at
      ? (at > 13 ? "… " : "") +
          tape.steps
            .slice(Math.max(0, at - 13), at)
            .map((z) => label(z.id))
            .join("") +
          ""
      : T("Start of completion", "续写起点"),
  );
  txt("branchSource", source + (available < width ? " · " + available + " tokens" : ""));
  txt("modeName", force != null ? T("Forced token", "指定选词") : title(mode));
  txt("pa", "δ " + s.policy.bias);
  txt("pb", "δ " + B.bias + (once ? T(" · once", " · 单步") : ""));
  arm("A", x, diff, labels);
  arm("B", y, diff, tags);
  txt("pickA", "A · " + pct(a.probs.get(s.id) || 0));
  txt("pickB", "B · " + pct(r.probs.get(id) || 0));
  flow(a.probs, r.probs, s.id, id);
  txt("tokenA", label(s.id).trim() || token(s.id));
  txt("tokenB", label(id).trim() || token(id));
  $("tokenA").title = token(s.id);
  $("tokenB").title = token(id);
  txt(
    "difference",
    preview
      ? T("Only the next decision is available for these settings.", "该设置仅有下一步的计算结果。")
      : (diff < 0
          ? T("Identical IDs over this interval", "显示区间内所有 token 一致")
          : T("First difference at #", "首次分歧在 #") + (at + diff + 1)) +
          "   ·   " +
          unequal +
          "/" +
          m +
          T(" aligned positions differ", " 个对齐位置选词不同") +
          (x.length !== y.length ? T(" · unequal lengths", " · 长度不同") : ""),
  );
  txt(
    "details",
    preview
      ? T(
          "Generate a branch locally to see its continuation.",
          "在本地模型模式下生成后，可继续查看后文。",
        )
      : force != null
        ? T(
            "B is clamped at this step. Probabilities precede forcing.",
            "B 在此步强制选词。上方概率为强制前的采样概率。",
          )
        : T(
            "Both paths use the same random draws at each step.",
            "两条路径在相同位置共用随机数，分歧之后各自沿新前缀生成。",
          ),
  );
  $("enter").hidden = !branch;
  txt(
    "fork",
    live
      ? busy
        ? T("Generating…", "模型计算中…")
        : T("Generate branch B", "生成 B 分支  ↗")
      : T("Run with a local model", "用本地模型生成  ↗"),
  );
  $("fork").disabled = busy;
  txt(
    "hint",
    live
      ? T("SmolLM2 will continue from the selected token.", "CPU 推理 · 从选中的位置开始重新采样。")
      : T(
          tape.atlas
            ? "Five presets include continuations. Custom settings preview the next token."
            : "Custom settings preview the next token. Connect a model for longer branches.",
          "示例每个位置含五种干预。滑块即时重算一步，未录制的后续需调用模型。",
        ),
  );
  outcome = { a, r, id, x, y, preview: !!preview, source, unequal, diff };
}
function microscope() {
  const { a, r, id } = outcome,
    s = tape.steps[at];
  const info = clr("meters");
  const metrics = [
    [T("Base entropy · bits", "模型熵 · bits"), s.raw_entropy.toFixed(2)],
    [T("Entropy · A → B", "采样熵 · A → B"), a.entropy.toFixed(2) + " → " + r.entropy.toFixed(2)],
    [T("Green mass · A → B", "绿名单概率 · A → B"), pct(a.mass, 0) + " → " + pct(r.mass, 0)],
    [T("Support · A → B", "候选数 · A → B"), a.probs.size + " → " + r.probs.size],
    [
      T("Switch probability", "A/B 改选概率"),
      force != null || s.forced ? "—" : pct(switchProb(a.probs, r.probs)),
    ],
  ];
  for (const [name, v] of metrics) {
    const item = el("div", name);
    item.append(el("b", v));
    info.append(item);
  }
  txt("origin", "#" + (at + 1) + "  ·  " + T("fixed prefix", "固定前缀"));
  txt("more", showAll ? T("Top 8", "收起") : T("All ", "全部 ") + s.rows.length);
  const head = clr("tHead");
  for (const name of [
    T("Candidate", "候选词"),
    "ID",
    T("Logit", "原始分数"),
    T("Base p", "原始概率"),
    "A · p",
    "B · p",
    "Gumbel",
    "A · S",
    "B · S",
    T("Intervene", "干预"),
  ])
    head.append(el("th", name));
  const ids = new Set([s.id, id]);
  const order = $("order").value;
  const sorted = [...s.rows].sort((x, y) => {
    if (order === "0")
      return (
        Number(ids.has(y[0])) - Number(ids.has(x[0])) ||
        Math.max(a.probs.get(y[0]) || 0, r.probs.get(y[0]) || 0) -
          Math.max(a.probs.get(x[0]) || 0, r.probs.get(x[0]) || 0)
      );
    if (order === "1") return y[1] - x[1];
    const dict = order === "2" ? a.probs : r.probs;
    return (dict.get(y[0]) || 0) - (dict.get(x[0]) || 0);
  });
  const box = clr("tBody");
  for (const [k, x, g, u] of sorted.slice(0, showAll ? sorted.length : 8)) {
    const row = el("tr"),
      word = el("td");
    word.append(el("i", null, g ? "sw" : "sw gray"), token(k));
    word.title = label(k);
    row.append(word, el("td", k), el("td", x.toFixed(3)), el("td", pct(Math.exp(x - s.raw_logz), 2)));
    for (const [key, v, w] of [
      ["a", a, s.id],
      ["b", r, id],
    ]) {
      const p = v.probs.get(k);
      const cell = el("td", null, key + (w === k ? " win" : ""));
      const bar = el("span", null, "prob"),
        fill = el("i");
      fill.style.width = (p || 0) * 100 + "%";
      bar.append(fill);
      cell.append(bar, (w === k ? "◆ " : "") + (p != null ? pct(p, 2) : "—"));
      row.append(cell);
    }
    row.append(el("td", u.toFixed(3)));
    for (const [v, p] of [
      [a, s.policy],
      [r, B],
    ])
      row.append(el("td", v.probs.has(k) ? ((x + p.bias * g) / p.temperature + u).toFixed(2) : "—"));
    const action = el("td");
    action.append(
      btn(T("Force", "指定"), () => {
        stop();
        force = k;
        once = true;
        B = { ...s.policy };
        apply("custom");
        $("preset").scrollIntoView({ block: "center", behavior: "smooth" });
      }),
    );
    row.append(action);
    box.append(row);
  }
  const why = clr("why");
  if (force != null || s.forced) {
    why.textContent = T(
      "One path was forced. Its token can lie outside the sampled support.",
      "有路径使用了强制选词，指定的候选可能已被截断。",
    );
  } else if (s.id === id) {
    why.textContent =
      T("Same token. Probability of the chosen token ", "选词相同。该词的采样概率为 ") +
      pct(a.probs.get(id), 2) +
      " → " +
      pct(r.probs.get(id), 2);
  } else {
    const classify = (p, dist, tid) => {
      if (dist.probs.has(tid)) return null;
      const xs = s.rows
        .map(([k, x, g]) => [k, (x + g * p.bias) / p.temperature])
        .sort((v, w) => w[1] - v[1] || v[0] - w[0]);
      return xs.findIndex((v) => v[0] === tid) >= p.top_k ? "top-k" : "top-p";
    };
    const missA = classify(s.policy, a, id),
      missB = classify(B, r, s.id);
    if (missA || missB) {
      why.textContent = [
        missA ? "A · " + missA + T(" drops ", " 剔除 ") + token(id) : "",
        missB ? "B · " + missB + T(" drops ", " 剔除 ") + token(s.id) : "",
      ]
        .filter(Boolean)
        .join("   /   ");
    } else {
      const score = (tid, p) => {
        const [, x, g, u] = s.rows.find((v) => v[0] === tid);
        return (x + g * p.bias) / p.temperature + u;
      };
      const delta = (p) => score(s.id, p) - score(id, p);
      why.textContent =
        T("Both candidates survive. Score difference ", "两词均未被截断。最终得分差 ") +
        token(s.id) +
        " − " +
        token(id) +
        "   ·   " +
        delta(s.policy).toFixed(3) +
        " → " +
        delta(B).toFixed(3);
    }
  }
  txt(
    "explain",
    T(
      "Green dot = biased set. ◆ = selected. A dash indicates truncation. S = (logit + green bias) / T + shared Gumbel. Highest surviving S wins unless forced. Base p uses the full vocabulary.",
      "绿点代表绿名单，◆ 代表选中，横线表示被截断。S =（原始分数 + 绿名单偏置）/ 温度 + 共用 Gumbel 噪声。除强制指定外，保留项中 S 最高者胜出。原始概率以完整词表归一化。",
    ),
  );
}
let mapStamp = "";
function heatmap() {
  const stamp = [session, at, B.top_k, B.top_p, zh].join(":");
  if (stamp !== mapStamp) {
    mapStamp = stamp;
    const heat = clr("heat"),
      key = clr("mapKey"),
      axes = clr("axes"),
      rows = tape.steps[at].rows;
    const colors = [
      "#6376b5",
      "#d68b79",
      "#86b7b0",
      "#afa0ca",
      "#cab377",
      "#6aa0b6",
      "#c47591",
      "#909e6d",
    ];
    const palette = new Map();
    key.append(
      el(
        "p",
        T(
          "Rows vary temperature. Columns vary green bias. Each cell shows the sampled token before any manual force.",
          "纵轴为温度，横轴为绿名单偏置。每格代表固定随机数下采到的 token，不应用手动指定。",
        ),
      ),
    );
    for (let j = 10; j >= 0; j--) {
      const temp = (j + 1) / 5;
      heat.append(el("span", temp.toFixed(1)));
      for (let i = 0; i <= 20; i++) {
        const bias = i / 5;
        const id = race(rows, { ...B, bias, temperature: temp }).winner;
        if (!palette.has(id)) {
          const c = colors[palette.size] || "hsl(" + ((palette.size * 137.5) % 360) + " 45% 64%)";
          palette.set(id, c);
          const item = el("div"),
            sw = el("i", null, "sw");
          sw.style.background = c;
          item.append(sw, token(id));
          key.append(item);
        }
        const cell = btn("", () => {
          stop();
          B.bias = bias;
          B.temperature = temp;
          force = null;
          apply("custom");
        });
        cell.title = "δ " + bias + "  T " + temp + "  → " + token(id);
        cell.setAttribute("aria-label", cell.title);
        cell.style.background = palette.get(id);
        cell.dataset.b = bias;
        cell.dataset.t = temp;
        heat.append(cell);
      }
    }
    for (const x of [0, 1, 2, 3, 4])
      axes.append(el("span", x === 2 ? T("Bias δ = 2", "偏置 δ = 2") : x));
  }
  biasSweep(stamp);
  for (const cell of $("heat").querySelectorAll("button"))
    cell.classList.toggle("active", gap(+cell.dataset.b, B.bias) && gap(+cell.dataset.t, B.temperature));
}
let sweepStamp = "";
function biasSweep(stamp) {
  const cacheKey = stamp + ":" + B.temperature;
  if (cacheKey !== sweepStamp) {
    sweepStamp = cacheKey;
    const rows = tape.steps[at].rows,
      groups = [];
    for (let i = 0; i <= 160; i++) {
      const bias = i / 20;
      const id = race(rows, { ...B, bias }).winner;
      const last = groups[groups.length - 1];
      if (last && last.id === id) last.hi = bias;
      else groups.push({ id, lo: bias, hi: bias });
    }
    txt("sweepTitle", T("Bias sweep at T = ", "偏置扫描，T = ") + B.temperature);
    const items = clr("regions");
    for (const { id, lo, hi } of groups) {
      const button = btn("", () => {
        stop();
        B.bias = Math.max(lo, Math.min(hi, Math.round(B.bias * 20) / 20));
        force = null;
        apply("custom");
      });
      button.dataset.lo = lo;
      button.dataset.hi = hi;
      button.title = "ID " + id;
      button.append(
        el("strong", token(id)),
        el("span", "δ " + lo.toFixed(2) + (lo === hi ? "" : " – " + hi.toFixed(2))),
      );
      items.append(button);
    }
  }
  for (const node of $("regions").children) {
    const active =
      gap(B.bias * 20, Math.round(B.bias * 20)) &&
      B.bias >= Number(node.dataset.lo) &&
      B.bias <= Number(node.dataset.hi);
    node.setAttribute("aria-pressed", active);
  }
}
function refresh() {
  trackVersion++;
  compare();
  if (!$("micro").hidden) microscope();
  if (!$("decision").hidden) heatmap();
}
function download(name, data, mime = "application/json") {
  const a = el("a");
  a.download = name;
  a.href = URL.createObjectURL(
    new Blob([mime === "application/json" ? JSON.stringify(data) : data], { type: mime }),
  );
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function toast(s, duration = 4000) {
  clearTimeout(noticeTimer);
  txt("notice", s);
  $("notice").hidden = false;
  noticeTimer = setTimeout(() => ($("notice").hidden = true), duration);
}
function dialog(name, ...contents) {
  stop();
  txt("dTitle", name);
  clr("body").append(...contents);
  $("modal").showModal();
}
function cli() {
  return (
    "wmtrace fork path.time.json --at " +
    at +
    " --bias " +
    B.bias +
    " --temperature " +
    B.temperature +
    " --top-p " +
    B.top_p +
    " --top-k " +
    B.top_k +
    (once ? " --once" : "") +
    (force != null ? " --force " + force : "") +
    " --steps " +
    $("horizon").value +
    " -o child.time.json"
  );
}
function help() {
  dialog(
    T("Reading the debugger", "如何读这条轨迹"),
    el(
      "p",
      T(
        "Use ← / → to step, Space to play, N to jump to a switch. Display indices start at 1. Python and CLI indices start at 0.",
        "← / → 逐步查看，空格播放，N 跳至下一处分歧。界面从 1 开始编号，Python 和命令行从 0 开始。",
      ),
    ),
    el(
      "p",
      T(
        "Timeline bars compare the recorded sampler with its bias turned off on the same prefix. Height is the probability of a switch over fresh shared Gumbels. Coral marks actual changes on this seed. Manual overrides are gray. The timeline stays fixed while you tune B.",
        "时间轴始终比较原采样策略与关闭偏置。每一柱只使用该步原前缀，高度为重新抽取共用 Gumbel 噪声时的改选概率。珊瑚色表示本次实际发生改选，灰色为强制指定。调节 B 不改变这条基准时间轴。",
      ),
    ),
    el(
      "p",
      T(
        "One step off restores the original policy on the next step, using B’s own new context. Force alternate clamps the most likely other ID. A new history can continue to differ after the original policy returns.",
        "仅关一步会在下一步恢复原策略，沿 B 的新上下文续写。强制换词会指定偏置后得分最高的其他候选。恢复原策略后，两条路径仍可能继续分歧。",
      ),
    ),
    el(
      "p",
      T(
        "The candidate table shows the next decision at the selected prefix. Each curve links the same token’s A and B sampling probabilities. The colored paths highlight the two winners. Hover to compare. Under each continuation, colored bars mark green tokens and heights increase with the square root of probability. Top-k is limited by the retained capacity per color. A centered dot denotes a leading space. For split Unicode tokens, use the full decoded text in the recording.",
        "显微镜在固定前缀下重新计算下一步。Top-k 上限取决于每组保留的候选数。词前的点代表起始空格。Unicode 字符被切分时，请以导出记录的整段解码文本为准。",
      ),
    ),
    el(
      "p",
      T(
        "The trace contains the prompt, candidate logits, green membership and random draws. Share only public test data. This is a particular coupling, not evidence of general semantic impact.",
        "轨迹包含提示词、候选分数、绿名单信息和随机数。只应分享可公开的实验数据。这里的单次配对无法说明总体语义质量变化。",
      ),
    ),
  );
}
function howLive() {
  dialog(
    T("Generate with the model", "连接真实模型生成"),
    el(
      "p",
      T(
        "This file replays stored model runs. For a new prompt or continuation, run these commands in the wmtrace source directory. The first request loads the pinned model.",
        "独立页面回放真实模型已算好的分支。在源码目录安装 hf 依赖，然后启动本地 CPU 服务。首次推理会加载固定版本的权重。",
      ),
    ),
    el("pre", "python -m pip install '.[hf]'\nwmtrace debug --live --open --lang " + (zh ? "zh" : "en")),
    el(
      "p",
      T(
        "Or export this recording and reproduce the intervention on the command line.",
        "也可以导出当前轨迹，再在命令行复现这次干预。",
      ),
    ),
    el("pre", cli()),
    btn(T("Export recording", "导出当前轨迹"), () => download("path.time.json", tape)),
  );
}
async function exportPair() {
  try {
    const response = await fetch("/api", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Wmtrace": payload.auth },
      body: JSON.stringify({
        action: "export",
        parent: session,
        child: branch.id,
        lang: zh ? "zh" : "en",
      }),
    });
    const answer = await response.json();
    if (!response.ok) throw Error(answer.error || "Unable to export");
    download("wmtrace-pair.html", answer.html, "text/html");
  } catch (e) {
    $("modal").close();
    toast(e.message);
  }
}
function restorePair() {
  const pair = payload.pair,
    f = pair.tape.fork;
  jump(f.at);
  B = { ...pair.tape.steps[f.at].policy };
  once = f.once;
  force = f.force;
  const len = pair.tape.steps.length - f.at;
  if (![...$("horizon").options].some((o) => Number(o.value) === len))
    $("horizon").add(new Option(len + " tokens", len));
  $("horizon").value = len;
  const preset = Object.keys(profiles)
    .slice(0, -1)
    .find((k) => {
      const c = settings(tape.steps[at], k);
      return c.one === once && c.f === force && policyMatch(c.p, B);
    });
  apply(preset ?? "custom");
  branch = pair;
  compare();
}
function exportMenu() {
  const buttons = [
    btn(T("Recording · JSON", "完整轨迹 · JSON"), () => download("path.time.json", tape)),
    btn(T("Comparison · JSON", "当前对比 · JSON"), () =>
      download("comparison.json", {
        schema: "wmtrace.comparison/1",
        source: report.sha256,
        index: at,
        base: tape.steps[at].policy,
        policy: B,
        once,
        force,
        preview: outcome.preview,
        row_schema: ["id", "green", "p_pre_force", "green_mass", "entropy_bits"],
        a: outcome.x,
        b: outcome.y,
        labels: Object.fromEntries(
          [...outcome.x, ...outcome.y].map(([k]) => [k, branch?.tape.labels[k] ?? label(k)]),
        ),
        command: cli(),
      }),
    ),
    btn(T("Step statistics · CSV", "逐步统计 · CSV"), () => {
      const rows = states.map((v, i) =>
        [
          i,
          tape.steps[i].id,
          +tape.steps[i].forced,
          ...v.ev.slice(1),
          v.b.winner,
          v.p,
          tape.steps[i].raw_entropy,
          tape.steps[i].raw_green,
        ].join(","),
      );
      download(
        "steps.csv",
        [
          "step,id,forced,green,p_pre_force,green_mass,entropy_bits,off_id,p_switch,raw_entropy_bits,raw_green_mass",
          ...rows,
        ].join("\n"),
        "text/csv",
      );
    }),
  ];
  if (branch && live) buttons.unshift(btn(T("Share paired HTML", "导出双轨离线页"), exportPair));
  if (branch)
    buttons.push(
      btn(T("Branch B · JSON", "B 分支 · JSON"), () => download("child.time.json", branch.tape)),
    );
  dialog(
    T("Export & reproduce", "导出与复现"),
    el(
      "p",
      T(
        "Recordings include text, candidate scores, masks and shared draws. Review them before sharing.",
        "轨迹含文本、候选分数、绿名单和随机数，请确认数据可公开后再分享。",
      ),
    ),
    ...buttons,
    el("pre", cli()),
    el(
      "p",
      T(
        "The saved comparison uses zero-based indices. CSV compares each recorded step with bias off.",
        "对比文件使用从 0 开始的索引。CSV 记录各位置原策略与关闭偏置的对比。",
      ),
    ),
  );
}
async function post(body) {
  if (busy) return;
  stop();
  busy = true;
  const version = trackVersion,
    original = snapshot(),
    expected = outcome.id;
  compare();
  toast(T("Running SmolLM2 on CPU…", "SmolLM2 正在 CPU 上推理…"), 300000);
  $("fork").disabled = true;
  $("new").disabled = true;
  try {
    const response = await fetch("/api", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Wmtrace": payload.auth },
      body: JSON.stringify(body),
    });
    const result = await response.json();
    if (!response.ok) throw Error(result.error || "Session unavailable");
    const fork = body.action === "fork";
    if (fork && result.tape.steps[original.at].id !== expected)
      throw Error(T("Unexpected token mismatch", "首个 token 不一致"));
    const selection = fork ? { ...original, branch: result } : { data: result, at: 0 };
    recent.unshift(selection);
    recent.length = Math.min(8, recent.length);
    $("recent").hidden = false;
    if (trackVersion !== version) {
      toast(T("Generation saved in Recent runs.", "本次生成已保存在最近运行中。"));
      return;
    }
    if (!fork) {
      remember();
      load(result, 0);
    } else branch = result;
    toast(T("Generation complete", "生成完成"), 1600);
  } catch (e) {
    toast(e.message, 7000);
  } finally {
    busy = false;
    $("new").disabled = false;
    compare();
  }
}
const recent = [];
function snapshot() {
  return {
    data: { id: session, tape, report },
    at,
    branch,
    mode,
    B: { ...B },
    once,
    force,
    width: $("horizon").value,
  };
}
function remember() {
  stack.push(snapshot());
  if (stack.length > 10) stack.splice(1, 1);
}
function record() {
  if (!live) {
    howLive();
    return;
  }
  const input = el("textarea");
  input.rows = 5;
  input.maxLength = 2048;
  input.value = tape.prompt;
  const seed = el("input"),
    count = el("input");
  for (const x of [seed, count]) x.type = "number";
  seed.min = 0;
  seed.max = Number.MAX_SAFE_INTEGER;
  seed.value = tape.seed;
  count.min = 1;
  count.max = 256;
  count.value = 96;
  const policy = el("select");
  policy.add(new Option(T("Current A", "当前 A"), "a"));
  policy.add(new Option(T("Current B", "当前 B"), "b"));
  const row = el("div", null, "flex");
  row.append(el("span", T("Sampling policy", "采样策略")), policy);
  const go = btn(T("Start recording", "开始录制"), () => {
    if (
      !input.value.trim() ||
      !seed.checkValidity() ||
      !count.checkValidity() ||
      !seed.value ||
      !count.value
    ) {
      input.focus();
      return;
    }
    $("modal").close();
    post({
      action: "record",
      prompt: input.value,
      seed: +seed.value,
      steps: +count.value,
      policy: policy.value === "a" ? tape.steps[at].policy : B,
    });
  });
  go.className = "primary";
  dialog(
    T("Record a new run", "录制新轨迹"),
    el("label", "Prompt"),
    input,
    el("label", "Seed"),
    seed,
    el("label", T("Token limit", "最大 token 数")),
    count,
    row,
    el(
      "p",
      T(
        "Uses the public demo key. Text stays on the local server and in this tab.",
        "使用公开演示密钥，文本仅在本地服务和当前页面处理。",
      ),
    ),
    go,
  );
}
$("enter").onclick = () => {
  if (branch) {
    remember();
    load(branch, at);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }
};
$("back").onclick = () => restore(stack.pop());
function restore(a) {
  load(a.data, a.at);
  if (!a.B) return;
  B = { ...a.B };
  once = a.once;
  force = a.force;
  $("horizon").value = a.width;
  apply(a.mode);
  branch = a.branch;
  compare();
}
$("recent").onclick = () => {
  const list = el("div", null, "recents");
  for (const item of recent) {
    const { data, at: index, branch: child } = item;
    const base = data.tape;
    const path = child?.tape ?? base;
    const describe = (t) => t.labels[t.steps[index].id].replaceAll("\n", "↵").trim() || "␣";
    const heading = child
      ? "#" + (index + 1) + "   " + describe(base) + " → " + describe(path)
      : base.prompt.slice(0, 72);
    const p = path.steps[index].policy;
    const extra = child
      ? item.once
        ? T("One step", "单步")
        : T("Continuation", "持续")
      : T("New run", "新录制");
    const button = btn("", () => {
      $("modal").close();
      remember();
      restore(item);
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
    button.append(
      el("strong", heading),
      el(
        "span",
        extra +
          " · δ " +
          p.bias +
          " · T " +
          p.temperature +
          " · k " +
          p.top_k +
          " · p " +
          p.top_p +
          " · " +
          (path.steps.length - index) +
          " tokens",
      ),
    );
    list.append(button);
  }
  dialog(
    T("Recent runs", "最近运行"),
    el(
      "p",
      T(
        "The last eight results stay in this tab until reload. Export any you want to keep.",
        "本页临时保留最近八次结果，刷新后清空。请导出需要保存的结果。",
      ),
    ),
    list,
  );
};
$("fork").onclick = () =>
  live
    ? post({ action: "fork", at, parent: session, policy: B, once, force, steps: +$("horizon").value })
    : howLive();
$("prev").onclick = () => jump(at - 1);
$("next").onclick = () => jump(at + 1);
$("play").onclick = play;
$("nextflip").onclick = nextFlip;
$("speed").onchange = () => {
  if (timer) {
    stop();
    play();
  }
};
$("scrub").oninput = () => jump(+$("scrub").value);
$("scrub").onpointermove = (e) => {
  const r = $("track").getBoundingClientRect(),
    x = e.clientX - r.left;
  const i = Math.min(states.length - 1, Math.max(0, Math.floor((x / r.width) * states.length)));
  txt(
    "hover",
    "#" +
      (i + 1) +
      "  " +
      token(tape.steps[i].id) +
      "   " +
      (states[i].p == null ? "—" : pct(states[i].p)),
  );
  $("hover").hidden = false;
  $("hover").style.left = Math.max(0, Math.min(r.width - $("hover").offsetWidth, x + 8)) + "px";
};
$("scrub").onpointerleave = () => ($("hover").hidden = true);
$("once").onchange = () => {
  stop();
  once = $("once").checked;
  apply(mode === "off" && once ? "pulse" : mode === "pulse" && !once ? "off" : "custom");
};
$("horizon").onchange = () => {
  stop();
  if (branch && +$("horizon").value > branch.tape.steps.length - at) branch = null;
  trackVersion++;
  compare();
};
$("reset").onclick = () => {
  stop();
  apply("off");
};
$("order").onchange = microscope;
$("more").onclick = () => {
  showAll = !showAll;
  microscope();
};
$("lang").onclick = () => {
  zh = !zh;
  stop();
  const saved = { branch, mode, B: { ...B }, once, force };
  init();
  B = saved.B;
  once = saved.once;
  force = saved.force;
  apply(saved.mode);
  branch = saved.branch;
  compare();
};
$("help").onclick = help;
$("close").onclick = () => $("modal").close();
$("new").onclick = record;
$("export").onclick = exportMenu;
$("check").onclick = () =>
  dialog(
    T("Replay metadata", "回放信息"),
    el(
      "p",
      T(
        "Checks the recorded path against stored candidate races. This excludes forced tokens, cached continuations and model verification.",
        "比较原路径与保存的候选采样结果。此项检查不计强制步骤，不验证分支缓存或模型权重。",
      ),
    ),
    el(
      "pre",
      JSON.stringify({ ...report, ...tape.info, key: tape.key_mode, sampler: tape.sampler }, null, 2),
    ),
  );
$("promptbtn").onclick = () => {
  $("prompt").hidden = !$("prompt").hidden;
  $("promptbtn").setAttribute("aria-expanded", !$("prompt").hidden);
};
$("color").onchange = paintText;
window.addEventListener("resize", () => {
  timeline();
  echo();
  paintText();
});
document.addEventListener("keydown", (e) => {
  if (e.key === " " && e.target.tagName === "BUTTON" && !e.target.closest("#play, #sentence, .tools"))
    return;
  if (
    window.wmPulse.active() ||
    $("modal").open ||
    e.ctrlKey ||
    e.metaKey ||
    e.altKey ||
    ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)
  )
    return;
  if (!["ArrowLeft", "ArrowRight", " ", "n", "N"].includes(e.key)) return;
  e.preventDefault();
  if (e.key === "ArrowLeft") jump(at - 1);
  else if (e.key === "ArrowRight") jump(at + 1);
  else if (e.key === " ") play();
  else nextFlip();
});
function configureEcho() {
  $("showRipple").hidden = !tape.atlas;
  if (!tape.atlas && !$("ripple").hidden) showPanel("micro", false);
  if (!tape.atlas) return;
  const select = clr("compareMode");
  for (const m of ["pulse", "off", "strong", "cold", "force"])
    if (tape.atlas.branches[m]) select.add(new Option(title(m), m));
}
function echo() {
  if (!tape.atlas || $("ripple").hidden) return;
  const canvas = $("echo"),
    ctx = canvas.getContext("2d"),
    w = canvas.clientWidth,
    h = canvas.clientHeight,
    d = devicePixelRatio || 1;
  canvas.width = w * d;
  canvas.height = h * d;
  ctx.scale(d, d);
  const rows = tape.atlas.branches[$("compareMode").value],
    n = rows.length;
  const lag = Math.min(64, Math.max(...rows.map((r) => r.length)));
  const dx = (w - 37) / n,
    dy = (h - 26) / lag;
  ctx.font = "11px monospace";
  ctx.textBaseline = "middle";
  for (let j = 0; j < lag; j++) {
    if (j % Math.ceil(lag / 7) === 0 || (j === lag - 1 && j % Math.ceil(lag / 7) > 2)) {
      ctx.fillStyle = "#5b7478";
      ctx.fillText("+" + j, 0, dy * (j + 0.5) + 2);
    }
  }
  let last = -100;
  rows.forEach((row, i) => {
    const x = 34 + i * dx;
    if (x - last > 48) {
      ctx.fillStyle = "#5b7478";
      ctx.fillText("#" + (i + 1), x, h - 10);
      last = x;
    }
    for (let j = 0; j < Math.min(lag, row.length); j++) {
      ctx.fillStyle = row[j][0] === tape.steps[i + j].id ? "#c1cde5" : "#dc8069";
      ctx.fillRect(x, 2 + j * dy, dx - Math.min(1, dx * 0.12), dy - 0.7);
    }
  });
  ctx.strokeStyle = "#112e38";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(34 + at * dx - 0.5, 1, dx + 0.3, dy * rows[at].length + 1);
  function inspect(i, j) {
    const v = rows[i][j],
      old = tape.steps[i + j]?.id;
    if (!v) return;
    const m = rows.filter((r) => r.length > j).length;
    const diff = rows.filter((r, k) => r.length > j && r[j][0] !== tape.steps[k + j].id).length;
    txt(
      "sample",
      "#" +
        (i + 1) +
        "   +" +
        j +
        "   " +
        token(old) +
        " → " +
        token(v[0]) +
        "    ·    " +
        diff +
        "/" +
        m +
        T(" differ at lag ", " 处选词不同，滞后 ") +
        j,
    );
  }
  function cell(e) {
    const r = canvas.getBoundingClientRect(),
      i = Math.max(0, Math.min(n - 1, Math.floor((e.clientX - r.left - 34) / dx)));
    const j = Math.max(0, Math.min(rows[i].length - 1, Math.floor((e.clientY - r.top - 2) / dy)));
    return [i, j];
  }
  canvas.onpointermove = (e) => inspect(...cell(e));
  canvas.onpointerleave = () => inspect(at, 0);
  canvas.onclick = (e) => {
    const [i, j] = cell(e);
    jump(i);
    inspect(i, j);
  };
  inspect(at, 0);
  txt(
    "rippleHint",
    T(
      "Blank cells have no paired token. The same seed and text are reused across columns. Positional differences do not measure semantic quality.",
      "空白处无可比较的 token。各列复用同一条原轨迹与种子。按位置对齐的差异不能衡量语义质量。",
    ),
  );
}
$("compareMode").onchange = echo;
$("goto").onclick = () => {
  stop();
  apply($("compareMode").value);
  document.querySelector(".comparison").scrollIntoView({ block: "center", behavior: "smooth" });
};
$("rippleCSV").onclick = () => {
  const lines = ["mode,step,lag,original_id,branch_id,different,original_green,branch_green"];
  for (const [m, rows] of Object.entries(tape.atlas.branches)) {
    if (!Object.hasOwn(profiles, m)) continue;
    rows.forEach((r, i) =>
      r.forEach(([tid, g], j) => {
        const orig = states[i + j].ev;
        lines.push([m, i, j, orig[0], +tid, +(tid !== orig[0]), orig[1], +g].join(","));
      }),
    );
  }
  download("branches.csv", lines.join("\n"), "text/csv");
};

function togglePresets(open) {
  $("presets").hidden = !open;
  $("preset").setAttribute("aria-expanded", open);
}
$("preset").onclick = () => togglePresets($("presets").hidden);
document.addEventListener("click", (event) => {
  if (!event.target.closest(".choice") || event.target.closest("#presets button")) togglePresets(false);
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !$("presets").hidden) {
    togglePresets(false);
    $("preset").focus();
  }
});
function showPanel(panel, paint = true) {
  for (const button of document.querySelectorAll("[data-panel]")) {
    const active = button.dataset.panel === panel;
    button.setAttribute("aria-pressed", active);
    $(button.dataset.panel).hidden = !active;
  }
  if (!paint) return;
  if (panel === "ripple") echo();
  if (panel === "decision") heatmap();
  if (panel === "micro") microscope();
}
for (const button of document.querySelectorAll("[data-panel]"))
  button.onclick = () => showPanel(button.dataset.panel);
function flow(a, b, ida, idb) {
  const svg = clr("flow");
  const draw = (parent, tag, attrs) => {
    const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    parent.append(n);
    return n;
  };
  const ids = [...new Set([...a.keys(), ...b.keys(), ida, idb])];
  const max = Math.max(0.01, ...a.values(), ...b.values());
  const note = T("Sampling probability", "采样概率") + "   ·   " + T("0 to ", "0 至 ") + pct(max, 1);
  txt("curveNote", note);
  for (const y of [8, 49, 90])
    draw(svg, "line", { x1: 6, x2: 314, y1: y, y2: y, stroke: "#cbd0de", "stroke-dasharray": "2 4" });
  const chosen = (k) => k === ida || k === idb;
  for (const k of ids.sort((x, y) => Number(chosen(x)) - Number(chosen(y)))) {
    const va = a.get(k) || 0,
      vb = b.get(k) || 0,
      y = 90 - (82 * va) / max,
      z = 90 - (82 * vb) / max;
    const color = k === ida ? "var(--a)" : k === idb ? "var(--b)" : "#abb4cb";
    const group = draw(svg, "g", { stroke: color, fill: color, "stroke-width": chosen(k) ? 2.1 : 1.15 });
    const d = "M6 " + y + " C147 " + y + " 173 " + z + " 314 " + z;
    draw(group, "path", { d, fill: "none" });
    draw(group, "path", { d, stroke: "transparent", "stroke-width": 7, fill: "none" });
    for (const [cx, cy] of [
      [6, y],
      [314, z],
    ])
      draw(group, "circle", { cx, cy, r: chosen(k) ? 3 : 1.2 });
    const description = token(k) + "   " + pct(va, 2) + " → " + pct(vb, 2);
    group.onpointerenter = () => txt("curveNote", description);
    group.onpointerleave = () => txt("curveNote", note);
  }
}
load({ ...payload, id: "root" }, payload.tape.fork?.at ?? (payload.tape.atlas ? 11 : 0));
if (payload.pair) restorePair();

$("oneStep").onclick = () => {
  if (busy) return toast("Wait for the current experiment to finish.");
  stop();
  const source = tape.steps[at].policy.bias ? "kgw" : "plain";
  window.wmPulse.open({
    time: tape,
    model: "smol-135m",
    source,
    target: source === "kgw" ? "plain" : "kgw",
    at,
    auth: payload.auth,
    parent: session,
    demo: tape === payload.tape,
    horizon: +$("horizon").value,
    sync: (_, s, i) => jump(i),
  });
};
if (location.hash === "#fork") $("oneStep").click();
