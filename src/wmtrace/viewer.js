"use strict";
const $ = (id) => document.getElementById(id);
const data = JSON.parse($("data").textContent),
  bank = data.bank,
  panel = data.panel;
const text = (id, x) => {
  $(id).textContent = x;
};
const press = (elem, on) => elem.setAttribute("aria-pressed", String(on));
let zh = data.lang === "zh",
  page = 0,
  q = data.insert,
  state,
  selected = (1 << 30) - 1,
  active = 23;
const tr = (en, cn) => (zh ? cn : en);
const fmt = (x) => (x < 0.001 ? x.toPrecision(3) : x.toFixed(3)),
  pct = (x) => (x * 100).toFixed(2) + "%";
const saved = data.trace?.metadata?.replay_plan;
const W = [16, 32, 48, 64, 96];
const savedWidths = saved?.widths ?? W;
if (saved?.deduplicate) $("dedup").checked = true;
const ns = "http://www.w3.org/2000/svg";
function draw(svg, tag, attrs, label) {
  const tagEl = document.createElementNS(ns, tag);
  for (const k in attrs) tagEl.setAttribute(k, attrs[k]);
  if (label != null) tagEl.textContent = label;
  svg.append(tagEl);
  return tagEl;
}
function lab(svg, x, y, s, anchor = "middle", color = "#52636a") {
  draw(
    svg,
    "text",
    {
      x,
      y,
      "font-size": 11,
      fill: color,
      "text-anchor": anchor,
      "font-family": "ui-monospace,monospace",
    },
    s,
  );
}
function mix() {
  if (!bank) return data.trace;
  const { pair: p, rows, cut: c } = bank;
  const n = p.clean.ids.length,
    m = p.marked.ids.length;
  function splice(k) {
    const a = p.clean[k],
      b = p.marked[k];
    return q < 0 ? b : a.slice(0, c).concat(b.slice(0, q), a.slice(c));
  }
  const ids = splice("ids"),
    seen = new Set();
  const repeats = ids.map((v, i) => {
    if (!i) return false;
    const k = ids[i - 1] + "/" + v;
    const r = seen.has(k);
    seen.add(k);
    return r;
  });
  const scores = rows.map((bits) => {
    const a = bits.slice(0, n),
      b = bits.slice(n, n + m),
      edge = bits.slice(n + m);
    const s =
      q < 0 ? b : q === 0 ? a : a.slice(0, c) + edge[0] + b.slice(1, q) + edge[q] + a.slice(c + 1);
    return [null, ...s.slice(1).split("").map(Number)];
  });
  return {
    schema: "wmtrace/1",
    rows: scores,
    name: "hf-lefthash",
    center: p.gamma,
    scale: Math.sqrt(p.gamma * (1 - p.gamma)),
    pieces: splice("pieces"),
    repeats,
    metadata: {
      model: p.model,
      revision: p.revision,
      ngram_order: 2,
      demo: true,
      control_seed: bank.seed,
      marked_span: q < 0 ? [0, m] : [c, c + q],
      key_law: "Public HF example key, controls uniform in [1, 2**31-1]. Illustrative ranks only.",
    },
  };
}
// Same order and tie policy as wmtrace.core. Score once in document context.
function scan(t, widths, dedup) {
  const n = t.rows[0].length;
  const keep = t.rows[0].map((v, i) => v !== null && !(dedup && t.repeats[i]));
  const count = [0],
    wins = [],
    lines = [];
  for (const v of keep) count.push(count.at(-1) + Number(v));
  for (const width of [...widths.filter((w) => w < n), n]) {
    const line = { width, start: wins.length };
    for (let a = 0; a + width <= n; a++) {
      const b = a + width,
        m = count[b] - count[a];
      if (m) wins.push({ a, b, m, offset: t.center * m, den: t.scale * Math.sqrt(m) });
    }
    line.end = wins.length;
    if (line.end > line.start) lines.push(line);
  }
  const prefix = new Float64Array(n + 1),
    maxima = [];
  let best,
    tail = 0,
    at = 0,
    full = 0;
  for (let r = 0; r < t.rows.length; r++) {
    const row = t.rows[r];
    for (let j = 0; j < n; j++) prefix[j + 1] = prefix[j] + (keep[j] ? row[j] : 0);
    let max = -Infinity;
    for (const w of wins) {
      const s = (prefix[w.b] - prefix[w.a] - w.offset) / w.den;
      if (!r) w.s = s;
      if (s > max) {
        max = s;
        if (!r) best = w;
      }
      if (r && w === best && s >= best.s) at++;
      if (r && w === wins.at(-1) && s >= w.s) full++;
    }
    if (r) {
      maxima.push(max);
      if (max >= best.s) tail++;
    }
  }
  const R = t.rows.length;
  return {
    n,
    t,
    keep,
    count,
    wins,
    lines,
    maxima,
    best,
    tail,
    at,
    full,
    R,
    widths,
    dedup,
    rank: (tail + 1) / R,
  };
}
function mapPlot() {
  const { n, t, wins, lines, best } = state,
    svg = $("map"),
    w = svg.clientWidth;
  const x0 = 39,
    bw = w - x0 - 8,
    step = lines.length === 1 ? 64 : 38,
    h = step * lines.length + 28;
  const x = (i) => x0 + (i * bw) / n;
  svg.replaceChildren();
  svg.style.height = h + "px";
  const span = bank ? t.metadata.marked_span : null;
  if (span)
    draw(svg, "rect", {
      x: x(span[0]),
      width: x(span[1]) - x(span[0]),
      y: 1,
      height: h - 26,
      fill: "#ddf6ed",
    });
  const ticks = w > 440 ? 6 : 4;
  for (let j = 0; j <= ticks; j++) {
    const val = Math.round((n * j) / ticks);
    draw(svg, "line", {
      x1: x(val),
      x2: x(val),
      y1: 1,
      y2: h - 24,
      stroke: "#dce4e3",
      "stroke-dasharray": "2 3",
    });
    lab(svg, x(val), h - 6, val, j === ticks ? "end" : j ? "middle" : "start");
  }
  let lo = -1,
    hi = 1;
  for (const o of wins) {
    lo = Math.min(lo, o.s);
    hi = Math.max(hi, o.s);
  }
  const y = (i, v) => i * step + 4 + ((hi - v) * (step - 9)) / (hi - lo);
  for (const [i, line] of lines.entries()) {
    const seg = wins.slice(line.start, line.end);
    const base = y(i, 0),
      label = line.width === n ? tr("All", "全文") : line.width;
    lab(svg, 29, step * (i + 0.5) + 4, label, "end");
    draw(svg, "line", { x1: x0, x2: x(n), y1: base, y2: base, stroke: "#c9d4d3" });
    const X = (o) => x((o.a + o.b) / 2);
    if (line.width === n) {
      draw(svg, "line", {
        x1: x(0),
        x2: x(n),
        y1: y(i, seg[0].s),
        y2: y(i, seg[0].s),
        stroke: "#00826a",
        "stroke-width": 2,
      });
    } else {
      let d = seg
        .map(
          (o, j) =>
            (j && o.a === seg[j - 1].a + 1 ? "L" : "M") +
            X(o).toFixed(2) +
            " " +
            y(i, o.s).toFixed(2),
        )
        .join("");
      draw(svg, "path", {
        d,
        fill: "none",
        stroke: "#00826a",
        "stroke-width": 1.7,
        "stroke-linejoin": "round",
      });
      if (seg.length === 1)
        draw(svg, "circle", { cx: X(seg[0]), cy: y(i, seg[0].s), r: 2.5, fill: "#00826a" });
    }
    if (seg.includes(best))
      draw(svg, "circle", {
        cx: X(best),
        cy: y(i, best.s),
        r: 4.4,
        fill: "#e66838",
        stroke: "#fff",
        "stroke-width": 1.3,
      });
  }
  draw(svg, "rect", {
    x: x(best.a),
    y: 1,
    width: x(best.b) - x(best.a),
    height: h - 26,
    fill: "none",
    stroke: "#dc6536",
    "stroke-width": 1.5,
    "stroke-dasharray": "5 4",
  });
  const cursor = draw(svg, "line", {
    x1: 0,
    x2: 0,
    y1: 0,
    y2: h - 25,
    stroke: "#142b34",
    visibility: "hidden",
  });
  function details(win) {
    text(
      "readout",
      (win === best ? tr("Peak", "峰值") : tr("Window", "窗口")) +
        " [" +
        win.a +
        ", " +
        win.b +
        ")  ·  " +
        tr("score ", "得分 ") +
        win.s.toFixed(2) +
        "  ·  " +
        win.m +
        tr(" scored", " 个有效 token"),
    );
  }
  details(best);
  svg.onpointermove = (e) => {
    const rect = svg.getBoundingClientRect();
    const line = lines[Math.floor((e.clientY - rect.top) / step)];
    if (!line) return;
    const pos = ((e.clientX - rect.left - x0) / bw) * n;
    const target = pos - line.width / 2;
    const seg = wins.slice(line.start, line.end);
    const closest = seg.reduce((p, w) => (Math.abs(w.a - target) < Math.abs(p.a - target) ? w : p));
    const u = x(closest.a + line.width / 2);
    cursor.setAttribute("x1", u);
    cursor.setAttribute("x2", u);
    cursor.setAttribute("visibility", "visible");
    details(closest);
  };
  svg.onpointerleave = () => {
    cursor.setAttribute("visibility", "hidden");
    details(best);
  };
}
function histPlot() {
  const { maxima: values, best } = state,
    svg = $("hist"),
    w = svg.clientWidth,
    h = 142;
  svg.replaceChildren();
  svg.style.height = h + "px";
  const low = Math.floor(values.reduce((a, b) => Math.min(a, b), best.s));
  let high = Math.ceil(values.reduce((a, b) => Math.max(a, b), best.s));
  if (high <= low) high = low + 1;
  const bins = Array(32).fill(0),
    x = (v) => 10 + ((w - 20) * (v - low)) / (high - low);
  for (const s of values) bins[Math.min(31, Math.floor((32 * (s - low)) / (high - low)))]++;
  const max = Math.max(...bins),
    dx = (w - 20) / 32;
  bins.forEach((v, i) => {
    const dh = (v / max) * 93;
    const b = draw(svg, "rect", {
      x: 10 + i * dx,
      y: h - 25 - dh,
      width: Math.max(1, dx - 1),
      height: dh,
      fill: "#008269",
      rx: 1.5,
    });
    draw(b, "title", {}, v + tr(" controls", " 把对照密钥"));
  });
  draw(svg, "line", { x1: 10, x2: w - 10, y1: h - 24, y2: h - 24, stroke: "#bccaca" });
  const mark = x(best.s);
  draw(svg, "line", {
    x1: mark,
    x2: mark,
    y1: 16,
    y2: h - 22,
    stroke: "#ed7042",
    "stroke-width": 2,
  });
  lab(svg, Math.min(w - 20, Math.max(20, mark)), 12, best.s.toFixed(2), "middle", "#ac3e15");
  for (let j = 0; j <= 4; j++) {
    const val = low + ((high - low) * j) / 4;
    lab(svg, x(val), h - 6, +val.toFixed(2), j === 0 ? "start" : j === 4 ? "end" : "middle");
  }
}
function tokenPlot() {
  const { n, t, best, keep, count } = state,
    box = $("tokens");
  box.replaceChildren();
  const row = t.rows[0],
    hits = row.filter((v, i) => keep[i] && v > t.center).length;
  text("hits", hits + " / " + count[n] + tr(" above center", " 高于中心值"));
  for (let i = 0; i < n; i++) {
    const v = row[i],
      node = document.createElement("span");
    node.textContent = t.pieces ? t.pieces[i] : " " + i;
    node.className =
      (!keep[i] ? (v === null ? "cold" : "repeat") : v > t.center ? "hot" : "") +
      (i >= best.a && i < best.b ? " peak" : "");
    if (bank && q > 0 && i === bank.cut) node.classList.add("join");
    node.title =
      "#" + i + " · " + (v === null ? "—" : v) + (keep[i] ? "" : tr(" · excluded", " · 略过"));
    box.append(node);
  }
}
function replay() {
  const t = mix(),
    v = $("width").value;
  $("dedup").disabled = !t.repeats;
  if (!t.repeats) $("dedup").checked = false;
  if ($("dedup").checked && !t.rows[0].some((x, i) => x !== null && !t.repeats[i])) {
    $("dedup").checked = false;
    $("dedup").disabled = true;
  }
  state = scan(
    t,
    v === "all" ? W : v === "full" ? [] : v === "saved" ? savedWidths : [Number(v)],
    $("dedup").checked,
  );
  const { n, wins, best, tail, at, full, R, rank } = state;
  text("rank", fmt(rank));
  text("fixed", fmt((1 + at) / R));
  text("whole", fmt((1 + full) / R));
  text("peak", "max = " + best.s.toFixed(2));
  text("wins", wins.length + tr(" windows", " 个窗口"));
  text(
    "model",
    (t.metadata.model || t.name).toString().split("/").at(-1) + "  ·  " + n + " tokens",
  );
  text(
    "fraction",
    tr(
      tail +
        " of " +
        (R - 1) +
        " controls matched or beat the peak. Add one to both counts for the rank.",
      R - 1 + " 把对照密钥中有 " + tail + " 把最高分不低于目标。分子、分母各加一，得到上面的比例。",
    ),
  );
  text(
    "story",
    tr(
      "At the winning coordinates, " +
        at +
        " controls reach the observed score. Give each control the same " +
        wins.length +
        " windows to choose from and " +
        tail +
        " reach it. Window centers are on the horizontal axis. The peak is exploratory.",
      "只在目标选中的位置比较，有 " +
        at +
        " 把对照密钥达到这个分数。也允许对照从 " +
        wins.length +
        " 个窗口里挑最高分，就有 " +
        tail +
        " 把达到。横轴为窗口中心位置，峰值只能辅助定位。",
    ),
  );
  text(
    "caution",
    t.metadata.demo
      ? tr(
          "Public demonstration key. These ranks illustrate the search effect. They do not measure deployment error. Moving the slider or changing the plan is exploratory.",
          "示例密钥公开且固定，排名仅演示搜索的影响，无法估计部署误报率。拖动滑块或改变方案属于探索。",
        )
      : tr(
          "A random-key p-value requires exchangeable rows under the null and a prespecified plan. Changing settings after seeing scores is exploratory.",
          "只有零假设下各行可交换且预先固定方案，排名才能作随机密钥 p 值。看过分数后调整设置属于探索。",
        ),
  );
  text(
    "tokenHint",
    tr(
      "Green shading marks scores above " +
        t.center +
        ". Orange underlines the peak. Struck tokens are excluded repeats.",
      "绿色底纹标出高于 " + t.center + " 的 token，橙色下划线标出最高分窗口。划去的重复项未计分。",
    ),
  );
  if (bank) {
    $("length").value = q < 0 ? 128 : q;
    text("lenout", q < 0 ? tr("Only", "整篇") : q + " / 128");
    text(
      "seam",
      q < 0
        ? tr("Original marked continuation", "原始水印续写")
        : tr("Insert after 65 clean tokens", "在第 65 个无水印 token 后插入"),
    );
    for (const el of document.querySelectorAll("[data-q]")) press(el, +el.dataset.q === q);
  }
  mapPlot();
  histPlot();
  tokenPlot();
}
function power() {
  const x = 10 ** -Number($("power").value);
  text("target", "10⁻" + "⁰¹²³⁴⁵⁶"[+$("power").value]);
  text("required", Math.ceil(Math.log(0.05) / Math.log1p(-x)).toLocaleString("en-US"));
}
function detail(i) {
  const c = panel.cells[i];
  text(
    "cellnote",
    c.key_id +
      " × " +
      c.group +
      "   ·   " +
      c.fp +
      " / 10,000   ·   " +
      tr("95% simultaneous upper bound ", "95% 同时置信上界 ") +
      (100 * c.fpr_upper).toFixed(3) +
      "%",
  );
}
function total() {
  return panel.patterns.reduce((s, [mask, n]) => s + (mask & selected ? n : 0), 0);
}
// The k-th largest row maximum cannot be smaller than a selected column's
// k-th largest entry. The retained tails suffice for every nonempty subset.
function fit(mask) {
  const cal = new Map(),
    test = new Map(),
    individual = new Set(),
    nominal = new Set();
  for (const [i, c] of panel.tails.entries()) {
    if (!(mask & (1 << i))) continue;
    for (const [id, s] of c.cal) cal.set(id, Math.max(cal.get(id) ?? -Infinity, s));
    for (const [id, s] of c.test) {
      if (s >= panel.threshold) nominal.add(id);
      if (s > c.cutoff) individual.add(id);
      test.set(id, Math.max(test.get(id) ?? -Infinity, s));
    }
  }
  const cutoff = [...cal.values()].sort((a, b) => b - a)[49];
  const joint = [...test.values()].filter((s) => s > cutoff).length;
  return { nominal: nominal.size, separate: individual.size, joint, cutoff };
}
function compare() {
  const box = $("compare");
  box.replaceChildren();
  if (!selected) {
    text("newcut", tr("No tests selected.", "未选择测试。"));
    return;
  }
  const f = fit(selected);
  const options = [
    [tr("Original", "原阈值"), f.nominal, "#da6f44"],
    [tr("Per test", "逐项校准"), f.separate, "#c28c3e"],
    [tr("Joint maximum", "校准每篇最高分"), f.joint, "#008269"],
  ];
  for (const [name, n, color] of options) {
    const row = document.createElement("div"),
      label = document.createElement("span"),
      num = document.createElement("b");
    row.className = "between muted";
    label.textContent = name;
    num.textContent = pct(n / 5000);
    row.append(label, num);
    const track = document.createElement("div"),
      bar = document.createElement("i");
    track.className = "comparebar";
    bar.style.width = n / 50 + "%";
    bar.style.background = color;
    track.append(bar);
    box.append(row, track);
  }
  text(
    "newcut",
    tr("Joint cutoff", "联合阈值") +
      "  max z > " +
      f.cutoff.toFixed(4) +
      tr(" (rounded)", "（近似）") +
      " · " +
      f.joint +
      " / 5,000",
  );
}
function choose(bits, i) {
  selected = bits;
  active = i;
  const k = selected.toString(2).split("1").length - 1;
  const n = total();
  $("save").disabled = !k;
  text("any", k ? pct(n / 10000) : "—");
  text("number", k);
  text(
    "flags",
    k
      ? n.toLocaleString("en-US") +
          tr(" of 10,000 unmarked outputs were flagged.", " / 10,000 篇无水印文本被标记。")
      : tr("Select a cell to begin.", "请选择测试。"),
  );
  $("bar").style.width = n / 100 + "%";
  document
    .querySelectorAll("[data-bit]")
    .forEach((el) => press(el, !!(selected & (1 << Number(el.dataset.bit)))));
  detail(i);
  compare();
}
function matrix() {
  const m = $("matrix");
  m.replaceChildren();
  const axis = (name, a, i) => {
    const b = document.createElement("button");
    b.className = "axis";
    b.textContent = name;
    b.onclick = () => choose((selected & a) === a ? selected & ~a : selected | a, i);
    m.append(b);
  };
  const corner = document.createElement("span");
  corner.className = "tag";
  corner.textContent = tr("Key", "密钥");
  m.append(corner);
  for (let i = 0; i < 3; i++) axis(["128", "256", "512"][i], 0x9249249 << i, i);
  panel.cells.forEach((cell, i) => {
    if (i % 3 === 0) axis(cell.key_id.slice(-2), 7 << i, i);
    const b = document.createElement("button");
    b.textContent = pct(cell.fpr);
    b.dataset.bit = i;
    b.setAttribute("aria-label", cell.key_id + " × " + cell.group + "  " + pct(cell.fpr));
    b.style.background =
      cell.fpr <= 0.01
        ? "#d9f3e9"
        : "rgba(248,130,83," + (0.1 + 0.6 * Math.sqrt(cell.fpr / 0.49)) + ")";
    b.onclick = () => choose(selected ^ (1 << i), i);
    b.onmouseenter = b.onfocus = () => detail(i);
    b.onmouseleave = b.onblur = () => detail(active);
    m.append(b);
  });
  $("ref").href = panel.source;
  text(
    "source",
    tr(
      "* Exact cutoff Φ⁻¹(0.99). We verified all 30 published counts from SmolLM2-135M scores, then grouped joint decisions by prompt. Green cells are at or below 1%. Upper bounds use Bonferroni over 30 cells, assuming iid negatives per cell. This is a separate selfhash experiment.",
      "* 实际阈值为 Φ⁻¹(0.99)。复算了 SmolLM2-135M 公开分数的 30 格计数，再按提示词合并判定。绿色格子为实测值不超过 1%。上界对 30 格作 Bonferroni 校正，假设每格内负样本独立同分布。此页采用另一项 selfhash 实验。",
    ),
  );
  choose(selected, active);
  power();
}
function show() {
  $("lab").hidden = page !== 0;
  $("audit").hidden = page !== 1;
  press($("tab0"), page === 0);
  press($("tab1"), page === 1);
  text("saveTitle", page ? tr("Export rule", "导出规则") : tr("Export trace", "导出轨迹"));
  $("save").disabled = false;
  if (page) matrix();
  else replay();
}
function init() {
  document.documentElement.lang = zh ? "zh-CN" : "en";
  text("lang", zh ? "English" : "中文");
  for (const el of document.querySelectorAll("[data-t]"))
    el.textContent = el.dataset.t.split("|")[+zh];
  text(
    "headline",
    bank ? tr("Watermark splice lab", "水印片段拼接实验") : tr("Watermark replay", "水印轨迹回放"),
  );
  text(
    "dek",
    bank
      ? tr(
          "Slide a marked passage into a clean continuation. Replay the same search under 999 reference keys.",
          "把水印片段插入无水印文本，让 999 把对照密钥重复同一轮搜索。",
        )
      : tr(
          "Explore additive evidence under matched reference keys.",
          "在对照密钥下复查逐 token 证据。",
        ),
  );
  $("tab1").hidden = !panel;
  $("stitch").hidden = $("truth").hidden = !bank;
  const v = $("width").value || (saved ? "saved" : "all");
  $("width").replaceChildren();
  const opts = [
    ["all", tr("All widths", "全部尺度")],
    ["full", tr("Full text only", "仅看全文")],
    ...W.map((w) => [String(w), w + tr(" + full text", " + 全文")]),
  ];
  if (saved) opts.unshift(["saved", tr("Saved widths", "已存尺度")]);
  for (const [val, label] of opts) $("width").add(new Option(label, val));
  $("width").value = v;
  show();
}
$("lang").onclick = () => {
  zh = !zh;
  init();
};
$("tab0").onclick = () => {
  page = 0;
  show();
};
$("tab1").onclick = () => {
  page = 1;
  show();
};
$("power").oninput = power;
$("single").onclick = () => choose(1 << 11, 11);
$("column").onclick = () => choose(0x9249249 << 2, 23);
$("all").onclick = () => choose((1 << 30) - 1, 23);
$("clear").onclick = () => choose(0, active);
$("dedup").onchange = $("width").onchange = replay;
for (const b of document.querySelectorAll("[data-q]"))
  b.onclick = () => {
    q = +b.dataset.q;
    replay();
  };
let frame;
$("length").oninput = () => {
  q = +$("length").value;
  cancelAnimationFrame(frame);
  frame = requestAnimationFrame(replay);
};
$("save").onclick = () => {
  const out = page
    ? {
        confirmation: { ...fit(selected), n: 5000, criterion: "joint uses strict > cutoff" },
        policy: {
          thresholds: Object.fromEntries(
            panel.cells
              .filter((c, i) => selected & (1 << i))
              .map((c) => [c.key_id + "@" + c.group, panel.threshold]),
          ),
          min_hits: 1,
        },
        selected: panel.cells.filter((c, i) => selected & (1 << i)),
        threshold: panel.threshold,
        flags_any: total(),
        denominator: 10000,
        credit: panel.credit,
        source: panel.source,
        rule: "descriptive OR across selected cells; no independent evaluation",
      }
    : {
        ...state.t,
        metadata: {
          ...state.t.metadata,
          replay_plan: { widths: state.widths, deduplicate: state.dedup },
        },
      };
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out)], { type: "application/json" }));
  a.download = page ? "wmtrace-rule.json" : "replay.wmtrace.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
};
window.addEventListener("resize", () => {
  if (!page) {
    mapPlot();
    histPlot();
  }
});
init();
