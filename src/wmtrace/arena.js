"use strict";
const $ = (id) => document.getElementById(id);
const el = (tag, value, cls) => {
  const item = document.createElement(tag);
  if (value != null) item.textContent = value;
  if (cls) item.className = cls;
  return item;
};
const btn = (value, action, cls) => {
  const b = el("button", value, cls);
  b.onclick = action;
  return b;
};
const clear = (id) => {
  const e = $(id);
  e.replaceChildren();
  return e;
};
const text = (id, v) => ($(id).textContent = v);
const pick = (node, items, selected = 0) => {
  node.replaceChildren();
  items.forEach((name, i) => node.add(new Option(name, i)));
  node.value = String(selected);
};
const fmt = (v) => (v == null ? "—" : (v * 100).toFixed(1) + "%");
const fixed = (v, d = 3) => (v == null ? "—" : v.toFixed(d));
const short = (t) => t.replaceAll("\n", "↵").replaceAll("\t", "⇥").replace(/^ /, "·");
const pad = (i) => String(i).padStart(2, "0");
const palettes = [
  "#52617f",
  "#476ac3",
  "#b85f44",
  "#27836f",
  "#8d5aa1",
  "#a07629",
  "#287e98",
  "#ad5374",
];
const color = (i) => palettes[i % palettes.length];
const named = (node, i) => {
  node.style.setProperty("--tone", color(i));
  return node;
};
const alias = {
  plain: "Unmarked",
  kgw: "KGW",
  unigram: "Unigram",
  gamma: "Gamma",
  sweet: "SWEET",
  dipmark: "DiPmark",
  delta: "Delta-Reweight",
  synthid: "SynthID-Text",
  adaptive: "Adaptive",
};
const nameOf = (v) => (Object.hasOwn(alias, v) ? alias[v] : v);
const head = (m) =>
  String(m.info.model || m.id)
    .split("/")
    .pop();
const config = JSON.parse($("payload").textContent),
  live = !!config.auth;
const source = document.documentElement.cloneNode(true);
source.querySelector("#payload").textContent = "";
source.querySelector("#pulse-data").textContent = "{}";
const comparisonSessions = new WeakMap([[config.report, "arena"]]);
source.querySelector("meta[http-equiv]").content = source
  .querySelector("meta[http-equiv]")
  .content.replace("connect-src 'self'", "connect-src 'none'");
const recent = [],
  cache = new WeakMap();
let report,
  model,
  modelIndex = 0,
  ref = 0,
  index = 0,
  locked = false,
  tab = "text",
  timer,
  names,
  focus = null,
  notifyTimer,
  busy = false,
  trace,
  length;
function note(msg, ms = 4000) {
  clearTimeout(notifyTimer);
  text("notice", msg);
  $("notice").hidden = false;
  if (ms) notifyTimer = setTimeout(() => ($("notice").hidden = true), ms);
}
function dialog(title, ...content) {
  stop();
  text("title", title);
  clear("body").append(...content);
  if (!$("modal").open) $("modal").showModal();
}
$("close").onclick = () => $("modal").close();
function decode(d, policy) {
  if (cache.has(d)) return cache.get(d);
  const rows = d.rows.map(([id, raw, marked, g]) => ({
    id,
    raw,
    marked,
    g,
    score: marked / policy.temperature + g,
    w: Math.exp(marked / policy.temperature - d.rows[0][2] / policy.temperature),
  }));
  let z = 0;
  for (const row of rows) z += row.w;
  let p = 0,
    n = rows.length;
  if (policy.top_p < 1)
    for (let i = 0; i < rows.length; i++) {
      p += rows[i].w / z;
      if (p >= policy.top_p) {
        n = i + 1;
        break;
      }
    }
  const kept = rows.slice(0, n);
  z = 0;
  for (const row of kept) z += row.w;
  let best = kept[0],
    entropy = 0;
  for (const row of kept) {
    row.p = row.w / z;
    if (row.p) entropy -= row.p * Math.log2(row.p);
    if (row.score > best.score || (row.score === best.score && row.id < best.id)) best = row;
  }
  if (best.id !== d.id) throw Error("The recorded winner does not replay at browser precision.");
  const result = { id: best.id, p: best.p, noise: best.g, rows, entropy, kept };
  cache.set(d, result);
  return result;
}
function validate(r) {
  if (
    r?.schema !== "wmtrace.arena/1" ||
    r.coupling !== "wmtrace.gumbel/1" ||
    !r.models.length ||
    r.algorithms.length < 2
  )
    throw Error("Choose a wmtrace.arena/1 report.");
  const check = (ok) => {
    if (!ok) throw Error("Invalid or inconsistent comparison data.");
  };
  check(
    Number.isInteger(r.steps) &&
      r.steps > 0 &&
      r.steps <= 2048 &&
      typeof r.prompt === "string" &&
      r.sampling.temperature > 0 &&
      r.sampling.top_p > 0 &&
      r.sampling.top_p <= 1,
  );
  const valid = (v) => typeof v.id === "string" && /^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,47}$/.test(v.id);
  for (const items of [r.models, r.algorithms])
    check(items.every(valid) && new Set(items.map((x) => x.id)).size === items.length);
  const streams = new Map(),
    digests = new Map();
  for (const m of r.models) {
    const fields = new Map(),
      vocab = m.info.vocab_size;
    const edges = new Map(),
      prefixes = new Map();
    if (!streams.has(vocab)) streams.set(vocab, new Map());
    const common = streams.get(vocab);
    check(m.paths.length === r.algorithms.length && typeof m.id === "string" && !!m.info);
    for (const f of m.frames) {
      check(f.decisions.length === m.paths.length);
      if (!common.has(f.index)) common.set(f.index, new Map());
      if (!fields.has(f.index)) fields.set(f.index, common.get(f.index));
      const gs = fields.get(f.index);
      for (const d of f.decisions) {
        check(d.rows.length > 0 && d.rows.length <= r.sampling.top_k);
        for (const row of d.rows) {
          const [id, , , g] = row;
          check(
            row.length === 4 &&
              row.every(Number.isFinite) &&
              Number.isInteger(id) &&
              typeof m.labels[id] === "string",
          );
          check(!gs.has(id) || gs.get(id) === g);
          gs.set(id, g);
        }
        decode(d, r.sampling);
      }
    }
    check(m.noise_sha256.length === fields.size);
    m.noise_sha256.forEach((h, t) => {
      const key = vocab + ":" + t;
      check(/^[a-f0-9]{64}$/.test(h) && (!digests.has(key) || digests.get(key) === h));
      digests.set(key, h);
    });
    m.paths.forEach((p, j) => {
      check(
        p.ids.every((v) => Number.isInteger(v) && v >= 0) &&
          p.algorithm === r.algorithms[j].id &&
          p.ids.length >= 1 &&
          p.ids.length <= r.steps &&
          p.frames.length === p.ids.length,
      );
      p.frames.forEach((f, t) => {
        check(
          Number.isInteger(f) && m.frames[f].index === t && m.frames[f].decisions[j].id === p.ids[t],
        );
        const edge = t === 0 ? "root" : p.frames[t - 1] + ":" + p.ids[t - 1];
        check(
          (!edges.has(edge) || edges.get(edge) === f) && (!prefixes.has(f) || prefixes.get(f) === edge),
        );
        edges.set(edge, f);
        prefixes.set(f, edge);
      });
    });
  }
}
function at(m, j, t, anchor = null) {
  const f = m.paths[anchor ?? j].frames[t];
  return f == null ? null : decode(m.frames[f].decisions[j], report.sampling);
}
function laneView(m, j, t) {
  return at(m, j, t, locked ? ref : null);
}
function label(m, id) {
  return id == null ? "—" : m.labels[id];
}
function displayed(m, id) {
  const value = label(m, id);
  return value.trim() || short(value);
}
function stats(m, j, r) {
  const common = Math.min(m.paths[j].ids.length, m.paths[r].ids.length);
  const actual = m.paths[j].ids.slice(0, common).map((id, i) => id !== m.paths[r].ids[i]);
  const same = m.paths[r].ids.map((v, t) => at(m, j, t, r).id !== v);
  return { actual, same };
}
function mount(r, idx = 0) {
  stop();
  validate(r);
  report = r;
  names = r.algorithms.map((x) => nameOf(x.id));
  ref = Math.max(
    0,
    r.algorithms.findIndex((x) => x.id === "plain"),
  );
  locked = false;
  tab = "text";
  index = idx;
  pick($("reference"), names, ref);
  text("prompt", r.prompt);
  text("env", live ? "Local CPU · Session in memory" : "Offline recording");
  $("studio").hidden = !live;
  $("study").hidden = !live;
  $("cross").hidden = r.models.length < 2;
  const row = clear("models");
  r.models.forEach((m, i) => {
    const title = head(m);
    const b = btn(
      r.models.filter((x) => head(x) === title).length > 1 ? m.id : title,
      () => choose(i),
      "bare",
    );
    b.title = m.id;
    row.append(b);
  });
  const s = r.sampling;
  text(
    "settings",
    "Seed " + r.seed + "  ·  T " + s.temperature + "  ·  k " + s.top_k + "  ·  p " + s.top_p + "   ↗",
  );
  choose(0);
}
function choose(i) {
  stop();
  modelIndex = i;
  model = report.models[i];
  [...$("models").children].forEach((b, j) => b.setAttribute("aria-pressed", i === j));
  rebuild();
}
function rebuild() {
  stop();
  length = locked ? model.paths[ref].ids.length : Math.max(...model.paths.map((p) => p.ids.length));
  $("own").setAttribute("aria-pressed", !locked);
  $("fixed").setAttribute("aria-pressed", locked);
  text("texts", locked ? "Next tokens" : "Trajectories");
  $("fixedContext").hidden = !locked;
  const lanes = clear("lanes"),
    header = el("div", null, "lane labels");
  const axis = el("div", null, "axis");
  const stride = Math.max(1, Math.ceil(length / 10));
  for (let t = 0; t < length; t += stride) {
    if (length > 2 && t !== 0 && t / length > 0.955) break;
    const tick = el("span", t + 1);
    tick.style.left = ((t + 0.5) / length) * 100 + "%";
    axis.append(tick);
  }
  header.append(
    el("span", "Algorithm"),
    el("span", "Token"),
    el("span", "Prob."),
    axis,
    el("span", "Own Δ"),
    el("span", "Fixed Δ"),
  );
  lanes.append(header);
  trace = model.paths.map((path, j) => {
    const row = named(el("div", null, "lane track"), j);
    const name = btn(
      names[j],
      () => {
        $("reference").value = j;
        ref = j;
        rebuild();
      },
      "laneName",
    );
    name.title = "Use " + names[j] + " as reference";
    name.setAttribute("aria-pressed", ref === j);
    const word = btn(
      "",
      () => {
        focus = laneView(model, j, index)?.id ?? null;
        view("detail");
      },
      "word",
    );
    word.title = "Inspect this token across algorithms";
    const prob = el("span", null, "prob");
    const plot = el("div", null, "plot");
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    const local = stats(model, j, ref);
    const values = Array.from({ length }, (_, t) => laneView(model, j, t));
    draw(svg, values, local.same);
    const marker = el("i", null, "playhead"),
      dot = el("i", null, "cursor");
    const scrub = el("input");
    scrub.type = "range";
    scrub.min = 0;
    scrub.max = length - 1;
    scrub.step = 1;
    scrub.setAttribute("aria-label", "Scrub " + names[j]);
    scrub.oninput = () => jump(+scrub.value);
    const hover = el("output");
    hover.hidden = true;
    scrub.onpointermove = (e) => {
      const rect = plot.getBoundingClientRect();
      const t = Math.min(
        length - 1,
        Math.max(0, Math.floor((length * (e.clientX - rect.left)) / rect.width)),
      );
      const v = values[t];
      hover.hidden = false;
      hover.textContent =
        "#" + (t + 1) + "   " + (v ? short(label(model, v.id)) + "   " + fmt(v.p) : "Ended");
      hover.style.left =
        Math.max(0, Math.min(rect.width - hover.offsetWidth, e.clientX - rect.left + 5)) + "px";
    };
    scrub.onpointerleave = () => (hover.hidden = true);
    plot.append(svg, marker, dot, scrub, hover);
    const metric = (values, active, meaning) => {
      const number = values.filter(Boolean).length;
      const cell = btn(
        ref === j ? "ref" : number + "/" + values.length,
        () => {
          const first = values.indexOf(true);
          if (first >= 0) jump(first);
        },
        "metric" + (active ? " current" : ""),
      );
      cell.title = meaning + ". Jump to first difference";
      cell.disabled = !number;
      return cell;
    };
    row.append(
      name,
      word,
      prob,
      plot,
      metric(local.actual, !locked, "Different IDs on paired generated paths"),
      metric(local.same, locked, "Changed draws on reference prefixes"),
    );
    lanes.append(row);
    return { marker, dot, word, prob, scrub, values, local };
  });
  jump(index);
}
function draw(svg, values, changed) {
  const dx = 1000 / length;
  svg.setAttribute("viewBox", "0 0 1000 100");
  svg.setAttribute("preserveAspectRatio", "none");
  const draw = (tag, attrs) => {
    const obj = document.createElementNS(svg.namespaceURI, tag);
    for (const k in attrs) obj.setAttribute(k, attrs[k]);
    svg.append(obj);
  };
  const points = values.flatMap((v, t) => (v ? [[dx * (t + 0.5), 86 - 72 * v.p]] : []));
  if (!points.length) return;
  let d = "M" + points[0].join(" ");
  points.slice(1).forEach(([x, y], i) => {
    const [px, py] = points[i];
    const mid = (x + px) / 2;
    d += " C" + mid + " " + py + " " + mid + " " + y + " " + x + " " + y;
  });
  draw("path", { d: d + " V92 H" + points[0][0] + " Z", fill: "currentColor", opacity: 0.095 });
  draw("path", {
    d,
    fill: "none",
    stroke: "currentColor",
    "stroke-width": 1.45,
    "vector-effect": "non-scaling-stroke",
  });
  points.forEach(([cx, cy], i) => {
    if (changed[i])
      draw("ellipse", {
        cx,
        cy,
        rx: Math.min(3.7, dx * 0.32),
        ry: 5,
        fill: "currentColor",
        stroke: "white",
        "stroke-width": 0.7,
        "vector-effect": "non-scaling-stroke",
      });
  });
}
function jump(t, pause = true) {
  if (pause) stop();
  index = Math.max(0, Math.min(t, length - 1));
  focus = null;
  text("clock", pad(index + 1) + " / " + length);
  text("forkLabel", "Fork " + names[ref] + " at #" + (index + 1));
  $("oneStep").disabled = model.paths[ref].ids.length <= index;
  $("prev").disabled = index === 0;
  $("next").disabled = index + 1 === length;
  $("switch").disabled = !trace.some((x) => x.local.same.some(Boolean));
  trace.forEach((row) => {
    const sample = row.values[index];
    row.word.textContent = displayed(model, sample?.id);
    row.word.disabled = !sample;
    row.prob.textContent = fmt(sample?.p);
    row.scrub.value = index;
    row.marker.style.left = row.dot.style.left = (100 * (index + 0.5)) / length + "%";
    row.dot.hidden = !sample;
    if (sample) row.dot.style.top = 86 - sample.p * 72 + "%";
  });
  const id = model.noise_sha256[index];
  text("noise", "Gumbel field   " + id.slice(0, 10) + "…");
  if (locked) text("fixedContext", names[ref] + " prefix   ·   " + context(model, ref));
  renderInspector();
}
function context(m, j) {
  const before = m.paths[j].ids.slice(0, index);
  const tail = before
    .slice(-19)
    .map((x) => label(m, x))
    .join("");
  return (before.length > 19 ? "… " : "") + tail + (before.length ? "" : "Start of completion");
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
  if (index === length - 1) jump(0);
  $("play").classList.add("playing");
  timer = setInterval(() => {
    if (index === length - 1) stop();
    else jump(index + 1, false);
  }, +$("speed").value);
}
function nextChange() {
  for (let j = 1; j <= length; j++) {
    const t = (index + j) % length;
    if (trace.some((x) => x.local.same[t])) return jump(t);
  }
}
$("play").onclick = play;
$("prev").onclick = () => jump(index - 1);
$("next").onclick = () => jump(index + 1);
$("speed").onchange = () => {
  if (timer) {
    stop();
    play();
  }
};
$("own").onclick = () => {
  locked = false;
  rebuild();
};
$("fixed").onclick = () => {
  locked = true;
  rebuild();
};
$("reference").onchange = () => {
  ref = +$("reference").value;
  rebuild();
};
$("switch").onclick = nextChange;
document.addEventListener("keydown", (e) => {
  if (
    window.wmPulse.active() ||
    $("modal").open ||
    e.metaKey ||
    e.altKey ||
    e.ctrlKey ||
    ["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)
  )
    return;
  if (e.key === "ArrowLeft") jump(index - 1);
  else if (e.key === "ArrowRight") jump(index + 1);
  else if (e.key === "n" || e.key === "N") nextChange();
  else if (e.key === " " && (e.target.tagName !== "BUTTON" || e.target.closest(".transport,.passage")))
    play();
  else return;
  e.preventDefault();
});
function view(name) {
  stop();
  tab = name;
  renderInspector();
}
for (const b of document.querySelectorAll("[data-tab]")) b.onclick = () => view(b.dataset.tab);
function renderInspector() {
  for (const b of document.querySelectorAll("[data-tab]"))
    b.setAttribute("aria-pressed", tab === b.dataset.tab);
  const box = clear("inspector");
  if (tab === "text") passages(box);
  if (tab === "detail") evidence(box);
  if (tab === "pairs") pairwise(box);
  if (tab === "cross") across(box);
}
function nameTag(j) {
  return named(el("strong", names[j], "tag"), j);
}
function passages(box) {
  model.paths.forEach((p, j) => {
    const row = named(el("article", null, "reading"), j);
    const body = el("div", null, locked ? "choices" : "passage");
    row.append(nameTag(j), body);
    box.append(row);
    if (locked) {
      const dist = trace[j].values[index];
      const list = [...dist.kept]
        .sort((a, b) => Number(b.id === dist.id) - Number(a.id === dist.id))
        .slice(0, 5);
      for (const item of list) {
        const b = btn(
          "",
          () => {
            focus = item.id;
            view("detail");
          },
          item.id === dist.id ? "chosen" : "",
        );
        b.append(el("strong", short(label(model, item.id))), el("small", fmt(item.p)));
        body.append(b);
      }
    } else {
      let word, selected;
      p.ids.forEach((id, t) => {
        const value = label(model, id),
          lead = /^ +(?=\S)/.exec(value)?.[0] || "";
        if (!word || lead || /^\s+$/.test(value)) {
          if (lead) body.append(lead);
          word = el("span");
          body.append(word);
        }
        const token = btn(
          value.slice(lead.length).replaceAll("\n", "↵"),
          () => {
            if (ref !== j) {
              ref = j;
              $("reference").value = j;
              index = t;
              rebuild();
            } else jump(t);
          },
          t === index ? "here" : t > index ? "after" : "",
        );
        token.title = "#" + (t + 1) + " · ID " + id;
        if (t === index) {
          selected = token;
          token.setAttribute("aria-current", "step");
        }
        word.append(token);
      });
      if (selected && body.scrollHeight > body.clientHeight) {
        body.scrollTop = Math.max(
          0,
          selected.offsetTop - (body.clientHeight - selected.offsetHeight) / 2,
        );
      }
      if (!selected) body.append(el("em", "   Ended at #" + p.ids.length));
    }
  });
  box.append(
    el(
      "p",
      locked
        ? "Each row shows the winner first, then up to four alternatives. All decisions use one reference history."
        : "Click any token to move every path to its generation step. A matching position can have different preceding text.",
      "muted",
    ),
  );
}
function table(box, headers) {
  const scroll = el("div", null, "scroll"),
    tbl = el("table"),
    head = tbl.createTHead().insertRow(),
    body = tbl.createTBody();
  headers.forEach((s) => head.append(el("th", s)));
  scroll.append(tbl);
  box.append(scroll);
  return body;
}
function cell(row, content) {
  const td = row.insertCell();
  if (content instanceof Node) td.append(content);
  else td.textContent = content;
  return td;
}
function evidence(box) {
  const items = trace.map((t) => t.values[index]);
  const ids = [
    ...new Set([
      ...items.filter(Boolean).map((d) => d.id),
      ...items.flatMap((d) => d?.rows.map((x) => x.id) || []),
    ]),
  ];
  if (!ids.includes(focus)) focus = items[ref]?.id ?? ids[0];
  const controls = el("div", null, "row evidence");
  const select = el("select");
  select.setAttribute("aria-label", "Inspect a candidate");
  pick(
    select,
    ids.map((k) => short(label(model, k)) + "   #" + k),
    ids.indexOf(focus),
  );
  select.onchange = () => {
    stop();
    focus = ids[+select.value];
    renderInspector();
  };
  const noise = items.flatMap((d) => d?.rows || []).find((x) => x.id === focus).g;
  controls.append(
    el("span", "Follow token"),
    select,
    el("span", "Shared Gumbel  " + fixed(noise, 6), "mono"),
  );
  box.append(controls);
  const body = table(box, [
    "Algorithm",
    "Chosen",
    "Raw logit",
    "Shift",
    "After",
    "Probability",
    "Score",
    "Entropy",
  ]);
  items.forEach((d, j) => {
    const row = body.insertRow();
    cell(row, nameTag(j));
    if (!d) {
      cell(row, "Ended").colSpan = 7;
      return;
    }
    const candidate = d.rows.find((x) => x.id === focus);
    cell(
      row,
      btn(
        short(label(model, d.id)),
        () => {
          stop();
          focus = d.id;
          renderInspector();
        },
        "bare",
      ),
    );
    cell(row, fixed(candidate?.raw));
    cell(row, candidate ? fixed(candidate.marked - candidate.raw) : "—");
    cell(row, fixed(candidate?.marked));
    cell(row, candidate?.p != null ? fmt(candidate.p) : candidate ? "Outside p" : "Not in k");
    cell(row, candidate?.p != null ? fixed(candidate.score) : "—");
    cell(row, fixed(d.entropy, 2) + " bits");
  });
  box.append(
    el(
      "p",
      "Score = adjusted logit / temperature + shared Gumbel. The largest surviving score wins. Missing values outside top-k include masked tokens. Entropy covers the retained sampling distribution.",
      "muted",
    ),
  );
}
function pairwise(box) {
  box.append(
    el(
      "p",
      locked
        ? "Fixed-prefix differences. Each row supplies the prefix to every algorithm in that row."
        : "Positional differences on the generated paths. Select a cell to inspect the first disagreement.",
      "muted",
    ),
  );
  const body = table(box, ["Reference", ...names]);
  names.forEach((name, r) => {
    const row = body.insertRow();
    cell(row, nameTag(r));
    names.forEach((_, j) => {
      const flags = stats(model, j, r)[locked ? "same" : "actual"],
        n = flags.filter(Boolean).length;
      const b = btn(
        n + " / " + flags.length,
        () => {
          ref = r;
          $("reference").value = r;
          index = flags.indexOf(true);
          tab = "text";
          rebuild();
        },
        "pair",
      );
      b.style.setProperty("--strength", (0.06 + (0.36 * n) / flags.length).toFixed(3));
      b.title = n ? "First difference at #" + (flags.indexOf(true) + 1) : "All compared tokens match";
      b.disabled = !n;
      cell(row, b);
    });
  });
}
function alignment() {
  const first = report.models[0];
  if (report.models.length === 1) return "Comparisons use one model and tokenizer.";
  const same = report.models.every(
    (m) =>
      m.info.tokenizer_sha256 &&
      m.info.tokenizer_sha256 === first.info.tokenizer_sha256 &&
      m.info.vocab_size === first.info.vocab_size &&
      JSON.stringify(m.prompt_ids) === JSON.stringify(first.prompt_ids),
  );
  const digest = report.models.map((m) => m.noise_sha256[index]);
  return !same
    ? "Tokenizer or prompt encoding differs or is unverified. Compare algorithms within each model. Across models, a shared step does not imply the same token or prefix."
    : (digest.every((h) => h && h === digest[0])
        ? "The models share a tokenizer file, prompt IDs and this step’s noise fingerprint."
        : "The tokenizer file and prompt IDs match. A shared noise field at this step is not confirmed.") +
        " Histories may differ.";
}
function across(box) {
  box.append(el("p", alignment(), "muted"));
  const body = table(box, ["Algorithm", ...[...$("models").children].map((b) => b.textContent)]);
  names.forEach((name, j) => {
    const row = body.insertRow();
    cell(row, nameTag(j));
    report.models.forEach((m, i) => {
      const item = laneView(m, j, index);
      if (!item) {
        cell(row, "Ended");
        return;
      }
      const b = btn(
        "",
        () => {
          tab = "text";
          choose(i);
        },
        "contrast",
      );
      b.append(
        el("strong", short(label(m, item.id))),
        el("span", fmt(item.p) + "  ·  ID " + item.id + "  ·  g " + fixed(item.noise)),
      );
      b.title = context(m, locked ? ref : j);
      cell(row, b);
    });
  });
  box.append(
    el(
      "p",
      "Each column uses its own model’s " +
        (locked ? "reference prefix." : "generated histories.") +
        " Hover for the preceding text. Click to open that model.",
      "muted",
    ),
  );
}
$("settings").onclick = $("noise").onclick = () => {
  dialog(
    "Experiment record",
    el("p", alignment()),
    el(
      "p",
      "The random field is indexed by seed, absolute generation step and token ID. All lanes reuse it, including after a split. The algorithm’s own key stream is separate.",
    ),
    el(
      "pre",
      JSON.stringify(
        {
          step: index + 1,
          noise_sha256: model.noise_sha256[index],
          seed: report.seed,
          coupling: report.coupling,
          key: report.key_mode,
          sampling: report.sampling,
          algorithms: report.algorithms,
          model: model.info,
          prompt_ids: model.prompt_ids,
        },
        null,
        2,
      ),
    ),
  );
};
function how() {
  dialog(
    "Connect your algorithm",
    el(
      "p",
      "Write a Python function that maps one step and a private copy of the full CPU logits to new logits. The sampler applies temperature, top-k, top-p and shared noise afterwards.",
    ),
    el(
      "pre",
      "def mark(step, logits):\n    import torch\n    rng = step.generator('demo')\n    order = torch.randperm(len(logits), generator=rng)\n    logits[order[:len(logits)//4]] += 1.5\n    return logits",
    ),
    el("p", "Save as my_method.py. From the wmtrace source directory, run"),
    el(
      "pre",
      "python -m pip install '.[hf]'\nwmtrace arena --live --open --plugin mine=my_method.py:mark",
    ),
    el(
      "p",
      "Use --model name=/path/to/snapshot for a local Hugging Face causal LM. Only load Python code you trust. Files and imports are registered in Python or the CLI, never through this page.",
    ),
  );
}
$("connect").onclick = how;
$("guide").onclick = () =>
  dialog(
    "Reading the experiment",
    el(
      "p",
      "Drag any curve or click a token. Press Space to play, arrows to step, N for the next change on the reference prefix. The screen counts from 1. JSON and CSV count from 0.",
    ),
    el("h3", "Own paths"),
    el(
      "p",
      "Each watermark writes its own continuation. Own Δ counts positions with different IDs from the selected reference. The denominator stops at the shorter path. Different histories can lead to different decisions.",
    ),
    el("h3", "Same prefix"),
    el(
      "p",
      "All algorithms see the same reference text up to the selected step. Fixed Δ counts direct changes in the sampled ID. Each step is a separate comparison. These choices do not form a new continuation.",
    ),
    el(
      "p",
      "Dots mark changes on reference prefixes in both views. Curves show the probability of the winning token under the displayed mode. Click an algorithm name to use it as the reference. Click a word next to a curve to trace its probability.",
    ),
    el(
      "p",
      "One paired run describes this prompt, key, seed and coupling. It cannot establish watermark quality or authorship.",
    ),
    btn("Connect your algorithm", how),
  );
function download(name, content, mime) {
  const link = el("a");
  link.download = name;
  link.href = URL.createObjectURL(new Blob([content], { type: mime }));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1500);
}
function csv() {
  const rows = [
    "model,algorithm,reference,step,own_id,fixed_id,reference_id,own_p,fixed_p,own_gumbel,fixed_gumbel,own_change,fixed_change",
  ];
  for (const m of report.models) {
    const n = Math.max(...m.paths.map((p) => p.ids.length));
    m.paths.forEach((p, j) => {
      for (let t = 0; t < n; t++) {
        const a = at(m, j, t),
          b = at(m, j, t, ref),
          r = at(m, ref, t);
        rows.push(
          [
            m.id,
            p.algorithm,
            m.paths[ref].algorithm,
            t,
            a?.id,
            b?.id,
            r?.id,
            a?.p,
            b?.p,
            a?.noise,
            b?.noise,
            a && r ? +(a.id !== r.id) : null,
            b && r ? +(b.id !== r.id) : null,
          ].join(","),
        );
      }
    });
  }
  download("steps.csv", rows.join("\n"), "text/csv");
}
function portable() {
  const copy = source.cloneNode(true);
  if (report === config.report) {
    const data = JSON.parse($("pulse-data").textContent);
    copy.querySelector("#pulse-data").textContent = JSON.stringify({ banks: data.banks });
  }
  copy.querySelector("#payload").textContent = JSON.stringify({
    report,
    catalog: null,
    auth: null,
    selection: { modelIndex, ref, index, locked, tab, focus },
  }).replaceAll("<", "\\u003c");
  download("comparison.html", "<!doctype html>\n" + copy.outerHTML, "text/html");
}
$("export").onclick = () =>
  dialog(
    "Export experiment",
    el(
      "p",
      "Includes the prompt, text, candidate logits, draws and public algorithm metadata. Check for sensitive information before sharing.",
    ),
    btn("Interactive HTML", portable),
    btn("Recording JSON", () =>
      download("comparison.arena.json", JSON.stringify(report), "application/json"),
    ),
    btn("Steps CSV", csv),
    el(
      "p",
      "CSV compares all algorithms against " +
        names[ref] +
        " within each model. Empty cells indicate an unavailable step.",
    ),
    btn("Open recording…", () => $("file").click(), "bare"),
  );
$("import").onclick = () => $("file").click();
$("file").onchange = async () => {
  const file = $("file").files[0];
  if (!file) return;
  $("file").value = "";
  try {
    if (file.size > 100 * 1024 * 1024) throw Error("Use the Python CLI for recordings above 100 MB.");
    const r = JSON.parse(await file.text());
    mount(r);
    saveRecent(r);
    $("modal").close();
    note("Recording opened locally");
  } catch (err) {
    $("modal").close();
    note(err.message);
  }
};
function saveRecent(r) {
  recent.unshift(r);
  if (recent.length > 4) recent.splice(3, 1);
  $("history").hidden = recent.length < 2;
}
$("history").onclick = () =>
  dialog(
    "Recent experiments",
    el("p", "Recent recordings live only in this tab. Export to keep a copy."),
    ...recent.map((r) =>
      btn(
        r.prompt.slice(0, 68) +
          " · " +
          r.models.length +
          " models · " +
          r.algorithms.length +
          " algorithms · Seed " +
          r.seed,
        () => {
          mount(r);
          $("modal").close();
        },
        "recent",
      ),
    ),
  );
function options(heading, items, selected) {
  const section = el("fieldset");
  section.append(el("legend", heading));
  const options = [];
  for (const [id, name] of items) {
    const row = el("label", null, "row");
    const box = el("input");
    box.type = "checkbox";
    box.value = id;
    box.checked = selected.includes(id);
    row.append(box, el("span", name));
    section.append(row);
    options.push(box);
  }
  return [section, () => options.filter((b) => b.checked).map((b) => b.value)];
}
function experiment() {
  if (!live) {
    how();
    return;
  }
  const input = el("textarea");
  input.id = "promptInput";
  input.value = report.prompt;
  input.rows = 3;
  input.maxLength = 2048;
  const promptLabel = el("label", "Prompt");
  promptLabel.htmlFor = input.id;
  const catalog = config.catalog;
  const [models, getModels] = options(
    "Models",
    catalog.models.map((v) => [v, v]),
    [catalog.models.includes(model.id) ? model.id : catalog.models[0]],
  );
  const [algs, getAlgs] = options(
    "Watermarks and control · choose 2–8",
    catalog.algorithms.map((v) => [v.id, nameOf(v.id)]),
    catalog.algorithms.map((x) => x.id).slice(0, 8),
  );
  const fields = el("div", null, "fields");
  const inputs = {};
  for (const [key, title, min, max, step, value] of [
    ["steps", "Steps", 1, 128, 1, Math.min(32, report.steps)],
    ["seed", "Seed", 0, Number.MAX_SAFE_INTEGER, 1, report.seed],
    ["temperature", "Temp.", 0.1, 3, "any", report.sampling.temperature],
    ["top_k", "Top-k", 1, 64, 1, Math.min(64, report.sampling.top_k)],
    ["top_p", "Top-p", 0.000001, 1, "any", report.sampling.top_p],
  ]) {
    const label = el("label", title),
      number = el("input");
    number.type = "number";
    number.required = true;
    Object.assign(number, { id: "input-" + key, min, max, step, value });
    label.append(number);
    fields.append(label);
    inputs[key] = number;
  }
  const warn = el("p", "", "error");
  const run = btn(
    "Run comparison",
    async () => {
      if (!input.value.trim()) {
        input.focus();
        return;
      }
      for (const field of Object.values(inputs)) if (!field.reportValidity()) return;
      const settings = Object.fromEntries(Object.entries(inputs).map(([k, v]) => [k, Number(v.value)]));
      const params = {
        action: "arena",
        models: getModels(),
        algorithms: getAlgs(),
        prompt: input.value,
        ...settings,
      };
      if (!params.models.length || params.algorithms.length < 2) {
        warn.textContent = "Choose a model and at least two algorithms.";
        return;
      }
      if (busy) return;
      busy = true;
      $("new").disabled = true;
      $("modal").close();
      const start = Date.now();
      const update = () =>
        note(
          "Running " +
            params.models.length * params.algorithms.length +
            " paths locally · " +
            Math.floor((Date.now() - start) / 1000) +
            " s",
          0,
        );
      update();
      const clock = setInterval(update, 1000);
      try {
        const response = await fetch("/api", {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Wmtrace": config.auth },
          body: JSON.stringify(params),
        });
        const data = await response.json();
        if (!response.ok) throw Error(data.error || "Generation failed");
        comparisonSessions.set(data, data.session_id);
        delete data.session_id;
        mount(data);
        saveRecent(data);
        note("Experiment complete");
      } catch (err) {
        note(err.message, 8500);
      } finally {
        clearInterval(clock);
        busy = false;
        $("new").disabled = false;
      }
    },
    "ink",
  );
  run.id = "run";
  dialog(
    "New experiment",
    promptLabel,
    input,
    models,
    algs,
    fields,
    el(
      "p",
      "Each model receives the same prompt. All algorithms reuse the same sampling draws. The first run loads model weights.",
    ),
    warn,
    run,
    btn("Add a plugin", how, "bare"),
  );
}
$("new").onclick = experiment;
if (!live) $("new").textContent = "Run locally";
mount(config.report);
saveRecent(report);
if (config.selection) {
  const selected = config.selection;
  ref = selected.ref;
  locked = selected.locked;
  tab = selected.tab;
  index = selected.index;
  $("reference").value = ref;
  choose(selected.modelIndex);
  focus = selected.focus;
  renderInspector();
} else if (
  report.models.some((m) => m.id === "smol-360m") &&
  report.steps >= 12 &&
  report.prompt.includes("radio astronomer")
) {
  index = 11;
  choose(report.models.findIndex((m) => m.id === "smol-360m"));
}

function pulseArena() {
  if (busy) return note("Wait for the current experiment to finish.");
  stop();
  const source = report.algorithms[ref].id;
  const preferred = source === "plain" ? "kgw" : "plain";
  const target =
    report.algorithms.find((a) => a.id === preferred)?.id ||
    report.algorithms.find((a) => a.id !== source).id;
  window.wmPulse.open({
    arena: report,
    model: model.id,
    source,
    target,
    at: index,
    auth: config.auth,
    parent: comparisonSessions.get(report),
    demo: report === config.report,
    sync: (m, s, t) => {
      ref = report.algorithms.findIndex((a) => a.id === s);
      $("reference").value = ref;
      index = t;
      choose(report.models.findIndex((v) => v.id === m));
    },
  });
}
$("oneStep").onclick = pulseArena;
if (config.startFork || location.hash === "#fork") {
  ref = Math.max(
    0,
    report.algorithms.findIndex((a) => a.id === "kgw"),
  );
  $("reference").value = ref;
  const selected = Math.max(
    0,
    report.models.findIndex((m) => m.id === "smol-135m"),
  );
  index = Math.min(index, report.models[selected].paths[ref].ids.length - 1);
  choose(selected);
  pulseArena();
}
