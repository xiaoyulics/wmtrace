"""Self-contained Qwen study pages. Pool prefixes and continuations on disk."""

from __future__ import annotations

from pathlib import Path
import json
import re

from .detection import summarize_limits
from .qwen import CASE_SCHEMA, _bootstrap_draws


def _pack(data):
    """One support per prompt, one noise value per address, one path per winner."""
    report = data["report"]
    indexed = {v["id"]: v for v in data["views"]}
    meta = dict(report, models=[])
    tables = []
    for model in report["models"]:
        index = model["index"]
        arms = list(model["arms"])
        compact = {}
        for key, series in model["arms"].items():
            curve = [{k: v for k, v in point.items() if k != "ids"} for point in series["curve"]]
            compact[key] = dict(series, curve=curve)
        meta["models"].append(dict(model, arms=compact))
        labels, prompts, captions = {}, [], {}
        for prompt in range(len(report["prompts"])):
            cells = []
            template = None
            for seed in report["seeds"]:
                views = [indexed[f"qwen-{index}-{prompt}-{seed}-{arm}"] for arm in arms]
                pairs = [data["races"][v["id"]] for v in views]
                sides = [pairs[0]["a"], *[pair["b"] for pair in pairs]]
                if template is None:
                    template = [
                        [[r[k] for k in ("id", "raw", "score", "prob")] for r in side]
                        for side in sides
                    ]
                    tokens = sorted({r["id"] for side in sides for r in side})
                draws = {r["id"]: r["gumbel"] for side in sides for r in side}
                branch, paths, picks = {}, [], []
                for v, side in [(views[0], "a"), *((v, "b") for v in views)]:
                    ids = v[side + "_ids"]
                    labels.update(zip(ids, v[side]))
                    winner = ids[0]
                    if winner not in branch:
                        branch[winner] = len(paths)
                        paths.append(ids)
                    if paths[branch[winner]] != ids:
                        raise ValueError("a shared winner must have the same restored path")
                    picks.append(branch[winner])
                for arm, v in zip(arms, views):
                    captions[arm] = v["intervention"]
                cells.append([[draws[t] for t in tokens], paths, picks])
            prompts.append([template, tokens, cells])
        tables.append([labels, captions, prompts])
    return dict(
        report=meta,
        tables=tables,
        schema=CASE_SCHEMA,
        limits=summarize_limits(data),
        draws=_bootstrap_draws(report["seeds"]),
    )


# Reconstruct the same case IDs used by the CLI. Avoid embedding repeated lists
# of thousands of contributors in every point of the curve.
_UNPACK = """(({report,tables,schema,limits,draws})=>{
const views=[],races=Object.create(null);
for(const m of report.models){
  const [labels,captions,prompts]=tables[m.index], arms=Object.keys(m.arms);
  for(const arm of arms)for(const point of m.arms[arm].curve)point.ids=[];
  prompts.forEach(([template,tokens,cells],p)=>{
    cells.forEach(([noise,paths,picks],s)=>{
      const seed=report.seeds[s],field=new Map(tokens.map((t,i)=>[t,noise[i]]));
      const pieces=paths.map(ids=>ids.map(t=>labels[t]));
      const used=new Set(paths.flat());
      const side=j=>template[j].map(([id,raw,score,prob])=>{
        const gumbel=field.get(id), label=used.has(id)?labels[id]:null;
        return {id,label,raw,score,prob,gumbel,race:prob?Math.log(prob)+gumbel:null};
      });
      const base=side(0);
      const a_ids=paths[picks[0]],a=pieces[picks[0]];
      arms.forEach((arm,j)=>{
        const b_ids=paths[picks[j+1]],b=pieces[picks[j+1]];
        const id=["qwen",m.index,p,seed,arm].join("-");
        views.push({id,schema,lab:"Watermark Lab",unit:"token",at:0,model:m.model,seed,
          prefix:report.prompts[p],title:"Prompt "+(p+1)+" · Seed "+seed,intervention:captions[arm],
          description:"Watermark only the first completion token. Resume plain decoding at +1.",
          a,b,a_ids,b_ids});
        races[id]={a:base,b:side(j+1)};
        for(let lag=0;lag<Math.min(a.length,b.length);lag++)m.arms[arm].curve[lag].ids.push(id);
      });
    });
  });
  for(const arm of arms)for(const point of m.arms[arm].curve)
    if(point.ids.length!==point.n)throw Error("Inconsistent paired denominator");
}
return {report,views,races,limits,draws};
})"""


def render_qwen(data=None, *, case_id=None, lag=None):
    """Build an offline report from qwen.analyze(). All record text is inert data."""
    if data is None:
        from .qwen import analyze

        data = analyze()
    template = Path(__file__).with_name("qwen.html").read_text(encoding="utf-8")
    marker = "__WMTRACE_QWEN__"
    if template.count(marker) != 1:
        raise ValueError("invalid Qwen template")
    payload = _pack(data)
    if case_id is not None:
        view = next((v for v in data["views"] if v["id"] == case_id), None)
        if not view or not re.fullmatch(r"[a-z0-9_-]+", case_id):
            raise ValueError("unknown case ID")
        lag = 0 if lag is None else lag
        if type(lag) is not int or not 0 <= lag < max(len(view["a"]), len(view["b"])):
            raise ValueError("lag outside this recording")
        template = template.replace(
            "location.hash.slice(1)", f'(location.hash.slice(1)||"case={case_id}&lag={lag}")'
        )
    elif lag is not None:
        raise ValueError("select a case with the lag")
    encoded = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    encoded = encoded.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return template.replace(marker, _UNPACK + "(" + encoded + ")")
