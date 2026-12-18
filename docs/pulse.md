# How far does a one-token change travel?

Start from a path in [Arena](arena.md) or [Time Machine](time-machine.md). Pick a generated token and a second watermark. Both runs keep every earlier token. A follows the recorded policy. B uses the second watermark for just that draw, then resumes A’s policy on **its own history**. Once the histories differ, a later matching word leaves them distinct.

## Thirteen agreements before a second split

In the bundled SmolLM2-135M-Instruct run, turn KGW off once at token 12. The prompt, seed 2026, public key 15485863, temperature 0.8, top-k 40 and top-p 0.95 stay fixed. The runs share a Gumbel draw for each absolute position and vocabulary ID. This makes every surviving candidate keep its draw as scores and ranks change.

| Browser token | Lag | A | B | Total variation |
| ---: | ---: | --- | --- | ---: |
| 12 | 0 | dusty | forgotten | 54.40% |
| 13 | +1 | soil | memories | 90.28% |
| 14 | +2 | as | as | 9.61% |
| 17 | +5 | astronomer | astronomer | 0.00% |
| 26 | +14 | surface | surface | 5.38% |
| 27 | +15 | now | a | 8.48% |
| 43 | +31 | signal | was | 100.00% |

KGW is already back at token 13. The next 13 token IDs agree. At token 27 the paths split again and differ through the end of this window. **19 of 32** paired choices differ, including the intervention. **18 of 31** downstream choices differ. The last observed change is at lag +31. Increasing the window to 128 with the same settings reproduced all 32 initial decisions on both paths. In that longer run, 115 of 128 paired token IDs differed, including the last pair at +127. Neither path stopped early. Interpret this as a count of aligned positions in one realization, especially once the sentences move out of alignment.

## Inspect the split

In Arena select a token in a trajectory and click **Fork**. In Time Machine select a token and click **Switch algorithm**. Both open the same one-step view. Choose the bundled 135M example. Choose **KGW** as the original, **#12** as the fork, **Unmarked** for one token and a 32-token window. Drag the cursor to #14. Both runs chose “as”, yet the gap between the curves is 9.61%. At #27 the gap is smaller, but this draw selects different words. The candidate table shows the draw attached to each token ID.

In the **Fork map**, read down one column to follow a single switch. Read across a row to compare different switches at the same lag. Click a cell to inspect the corresponding pair. **Steps CSV** exports the current fork’s draws and metrics. **Fork map CSV** records whether IDs differ at each available pair. Missing positions carry no observation. Standalone HTML replays one fork. Return to a live workbench to generate new ones.

The **Fork here** control moves the intervention to the inspected token on A, within the original recording. Returning to the parent leaves its cursor at that fork. **Run again** asks the registered model to regenerate the fork. Only paired tokens contribute to the summary. The interface uses a window of 1 to 128 tokens. Longer windows up to 2,048 tokens are available through Python and the CLI, subject to model context.

## What runs offline

~~~sh
wmtrace arena --fork -o forks.html
~~~

The bundled Arena includes all 48 fork positions for each of five directed switches on each model. The recorded pairs are KGW to Unmarked, Unigram, Gamma or Adaptive, and Unmarked to KGW. The windows include up to 32 steps beginning with the intervention. Time Machine shares the KGW examples for its first 48 positions. A recent browser with gzip DecompressionStream support can unpack the examples offline.

Live mode can generate other pairs on the registered models, including your plugins. The map offers a scan for unrecorded positions. Each column starts independently from A. Stopping a scan keeps completed columns in this tab. A model call already in progress may finish on the server. Imported JSON in the browser is read locally. To run new forks on a saved parent, launch the corresponding live server with that JSON as its input file.

## Reproduce the fork

Install with `python -m pip install '.[hf]'` from the checkout. See the [model guide](models.md) for the two snapshots. Without a parent JSON the command uses the bundled Arena recording. Browser positions start at 1. Python, JSON and CLI indices start at 0. The horizon **includes** the switched step.

~~~sh
wmtrace pulse --snapshot ./smol-135m --source kgw --target plain \
  --at 11 --horizon 32 -o story.pulse.json --html story.html
wmtrace verify-pulse story.pulse.json --noise
~~~

For a custom model, use its original alias and local directory. On the bundled 360M recording, the following command replaces Gamma with the Adaptive example just for the word following “its final”. Gamma samples “message” and Adaptive samples “goodbye”. Gamma resumes for the remaining 23 steps.

~~~sh
wmtrace pulse --model smol-360m=./smol-360m \
  --plugin adaptive=examples/my_watermark.py:mark \
  --source gamma --target adaptive --at 9 --horizon 24 \
  -o trial.pulse.json --html trial.html
~~~

Pass a saved Arena or Time Machine JSON as the first argument to `pulse`. Match the checkpoint, template, algorithm definitions and sampling environment of that recording. An Arena source must be a recorded path. The target can be a newly registered [plugin](algorithms.md). The CLI uses the public demo key. To continue a run with an external key, construct `Arena` in Python with the original key.

For a Time Machine tape the CLI infers the source from the selected step’s bias. The recorded schedule resumes after the switch, including any later policy changes. A forced token can appear before the fork. Choose a window that excludes forced steps.

## Try a new intervention in Python

~~~python
import wmtrace as wm
from wmtrace.engine import Engine

lab = wm.Arena({"smol-135m": lambda: Engine("./smol-135m")})
lab.register("gentle", wm.KGW(delta=0.75))
run = wm.load_arena()
pair = lab.intervene(run, model="smol-135m", source="kgw",
                     target="gentle", at=11, horizon=32)
wm.save_pulse(pair, "gentle.pulse.json")
summary = wm.pulse_summary(pair)
print(summary["changed"], summary["paired"], summary["last_change"])
for lag, step in enumerate(pair["steps"]):
    a, b = step["a"], step["b"]
    if a is not None and b is not None:
        print(lag, a["id"], b["id"], summary["tv"][lag])
~~~

To scan a recorded pair cheaply, use `wm.inspect_arena(run, i, prefix="kgw")` and compare both algorithms’ IDs on that prefix. If the first IDs agree, deterministic processors with the same restored schedule and shared draws produce identical continuations. The distributions at the switch itself can still differ. If screening this way, keep the unchanged positions in any denominator measuring how often the intervention has an effect.

## Rebuild the fork map

~~~sh
python examples/build_pulses.py --snapshot ./smol-135m --snapshot2 ./smol-360m --out ./banks
python examples/check_pulses.py --folder ./banks --noise
~~~

The builder checks the reference decisions against the bundled Arena and takes each initial substitute decision from the corresponding fixed-prefix frame. Two switches at the same position on the same path that select the same ID share the restored continuation. The checker replays all retained rows, checks their links to Arena, and optionally regenerates each field. The bundled banks have 480 forks, 15,360 positions, and 30,570 decisions across both sides. In 172 forks the first ID differs. These are dependent observations on one prompt and seed. See [the verification counts](pulse-verification.json).

## Interpret and verify

- `paired` counts positions where both paths have a draw. Generation can extend beyond the recording within the model’s context limit, reusing the final scheduled policy. Each path stops independently at EOS. Unpaired positions remain visible in the JSON with a null side. `last_change` is a zero-based lag or null if every paired ID matches.
- `tv` is half the sum of absolute probability differences over the union of the two sampling supports after temperature and filtering. A zero at one step says those sampling distributions agree there. Earlier differences can still affect later logits.
- `switch_probability` asks how often the two winners would differ with **fresh shared Gumbels** at the current pair of prefixes. At token 27 that probability is 10.61%. The recorded choice uses the original draws. See the [coupling calculation](time-machine.md#what-5490-means-at-token-12).
- A single rollout measures positional differences for one prompt and random field. A one-token shift can change many positions without a comparable change in meaning. To estimate an average, specify the fork rule and horizon in advance, repeat over prompts and independent seeds, and account for early stopping and forks sharing a parent.
- `wmtrace verify-pulse story.pulse.json --html replay.html` replays retained candidate rows and reconstructs the interactive page without weights. Add `--noise` to regenerate full CPU fields with PyTorch and NumPy. Neither check independently authenticates the original model logits. Keep the parent run, model revision and plugin code for a fresh inference run. Review prompt text, generations, scores and draws before sharing the files.
