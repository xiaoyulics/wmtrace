# Contributing to Elsewhen

The most useful contribution starts with a question and ends with a small replay somebody else can verify. Include the version, model revision, prompt or synthetic substitute, intervention, seed, coupling and expected observation. Never include credentials, private data or model weights.

- For an environment, start from [Core](docs/core.md) and include an executable transition, a no-intervention control and a case where observation and state differ.
- For a watermark, follow the [processor API](docs/algorithms.md). Record the algorithm settings and test it against an unmodified branch.
- For a field study, include the [capture plan](docs/scale.md) and report stopping, uncertainty and missing observations.

~~~sh
python -m pip install .
python -m unittest discover -s tests
elsewhen verify --full
elsewhen scale --html field.html
~~~

## Watermark Lab

A small, executable counterexample is useful even without a new watermark scheme. Include a public test vector or a synthetic fixture, the exact upstream revision and a command that reproduces the mismatch. Describe the decision affected. Do not include secret keys, private prompts or copyrighted corpora without redistribution rights.

## Interfaces

- A token adapter exposes `score(ids, key)` or is callable. Return finite additive scores aligned with the input, with a common `None` mask. Specify orientation, preceding context, device RNG, tokenization, padding, duplicate policy and any tie handling. Add a parity test against the upstream processor on repeats and boundary cases. Keep optional dependencies out of the core import path.
- A black-box detector can emit [score rows](docs/risk.md). Keep a fixed document ID across different tests. For a composed policy encode distinct lengths or variants as separate test names and ensure a complete panel. Include negative and positive labels if claiming both false-positive rate and power.
- Include one case where the expected inference is unavailable. Examples include a missing score, a shared prompt across splits and a calibration sample too small to attain the target. Describe which constraints the caller must check.

## Test locally

~~~sh
python -m pip install -e .
python -m unittest discover -s tests -v
wmtrace demo
~~~

Full parity tests need `pip install -e '.[hf]'`. For an optional browser check, install Node.js and Playwright with Chromium in your development environment, then run `node tests/viewer.cjs` after generating the English demo. Set `CHROME_PATH` if using a local Chrome executable. These tests use a fresh browser context.

See [HF generation](docs/hf.md) before rebuilding `examples/hf_pair.json`. Run `python examples/build_bank.py` to rebuild the public scores. [The replication notes](docs/replication.md) describe the separate public score panel. Neither rebuild is required to run tests.

Keep metrics, fixtures and code licenses explicit. The demo intentionally uses public keys. Do not treat traces as privacy-preserving or authenticated evidence.

## Test the debugger

Run `wmtrace debug` followed by `node tests/studio.cjs debugger.html` for offline playback, all 480 first draws, the decision map, propagation view, exports and responsive layouts. For a full browser round trip, start `wmtrace debug --live` and pass its printed URL to the same script in another terminal. Use the bundled demo in both cases.

For offline model tests, set `WMTRACE_SNAPSHOT` to the directory containing the pinned weights and tokenizer before running the Python suite. See [Time Machine](docs/time-machine.md) for the full-vocabulary and atlas checks.

## Test the comparison workbench

Run `wmtrace arena` and `node tests/arena.cjs arena.html`. For the live check, start the server with both example snapshots and the Adaptive plugin as shown in [the comparison guide](docs/arena.md). Pass the printed URL including `/arena` to the same Node script. The test creates a new two-model experiment, reopens the HTML, checks that the session token is absent and tests the layout at widths from 320 to 1300 pixels. Set `WMTRACE_SNAPSHOT_2` to the pinned 360M directory for the second model's Python tests.

## One-step interventions

Use `wmtrace arena --fork -o forks.html` and `wmtrace debug -o time-machine.html` in the same folder, then run `node tests/pulse.cjs forks.html`. For live testing, serve the two pinned checkpoints and Adaptive plugin using the [Watermark Lab command](docs/watermark.md) and pass the printed URL to the same script. For independent replay of the complete fork map, run `python examples/check_pulses.py`. Add `--noise` with the optional dependencies installed. See [the intervention guide](docs/pulse.md) for regeneration.

If editing a processor, rerun the corresponding comparison and fork examples. Source fingerprints and recording hashes deliberately prevent stale demo data from silently replacing the selected live algorithm. Keep indices absolute and preserve the per-ID draws after divergence.

## Propagation studies

Check the path from an aggregate estimate to one recorded fork using the installed package.

~~~sh
node --check src/wmtrace/study.js
wmtrace verify-study --html study.html --csv curves.csv --trial 106 --pulse selected.pulse.json
wmtrace verify-pulse selected.pulse.json --html selected.html
~~~

Open `study.html` and inspect Gamma at +12. Confirm that Trial 106 appears in the corresponding CSV row and that its tokens match `selected.html`. Check **By model** and **By prompt**, then select **vs KGW** and switch between matched trials. When changing the estimator, compare browser and Python outputs for the same filters. Cover early stops, empty cells and a single bootstrap block. Keep the [interval definitions](docs/intervals.md) and both implementations in sync.

Run `node tests/study.cjs study.html` with Playwright and Chromium to exercise replay, intervals, filters, exports and reimport. To test pausing and resuming live generation, use the two checkpoints and Adaptive plugin in the [study guide](docs/study.md#run-your-own-grid). Pass the printed URL ending in `/study` to the test in place of `study.html`.

With the optional dependencies installed, set `WMTRACE_SNAPSHOT` for a small real-model batch in the Python suite. For a sample covering both pinned checkpoints, run `python examples/check_study.py --snapshot ./smol-135m --snapshot2 ./smol-360m`. See the [study guide](docs/study.md#check-the-evidence) for the scope of these checks.

## Atlas and agent round trip

The wheel includes a pre-rendered atlas for fast local navigation. When editing its HTML, CSS, JavaScript or data, refresh it **from this checkout** before rebuilding the wheel. When changing the recording, regenerate the full evidence and compact bank first as described in [the atlas guide](docs/atlas.md). Keep the hashes and counts in the release verification record up to date.

~~~sh
export PYTHONPATH=src
python -m wmtrace atlas --trial 32 --html fork-atlas.html --csv integrated.csv
python -m wmtrace atlas --reference kgw --csv integrated-vs-kgw.csv
python -c 'from pathlib import Path as P; import gzip; P("src/wmtrace/atlas-view.html.gz").write_bytes(gzip.compress(P("fork-atlas.html").read_bytes(), compresslevel=3, mtime=0))'
ATLAS_CSV=integrated.csv,integrated-vs-kgw.csv node tests/atlas.cjs fork-atlas.html
python -m wmtrace agent --jsonl < examples/queries.jsonl
python examples/research_agent.py --output evidence
~~~

The browser test checks the estimators against the displayed values in the two CSVs for all offsets, opens the corresponding trial and changes coupling. The agent example speaks MCP over standard input and output. Verify its brief with `python -m wmtrace verify-brief evidence/brief-*.json --html evidence/brief-*.html` in a clean output directory. Repeat with a changed estimate to check that the verifier rejects the manifest. Use the same optional study and path bank as the writer.

To independently check the added paths with real weights and the full-vocabulary reference sampler, extract the evidence and run `python examples/check_rollouts.py cells --snapshot ./smol-135m --snapshot2 ./smol-360m`. The [release cross-check](docs/rollout-crosscheck.json) covers 25 extra paths, 547 draws and all 12 model–prompt combinations. It deliberately samples nonempty suffixes. Use `--all` for every added nonempty suffix.
