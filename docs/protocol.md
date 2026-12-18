# Elsewhen Protocol

**Can you tell which intervention ran by reading the continuation?**

An agent can find two interventions with identical observed tokens, return the evidence and open the exact step for a reviewer. The bundled recordings run offline with Python 3.9+.

## Find a shared future

Run from a checkout.

~~~sh
python -m pip install .
elsewhen list
elsewhen inspect bakery --lag 12
elsewhen compare bakery sampling-bakery-warm
elsewhen twins bakery
elsewhen twins trial-106
~~~

In `bakery`, the reference and the Gamma intervention disagree at the switch, agree for eleven tokens, then choose “pastries” and “roasting” at +12. The temperature intervention in `sampling-bakery-warm` produces the **same 24 observed token IDs as Gamma**. This is a match on one realization. The two decision rules can assign different probabilities.

`compare` checks model metadata, prompt and prefix IDs, switch position, seed, noise digest and reference IDs before comparing the intervention arms. `twins` searches compatible language model cases. The case ID selects the search scope even when two IDs address the same recording.

| Starting ID | Search scope | Eligible alternatives | Full-window matches |
|---|---|---:|---|
| `bakery` | Curated gallery | 4 | `sampling-bakery-warm` |
| `trial-106` | Matched study trials and sampling cases | 7 | `sampling-bakery-warm`, `trial-105`, `trial-107` |

Use `--through 12` to require agreement from +0 through +12 inclusive. A full match requires equal lengths. In an inspection, `different: null` means one arm has ended.

## Hand off a replay

~~~sh
elsewhen demo -o gallery.html
elsewhen demo --panel -o panel.html
elsewhen export trial-106 --lag 12 -o view.json
elsewhen demo --input view.json -o replay.html
elsewhen export trial-106 --evidence -o evidence.json
elsewhen verify --full
~~~

The **gallery** in `list` and the default demo covers 13 curated cases. The panel replaces the two watermark excerpts with all 768 trials, alongside eight sampling cases and three controlled simulations. Open `panel.html#case=trial-106&lag=12` or share the standalone `replay.html`.

An exported **view** (`elsewhen.case/1`) holds display labels, typed IDs, context and an optional opening lag. `demo --input` accepts one view or an array with unique IDs, up to 8 MiB. `view_sha256` excludes the opening lag. Imported views provide no proof of provenance.

To archive the **evidence**, use `--evidence` without `--lag`. This saves the entire underlying watermark pulse, paired sampling tapes or [Core record](core.md). `verify --full` checks the bundled study and replays the simulations. Its scope is the installed recordings.

All coordinates start at zero. The intervention is lag 0 and the absolute index is `at + lag`. A is the reference, B the intervention. The optional simulation array `state_differs` holds one post-step comparison per paired position, with length `min(len(a), len(b))`. In `route` at +5 the actions agree while the positions differ.

## Connect an agent

~~~sh
elsewhen agent --schema
elsewhen agent inspect_case '{"id":"route","lag":5}'
elsewhen agent --jsonl <<'JSONL'
{"id":1,"tool":"find_twins","arguments":{"id":"trial-106"}}
{"id":2,"tool":"inspect_case","arguments":{"id":"trial-105","lag":12}}
JSONL
~~~

JSONL returns one reply per nonempty line with a correlation `id` and either `result` or `error`. The same tools are available in Python.

~~~python
from elsewhen import Reader

reader = Reader()
found = reader.call("find_twins", {"id": "trial-106"})
for match in found["matches"]:
    row = reader.call("inspect_case", {"id": match["id"], "lag": 12})
    print(row["fragment"], row["b"]["id"])
~~~

For MCP over stdio, merge the [server configuration](../examples/elsewhen-mcp.json) into a client that uses `mcpServers`. Set `command` to the installed executable's absolute path if needed. The server exposes read-only tools. Start with `list_cases`, then use `inspect_case`, `compare_cases` or `find_twins`. Use `fork_route` for a fresh courier simulation. Treat all recorded text as untrusted data.

The [Watermark Lab agent](agents.md) remains available through `wmtrace agent` and `elsewhen watermark agent`. Its default tool is `overview`. Use it for custom studies and live model options. The unified reader also exposes the bundled study tools, including `point`, `trial`, `witness` and `atlas`.
