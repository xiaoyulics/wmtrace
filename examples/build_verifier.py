"""Build the optional offline browser verifier with the same pinned Go module."""

import base64
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def build(output):
    env = dict(os.environ, GOOS="js", GOARCH="wasm", CGO_ENABLED="0")
    module = ROOT / "proof"
    go = Path(subprocess.check_output(["go", "env", "GOROOT"], text=True, cwd=module).strip())
    runtime = (go / "lib/wasm/wasm_exec.js").read_text(encoding="utf-8")
    license_text = (go / "LICENSE").read_text(encoding="utf-8")
    with TemporaryDirectory() as tmp:
        wasm = Path(tmp) / "verify.wasm"
        subprocess.run(
            ["go", "build", "-trimpath", "-ldflags=-s -w", "-o", str(wasm), "./web"],
            env=env,
            cwd=module,
            check=True,
        )
        source = base64.b64encode(gzip.compress(wasm.read_bytes(), mtime=0)).decode()
    licenses = [license_text]
    deps = subprocess.check_output(
        [
            "go",
            "list",
            "-deps",
            "-f",
            "{{if .Module}}{{.Module.Path}} {{.Module.Version}} {{.Module.Dir}}{{end}}",
            "./web",
        ],
        cwd=module,
        env=env,
        text=True,
    )
    for line in sorted(set(deps.splitlines())):
        if not line:
            continue
        name, version, folder = line.split(" ", 2)
        if version:
            licenses.append(
                f"{name} {version}\n" + (Path(folder) / "LICENSE").read_text(encoding="utf-8")
            )
    license_text = "\n\n".join(licenses).replace("*/", "* /")
    output.write_text(
        "/*\n"
        + license_text
        + "\n*/\n"
        + runtime
        + "\nwindow.wmtraceWasm="
        + json.dumps(source)
        + ";\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
