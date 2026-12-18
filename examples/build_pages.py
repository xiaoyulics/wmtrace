"""Publish the same recorded watermark experiments available in the Python package."""

from pathlib import Path
import re
import subprocess
import sys

ROOT = Path("site")
PAGES = {
    "index.html": ("Propagation", "verify-study --html"),
    "qwen.html": ("Qwen", "qwen --html"),
    "provenance.html": ("Provenance", "provenance --html"),
    "evidence.html": ("Evidence", "evidence --html"),
    "arena.html": ("Arena", "arena -o"),
    "time-machine.html": ("Time Machine", "debug -o"),
    "forks.html": ("One-step Fork", "arena --fork -o"),
    "atlas.html": ("Fork atlas", "atlas --trial 32 --html"),
    "audit.html": ("Detector audit", "demo --lang en -o"),
}
STYLE = """
#wm-pages {
  background:#f2f5fb; display:flex; align-items:center; gap:6px 22px; flex-wrap:wrap;
  margin:0; padding:10px clamp(15px,5vw,90px); color:#4c5978; border-bottom:1px solid #e0e5ef;
  font:13px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
}
#wm-pages a {text-decoration:none; color:inherit}
#wm-pages a:last-child {margin-left:auto}
#wm-pages strong,#wm-pages a:hover {color:#274783}
@media(max-width:680px){#wm-pages{font-size:12px;gap:6px 14px}}
"""


def publish(page, command):
    path = ROOT / page
    options = []
    if page == "provenance.html" and Path("build/verifier.js").is_file():
        options = ["--embed-verifier", "build/verifier.js"]
    subprocess.run([sys.executable, "-m", "wmtrace", *command.split(), str(path), *options], check=True)
    links = [
        f'<strong aria-current="page">{title}</strong>'
        if file == page
        else f'<a href="{file}">{title}</a>'
        for file, (title, _) in PAGES.items()
    ]
    links.append('<a href="https://github.com/xiaoyulics/wmtrace">GitHub ↗</a>')
    nav = '<nav id="wm-pages" aria-label="Watermark experiments">' + "".join(links) + "</nav>"
    html = path.read_text(encoding="utf-8").replace(
        "</head>", "<style>" + STYLE + "</style></head>", 1
    )
    html, count = re.subn(r"<body(?: [^>]*)?>", lambda m: m.group() + nav, html, count=1)
    if count != 1:
        raise ValueError(f"no document body in {page}")
    path.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    for page, (_, command) in PAGES.items():
        publish(page, command)
