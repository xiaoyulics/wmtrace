"""Build standalone demos and a small navigation row for the hosted edition."""

from pathlib import Path

from elsewhen import render, verify
from elsewhen.field import Field, bundled_paths

ROOT = Path("site")
PAGES = {"index.html": "Observatory", "panel.html": "All trials", "field.html": "Field study"}
STYLE = """
.elsewhere {display:flex;flex-wrap:wrap;align-items:center;gap:6px 20px;
    padding:10px 0;color:#536774;font-size:13px;border-bottom:1px solid #d7deda}
.elsewhere a {text-decoration:none;color:inherit}
.elsewhere a:last-child {margin-left:auto}
.elsewhere strong,.elsewhere a:hover {color:#006e69}
@media(max-width:580px){.elsewhere{font-size:12px;gap:5px 12px}}
"""


def write(page, html):
    links = [
        f'<strong aria-current="page">{title}</strong>'
        if file == page
        else f'<a href="{file}">{title}</a>'
        for file, title in PAGES.items()
    ]
    links.append('<a href="https://github.com/xiaoyulics/elsewhen">GitHub ↗</a>')
    nav = '<nav class="elsewhere" aria-label="Experiments">' + "".join(links) + "</nav>"
    html = html.replace("</style>", STYLE + "</style>", 1).replace(
        "</header>", "</header>" + nav, 1
    )
    (ROOT / page).write_text(html, encoding="utf-8")


if __name__ == "__main__":
    verify(full=True)
    ROOT.mkdir(exist_ok=True)
    write("index.html", render())
    write("panel.html", render(panel=True))
    write("field.html", Field(bundled_paths()).html())
