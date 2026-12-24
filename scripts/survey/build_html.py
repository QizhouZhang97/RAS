"""Render the survey Markdown to a standalone HTML page with a fixed table of contents.

Usage: python3 build_html.py   (needs the `markdown` package)
"""

import base64
import re
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "ep_fault_tolerance_elastic_ep_survey.md"
DST = ROOT / "html" / "ep_fault_tolerance_elastic_ep_survey.html"

CSS = """
:root { --fg:#1f2328; --muted:#59636e; --line:#d1d9e0; --soft:#f6f8fa; --accent:#0969da; }
* { box-sizing: border-box; }
html { scroll-behavior: smooth; scroll-padding-top: 16px; }
body { margin:0; color:var(--fg); background:#fff; line-height:1.65;
  font: 16px/1.65 -apple-system, "Segoe UI", "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif; }
main { max-width: 980px; margin: 0 auto; padding: 32px 24px 80px; }
@media (min-width: 1280px) { main { margin-right: 320px; margin-left: auto; } }
@media (min-width: 1680px) { main { margin: 0 auto; } }
h1 { font-size: 1.9em; border-bottom:1px solid var(--line); padding-bottom:.3em; }
h2 { font-size: 1.5em; border-bottom:1px solid var(--line); padding-bottom:.3em; margin-top:2em; }
h3 { font-size: 1.2em; margin-top:1.6em; }
a { color: var(--accent); text-decoration: none; } a:hover { text-decoration: underline; }
img { max-width: 100%; height: auto; display:block; margin: 12px auto; }
code { background: var(--soft); padding: .15em .35em; border-radius: 4px; font-size: 85%;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
pre { background: var(--soft); padding: 14px 16px; border-radius: 6px; overflow-x: auto; }
pre code { background: none; padding: 0; font-size: 85%; }
.tablewrap { overflow-x: auto; margin: 12px 0; }
table { border-collapse: collapse; width: max-content; max-width: 100%; }
th, td { border:1px solid var(--line); padding: 6px 12px; vertical-align: top; }
th { background: var(--soft); text-align: left; }
tr:nth-child(even) td { background: #fafbfc; }
hr { border:0; border-top:1px solid var(--line); margin: 28px 0; }

nav#toc { position: fixed; right: 16px; top: 50%; transform: translateY(-50%);
  width: 280px; max-height: 80vh; overflow-y: auto; padding: 12px 14px;
  background:#fff; border:1px solid var(--line); border-radius: 8px;
  font-size: 13px; line-height: 1.45; box-shadow: 0 1px 4px rgba(31,35,40,.08); }
nav#toc .title { font-weight: 600; margin-bottom: 6px; }
nav#toc a { display:block; padding: 2px 6px; color: var(--muted); border-left: 2px solid transparent;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
nav#toc a.l2 { color: var(--fg); margin-top: 4px; font-weight: 600; }
nav#toc a.l3 { padding-left: 16px; }
nav#toc a.active { color: var(--accent); border-left-color: var(--accent); background: var(--soft); }
@media (max-width: 1279px) { nav#toc { display: none; } }
@media print { nav#toc { display: none; } main { margin: 0 auto; } }
"""

JS = """
const links = [...document.querySelectorAll('#toc a')];
const heads = links.map(a => document.getElementById(decodeURIComponent(a.hash.slice(1))));
function mark() {
  let cur = 0;
  for (let i = 0; i < heads.length; i++) {
    if (heads[i] && heads[i].getBoundingClientRect().top <= 80) cur = i;
  }
  links.forEach((a, i) => a.classList.toggle('active', i === cur));
  const el = links[cur], box = document.getElementById('toc');
  if (el.offsetTop < box.scrollTop || el.offsetTop > box.scrollTop + box.clientHeight - 30) {
    box.scrollTop = el.offsetTop - box.clientHeight / 2;
  }
}
addEventListener('scroll', mark, {passive: true});
mark();
"""


def github_slug(value: str, separator: str = "-") -> str:
    # Same anchors GitHub generates, so the links inside the document keep working.
    value = re.sub(r"[^\w\- ]", "", value.strip().lower())
    return value.replace(" ", separator)


def main() -> None:
    text = SRC.read_text(encoding="utf-8")
    # The in-body table of contents is replaced by the fixed sidebar.
    text = re.sub(r"\n## 目录\n.*?\n---\n", "\n", text, count=1, flags=re.S)

    md = markdown.Markdown(
        extensions=["tables", "fenced_code", "toc", "sane_lists"],
        extension_configs={"toc": {"slugify": github_slug}},
    )
    body = md.convert(text)
    body = body.replace("<table>", '<div class="tablewrap"><table>').replace(
        "</table>", "</table></div>"
    )

    # Inline the figures so the page is a single file that can be copied anywhere.
    def inline(match: re.Match) -> str:
        data = base64.b64encode((SRC.parent / match.group(1)).read_bytes()).decode()
        return f'src="data:image/svg+xml;base64,{data}"'

    body = re.sub(r'src="([^"]+\.svg)"', inline, body)

    items = []
    for level, anchor, inner in re.findall(r'<h([23]) id="([^"]+)">(.*?)</h\1>', body):
        label = re.sub(r"<[^>]+>", "", inner)
        items.append(f'<a class="l{level}" href="#{anchor}" title="{label}">{label}</a>')

    title = re.search(r"<h1[^>]*>(.*?)</h1>", body).group(1)
    html = (
        '<!doctype html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{title}</title>\n<style>{CSS}</style>\n</head>\n<body>\n"
        f'<nav id="toc"><div class="title">目录</div>\n' + "\n".join(items) + "\n</nav>\n"
        f"<main>\n{body}\n</main>\n<script>{JS}</script>\n</body>\n</html>\n"
    )
    DST.write_text(html, encoding="utf-8")
    print(f"wrote {DST.name}: {len(items)} toc entries, {len(html)} bytes")


if __name__ == "__main__":
    main()
