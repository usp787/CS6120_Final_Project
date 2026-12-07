"""Render docs/writeup.md to docs/writeup.pdf.

Markdown -> HTML with the `markdown` package, then a headless Edge or Chrome prints the page to PDF. The Mermaid diagram
is drawn by mermaid.js from a CDN, so the machine needs network access; offline, the diagram's source text is printed
instead. Links to files in the repository become plain paths, since they would not resolve inside the PDF.

    uv run --no-project --with markdown python scripts/build_writeup_pdf.py
    # or: pip install markdown && python scripts/build_writeup_pdf.py

Set BROWSER to the browser's executable if it isn't found automatically. docs/writeup.pdf is not tracked by git
(.gitignore ignores *.pdf).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

REPO = Path(__file__).resolve().parent.parent

CSS = """
@page { size: Letter; margin: 0.75in 0.8in 0.8in;
        @bottom-center { content: counter(page) " / " counter(pages); font: 8.5pt 'Segoe UI', Arial, sans-serif;
                         color: #777; } }
html { font: 10pt/1.38 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; color: #1d1d1f; }
body { margin: 0; }
h1 { font-size: 21pt; margin: 0 0 4pt; color: #0b3d63; }
h2 { font-size: 14pt; margin: 18pt 0 6pt; padding-bottom: 2pt; border-bottom: 1.5px solid #0b3d63; color: #0b3d63; }
h3 { font-size: 11.5pt; margin: 13pt 0 4pt; color: #1b4f72; }
h1, h2, h3 { break-after: avoid; }
p { margin: 0 0 7pt; }
body > p:nth-of-type(-n+5) { margin-bottom: 2pt; }
ul, ol { margin: 0 0 8pt; padding-left: 18pt; }
li { margin-bottom: 2pt; }
h2#references + ul { font-size: 9pt; }
a { color: #0b5ea8; text-decoration: none; }
code, .path { font-family: Consolas, 'Courier New', monospace; font-size: 8.8pt; background: #f2f4f7;
              padding: 0 2px; border-radius: 2px; overflow-wrap: anywhere; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 10pt; font-size: 8.8pt; break-inside: auto; }
tr { break-inside: avoid; }
th, td { border: 1px solid #c9d1da; padding: 2pt 5pt; text-align: left; vertical-align: top; }
th { background: #e8eef4; }
blockquote { margin: 4pt 0 8pt; padding: 4pt 10pt; border-left: 3px solid #9fb6cc; background: #f6f8fa;
             break-inside: avoid; }
blockquote p { margin: 0 0 4pt; }
pre.mermaid { text-align: center; background: none; margin: 6pt 0 10pt; break-inside: avoid; }
pre.mermaid svg { max-width: 100%; height: auto; }
"""

MERMAID = """<script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
<script>if (window.mermaid) mermaid.initialize({startOnLoad: true, theme: 'neutral',
  flowchart: {htmlLabels: true, useMaxWidth: true, nodeSpacing: 18, rankSpacing: 22, padding: 6},
  themeVariables: {fontSize: '15px'}});</script>"""


def to_html(md_text: str, title: str) -> str:
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists", "toc"])
    body = re.sub(r'<pre><code class="language-mermaid">(.*?)</code></pre>', r'<pre class="mermaid">\1</pre>', body,
                  flags=re.S)
    # repository-relative links -> plain paths
    body = re.sub(r'<a href="(?!https?:|mailto:|#)[^"]*">(.*?)</a>', r'<span class="path">\1</span>', body)
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>'
            f"<style>{CSS}</style></head><body>{body}{MERMAID}</body></html>")


def find_browser() -> str:
    candidates = [os.environ.get("BROWSER", ""),
                  r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                  r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                  r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                  "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"]
    candidates += [shutil.which(n) or "" for n in ("msedge", "google-chrome", "chromium", "chromium-browser")]
    for c in candidates:
        if c and Path(c).exists():
            return c
    sys.exit("No Edge or Chrome found; set BROWSER to its executable.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, default=REPO / "docs" / "writeup.md")
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "writeup.pdf")
    ap.add_argument("--keep-html", action="store_true", help="also write the HTML next to the PDF")
    args = ap.parse_args()

    md_text = args.src.read_text(encoding="utf-8")
    title = re.search(r"^# (.+)$", md_text, re.M).group(1).strip()
    html = to_html(md_text, title)
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "writeup.html"
        page.write_text(html, encoding="utf-8")
        if args.keep_html:
            args.out.with_suffix(".html").write_text(html, encoding="utf-8")
        out = args.out.resolve()
        cmd = [find_browser(), "--headless=new", "--disable-gpu", "--no-first-run", "--no-pdf-header-footer",
               f"--user-data-dir={Path(tmp) / 'profile'}", "--virtual-time-budget=20000",
               f"--print-to-pdf={out}", page.as_uri()]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
    if not out.exists() or out.stat().st_size == 0:
        sys.exit(f"The browser did not write {out}")
    print(f"Wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
