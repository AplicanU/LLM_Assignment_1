"""Export Assignment_1B.ipynb to HTML with CSS fixes so no table or code line is cut off.

The default JupyterLab template lets wide tables (e.g. long URLs) and long code lines run
past the page edge, where they are hidden unless you scroll each output sideways. This
script runs nbconvert, then injects CSS that wraps long cells/code and keeps tables inside
the page. It also hides Colab's interactive-table buttons, which do nothing outside Colab.

Usage:  python scripts/export_html.py   ->  Assignment_1B.html
        (needs nbconvert: `uv run --with nbconvert python scripts/export_html.py`)
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "Assignment_1B.ipynb"
HTML = NB.with_suffix(".html")

FIX_CSS = """
<style id="a1b-export-fixes">
/* outputs: keep tables inside the page; wrap long words/URLs instead of clipping */
.jp-OutputArea-output { overflow-x: visible !important; max-width: 100%; }
.jp-RenderedHTMLCommon table { table-layout: auto !important; max-width: 100%; }
.jp-RenderedHTMLCommon td, .jp-RenderedHTMLCommon th { overflow-wrap: break-word; word-break: normal; }
.jp-RenderedHTMLCommon th { white-space: normal; }
.colab-df-container { display: block !important; }
.colab-df-buttons, .colab-df-convert, .colab-df-generate, .colab-df-quickchart,
.colab-df-spinner { display: none !important; }
/* code cells and text outputs: wrap long lines instead of hiding them */
.jp-InputArea-editor pre, .highlight pre, .jp-OutputArea-output pre {
  white-space: pre-wrap !important; overflow-wrap: anywhere; }
/* markdown tables: same wrapping */
.jp-RenderedMarkdown table { max-width: 100%; }
@media print {
  .jp-OutputArea-output, .jp-Cell { overflow: visible !important; }
  tr, img { page-break-inside: avoid; }
}
</style>
"""


LONG_TOKEN = re.compile(r"[^\s<>]{26,}")


def add_break_points(html: str) -> str:
    # In table cells, let long unbroken tokens (URLs, file names) wrap after / _ . - characters,
    # so wide tables fit the page without splitting numbers or short words.
    def cell(m: re.Match) -> str:
        body = LONG_TOKEN.sub(lambda t: re.sub(r"([/_.\-])(?=.)", r"\1<wbr>", t.group(0)), m.group(2))
        return m.group(1) + body + m.group(3)
    html = re.sub(r"(<td[^>]*>)([^<]*)(</td>)", cell, html)
    # column headers such as pages_removed: allow a break after each underscore
    return re.sub(r"(<th[^>]*>)([^<]*)(</th>)",
                  lambda m: m.group(1) + re.sub(r"_(?=.)", "_<wbr>", m.group(2)) + m.group(3), html)


def main() -> None:
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", str(NB)], check=True)
    html = HTML.read_text(encoding="utf-8")
    if 'id="a1b-export-fixes"' not in html:
        html = add_break_points(html).replace("</head>", FIX_CSS + "</head>", 1)
    HTML.write_text(html, encoding="utf-8")
    print(f"wrote {HTML} with layout fixes")


if __name__ == "__main__":
    main()
