"""Sphinx extension for the agent-facing files of the documentation.

After the HTML build it writes

* ``<page>.md`` for every notebook page: clean Markdown with the executed outputs, replacing the raw jupytext source,
* ``llms.txt``: an index generated from the toctree, with the version and each page's description,
* ``llms-full.txt``: the pages in one file, with a size budget.

Everything is derived from the build, so a new page can never be forgotten, and the build fails if a listed page has
no output file. This keeps the agent-facing entry points in sync with the documentation.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.errors import ExtensionError
from sphinx.util import logging

logger = logging.getLogger(__name__)

SKIP = {"genindex", "search", "py-modindex"}

INTRO = """# pymoo {version}

> pymoo is an open-source Python framework for single- and multi-objective optimization. It provides state-of-the-art
> algorithms (NSGA-II, NSGA-III, MOEA/D, CMA-ES, ...), test problems, operators, performance indicators, visualization
> and multi-criteria decision making.

Install with `pip install -U pymoo` (Python 3.11+). The main entry point is
`from pymoo.optimize import minimize`. Algorithms live in `pymoo.algorithms.moo.*` and `pymoo.algorithms.soo.*`,
problems in `pymoo.problems`.

Each page below is linked as Markdown (`.md`) when one is available, otherwise as HTML. The Markdown pages contain the
text, the code and the text output of every example; figures are noted, not embedded.
"""


MAX_DESCRIPTION = 120
MAX_OUTPUT_LINES = 20
MAX_OUTPUT_CHARS = 1200

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
META_BLOCK = re.compile(r"^\.\. meta::\n(?:[ \t]+.*\n?)+", re.MULTILINE)
CITE = re.compile(r"<cite data-cite=\"([^\"]*)\"></cite>")
IMG = re.compile(r"<img[^>]*?src=\"([^\"]*)\"[^>]*>")
DIV = re.compile(r"</?div[^>]*>")


def _text(value: str | list[str]) -> str:
    return value if isinstance(value, str) else "".join(value)


def _clip(text: str) -> str:
    text = ANSI.sub("", text).rstrip()
    lines = text.splitlines()
    if len(lines) > MAX_OUTPUT_LINES:
        lines = [*lines[:MAX_OUTPUT_LINES], f"... ({len(lines) - MAX_OUTPUT_LINES} more lines)"]
    text = "\n".join(lines)
    return text if len(text) <= MAX_OUTPUT_CHARS else text[:MAX_OUTPUT_CHARS] + "\n... (truncated)"


def _markdown_cell(source: str) -> str:
    source = META_BLOCK.sub("", source)
    source = CITE.sub(lambda m: f"[{m.group(1)}]", source)
    source = IMG.sub(lambda m: f"![figure]({m.group(1)})", source)
    return DIV.sub("", source).strip()


def _outputs(cell: dict) -> list[str]:
    blocks, n_figures = [], 0
    for out in cell.get("outputs", []):
        kind = out.get("output_type")
        if kind == "stream":
            text = _text(out.get("text", ""))
        elif kind in ("execute_result", "display_data"):
            data = out.get("data", {})
            has_image = "image/png" in data or "image/svg+xml" in data
            n_figures += has_image
            text = "" if has_image else _text(data.get("text/plain", ""))
        else:
            continue
        if text.strip():
            blocks.append("Output:\n\n```text\n" + _clip(text) + "\n```")
    if n_figures:
        blocks.append(f"[{n_figures} figure(s) omitted, see the HTML page]")
    return blocks


def notebook_to_markdown(path: Path, title: str, url: str) -> str:
    """Markdown of an executed notebook: prose, code and text outputs. Figures are noted, not embedded."""
    cells = json.loads(path.read_text(encoding="utf-8")).get("cells", [])
    parts = [f"<!-- {title}: {url} -->"]
    for cell in cells:
        source = _text(cell.get("source", ""))
        if cell["cell_type"] == "markdown":
            part = _markdown_cell(source)
            if part:
                parts.append(part)
        elif cell["cell_type"] == "code" and source.strip():
            parts.append("```python\n" + source.rstrip() + "\n```")
            parts.extend(_outputs(cell))
    return "\n\n".join(parts) + "\n"


def _description(app: Sphinx, docname: str) -> str:
    try:
        doctree = app.env.get_doctree(docname)
    except (OSError, KeyError):
        return ""
    for node in doctree.findall(nodes.meta):
        if node.get("name") == "description":
            text = " ".join(node.get("content", "").split())
            if len(text) > MAX_DESCRIPTION:
                text = text[:MAX_DESCRIPTION].rsplit(" ", 1)[0].rstrip(",.;:") + " ..."
            return text
    return ""


def _ordered_docs(app: Sphinx) -> list[tuple[str, list[str]]]:
    """Top-level sections in toctree order, each with its pages in toctree order."""
    env = app.env
    seen: set[str] = set()

    def walk(doc: str) -> list[str]:
        out = []
        for child in env.toctree_includes.get(doc, []):
            if child in seen or child not in env.found_docs:
                continue
            seen.add(child)
            out.append(child)
            out.extend(walk(child))
        return out

    root = app.config.root_doc
    seen.add(root)
    sections = []
    for top in env.toctree_includes.get(root, []):
        if top in seen or top not in env.found_docs:
            continue
        seen.add(top)
        sections.append((top, [top, *walk(top)]))

    rest = sorted(d for d in env.found_docs if d not in seen and d not in SKIP)
    if rest:
        sections.append(("", rest))
    return sections


def build_llms_txt(app: Sphinx, exception: Exception | None) -> None:
    if exception is not None or app.builder.format != "html":
        return

    base = (app.config.html_baseurl or "").rstrip("/") + "/"
    outdir = Path(app.outdir)
    titles = app.env.titles

    lines = [INTRO.format(version=app.config.release)]
    full = [f"# pymoo {app.config.release}: documentation in one file\n"]
    n_pages, missing = 0, []

    for top, docs in _ordered_docs(app):
        heading = titles[top].astext() if top and top in titles else "Other"
        lines.append(f"\n## {heading}\n")
        for doc in docs:
            if doc in SKIP or doc not in titles or titles[doc].astext() == "<no title>":
                continue
            title = titles[doc].astext()

            notebook = outdir / f"{doc}.ipynb"
            if notebook.exists():
                markdown = notebook_to_markdown(notebook, title, f"{base}{doc}.html")
                (outdir / f"{doc}.md").write_text(markdown, encoding="utf-8")
                if doc.split("/")[0] in app.config.llms_full_sections:
                    full.append(f"\n\n---\n\n{markdown}")

            suffix = ".md" if (outdir / f"{doc}.md").exists() else ".html"
            if not (outdir / f"{doc}{suffix}").exists():
                missing.append(doc)
                continue
            description = _description(app, doc)
            link = f"- [{title}]({base}{doc}{suffix})"
            lines.append(f"{link}: {description}" if description else link)
            n_pages += 1

    if missing:
        raise ExtensionError(f"llms.txt: pages without an output file: {', '.join(missing)}")

    lines.append(f"\nThe core pages in one file: {base}llms-full.txt")
    (outdir / "llms.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (outdir / "llms-full.txt").write_text("".join(full), encoding="utf-8")
    kb = lambda name: (outdir / name).stat().st_size // 1024
    logger.info("llms.txt: %d pages (%d KB); llms-full.txt: %d KB", n_pages, kb("llms.txt"), kb("llms-full.txt"))


def setup(app: Sphinx) -> dict[str, object]:
    app.add_config_value("llms_full_sections", ["getting_started", "interface", "customization"], "html")
    app.connect("build-finished", build_llms_txt, priority=900)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
