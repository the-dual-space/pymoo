"""Sphinx extension that writes ``llms.txt`` and fails the build if it would be wrong.

The index is generated from the toctree, so a new page can never be forgotten, and every link is checked against a
file that the build really wrote. This keeps the agent-facing entry point in sync with the documentation.
"""

from __future__ import annotations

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

Each page below is linked as Markdown (`.md`) when a source is published, otherwise as HTML. The Markdown pages are
the executable sources of the documentation: code cells are included, their outputs are not.
"""


def _description(app: Sphinx, docname: str) -> str:
    try:
        doctree = app.env.get_doctree(docname)
    except Exception:
        return ""
    for node in doctree.findall(nodes.meta):
        if node.get("name") == "description":
            return " ".join(node.get("content", "").split())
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
    n_pages, missing = 0, []

    for top, docs in _ordered_docs(app):
        heading = titles[top].astext() if top and top in titles else "Other"
        lines.append(f"\n## {heading}\n")
        for doc in docs:
            if doc in SKIP or doc not in titles or titles[doc].astext() == "<no title>":
                continue
            suffix = ".md" if (outdir / f"{doc}.md").exists() else ".html"
            if not (outdir / f"{doc}{suffix}").exists():
                missing.append(doc)
                continue
            description = _description(app, doc)
            entry = f"- [{titles[doc].astext()}]({base}{doc}{suffix})"
            lines.append(f"{entry}: {description}" if description else entry)
            n_pages += 1

    if missing:
        raise ExtensionError(f"llms.txt: pages without an output file: {', '.join(missing)}")

    (outdir / "llms.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("llms.txt: %d pages listed", n_pages)


def setup(app: Sphinx) -> dict[str, object]:
    app.connect("build-finished", build_llms_txt, priority=900)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
