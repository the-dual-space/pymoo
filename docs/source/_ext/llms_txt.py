"""Sphinx extension for the agent-facing files of the documentation.

After the HTML build it writes, from the built pages and the executed notebooks:

* ``<page>.md`` for every page: clean Markdown with code, text output, API signatures and docstrings, tables,
  resolved citations and absolute links, replacing the raw jupytext source,
* ``llms.txt``: an index generated from the toctree, with the version and a unique description per page,
* ``llms-core.txt``, ``llms-<section>.txt`` and ``llms-full.txt``: the pages combined for bulk context, from a
  curated starting point over one file per area to everything, each with its size in ``llms.txt``.

Everything is derived from the build, so a new page can never be forgotten. The HTML is already written when this runs,
so a problem here is reported as a warning and never breaks the HTML build.
"""

from __future__ import annotations

import csv
import importlib
import inspect
import io
import json
import re
import textwrap
from collections import Counter
from pathlib import Path
from urllib.parse import urljoin

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.util import logging

logger = logging.getLogger(__name__)

SKIP = {"genindex", "search", "py-modindex"}

INTRO = """# pymoo {version}

> pymoo is an open-source Python framework for single- and multi-objective optimization. It provides state-of-the-art
> algorithms (NSGA-II, NSGA-III, MOEA/D, CMA-ES, ...), test problems, operators, performance indicators, visualization
> and multi-criteria decision making.

Install: `pip install -U pymoo` (Python 3.11+). Extras: `pymoo[visualization]` (animation and video),
`pymoo[parallelization]` (joblib, dask, ray), `pymoo[full]` (everything optional).
Main entry point: `from pymoo.optimize import minimize`. Algorithms live in `pymoo.algorithms.moo.*` and
`pymoo.algorithms.soo.*`, problems in `pymoo.problems`, indicators in `pymoo.indicators`.

Each page below is linked as Markdown when one is available, otherwise as HTML. The Markdown pages contain the text,
the code, the text output of every example and the API signatures; figures are noted, not embedded.
"""

MAX_DESCRIPTION = 160
MAX_OUTPUT_LINES = 20
MAX_OUTPUT_CHARS = 1200
MAX_DOCSTRING_CHARS = 2500
MAX_SIGNATURE_CHARS = 700

OBJECT_REPR = re.compile(r"^\s*<[\w.]+ (?:object )?at 0x[0-9a-f]+>\s*$")
MEMORY_ADDRESS = re.compile(r" at 0x[0-9a-f]+")
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
META_BLOCK = re.compile(r"^\.\. meta::\n(?:[ \t]+.*\n?)+", re.MULTILINE)
CITE_TEXT = re.compile(r"<cite[^>]*>(.+?)</cite>", re.DOTALL)
CITE = re.compile(r"<cite data-cite=\"([^\"]*)\"></cite>")
IMG = re.compile(r"<img[^>]*?src=\"([^\"]*)\"[^>]*>")
DIV = re.compile(r"</?div[^>]*>")
LATEX_SPACER = re.compile(r"\\\\\s*\[[^\]\n]{1,8}\]")
MD_LINK = re.compile(r"(!?\[[^\]]*\])\(([^)\s]+)\)")
RST_LINK = re.compile(r"`([^`<]+?)\s*<([^>`]+)>`__?")
RST_REF = re.compile(r":(ref|doc|class|func|meth|mod|attr|obj|py:class|py:func):`(?:([^`<]+?)\s*<[^>`]+>|([^`]+))`")
RST_CITE = re.compile(r":cite:`([^`]+)`")
TILDE_REF = re.compile(r"`~?([\w.]+)`")
DEFAULT_REPR = re.compile(r" object at 0x[0-9a-f]+>")
RST_MATH = re.compile(r":math:`([^`]+)`")
RST_LITERAL = re.compile(r"``([^`]+)``")
DIRECTIVE = re.compile(r"^(\s*)\.\. ([\w:-]+)::\s*(.*)$")
LABEL = re.compile(r"^\s*\.\. _[^:]+:\s*$")
UNDERLINE = re.compile(r"^([=\-~^\"#*])\1{3,}\s*$")
ADMONITIONS = {"note", "tip", "warning", "important", "hint", "caution", "attention", "danger", "seealso"}
CODE_DIRECTIVES = {"code", "code-block", "sourcecode", "highlight"}
API_DIRECTIVES = {"autoclass", "autofunction"}

_BIB_CACHE: dict[str, object] = {}


# --------------------------------------------------------------------------------------------------------------------
# text helpers
# --------------------------------------------------------------------------------------------------------------------


def _text(value: str | list[str]) -> str:
    return value if isinstance(value, str) else "".join(value)


def _clip(text: str) -> str:
    text = ANSI.sub("", text).rstrip()
    lines = text.splitlines()
    if len(lines) > MAX_OUTPUT_LINES:
        lines = [*lines[:MAX_OUTPUT_LINES], f"... ({len(lines) - MAX_OUTPUT_LINES} more lines)"]
    text = "\n".join(lines)
    return text if len(text) <= MAX_OUTPUT_CHARS else text[:MAX_OUTPUT_CHARS] + "\n... (truncated)"


def _role(match: re.Match[str]) -> str:
    """`:ref:` and `:doc:` become their plain title, code roles become inline code with the short name."""
    label = match.group(2) or match.group(3)
    if match.group(1) in ("ref", "doc"):
        return label
    return f"`{label.lstrip('~').rsplit('.', 1)[-1]}`"


def _inline_rst(text: str) -> str:
    """Role and link syntax of reStructuredText as plain Markdown."""
    text = RST_LINK.sub(lambda m: f"[{m.group(1).strip()}]({m.group(2)})", text)
    text = RST_REF.sub(_role, text)
    text = RST_CITE.sub(lambda m: "[" + m.group(1) + "]", text)
    text = TILDE_REF.sub(lambda m: f"`{m.group(1).rsplit('.', 1)[-1]}`" if "." in m.group(1) else m.group(0), text)
    text = RST_MATH.sub(lambda m: f"${m.group(1)}$", text)
    return RST_LITERAL.sub(lambda m: f"`{m.group(1)}`", text)


def _fix_links(text: str, page_url: str) -> str:
    """Absolute links, and `.ipynb` targets (which do not exist on the site) pointing to the Markdown page."""

    def fix(match: re.Match[str]) -> str:
        label, target = match.group(1), match.group(2)
        if re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
            return match.group(0)
        path, _, anchor = target.partition("#")
        for suffix in (".ipynb", ".rst"):
            if path.endswith(suffix):
                path = path[: -len(suffix)] + ".md"
        return f"{label}({urljoin(page_url, path)}{'#' + anchor if anchor else ''})"

    return MD_LINK.sub(fix, text)


# --------------------------------------------------------------------------------------------------------------------
# API directives: signature and docstring from the imported object
# --------------------------------------------------------------------------------------------------------------------


def _import(path: str) -> object | None:
    parts = path.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        try:
            for name in parts[i:]:
                obj = getattr(obj, name)
        except AttributeError:
            return None
        return obj
    return None


def _signature(name: str, obj: object) -> str:
    """The call signature, with object defaults shown as `Class(...)` instead of their memory address."""
    try:
        signature = inspect.signature(obj)
    except (TypeError, ValueError):
        return name
    params = []
    for param in signature.parameters.values():
        if param.name in ("self", "cls"):
            continue
        text = param.name
        if param.default is not inspect.Parameter.empty:
            default = repr(param.default)
            if inspect.isfunction(param.default):
                default = param.default.__name__
            elif DEFAULT_REPR.search(default):
                default = f"{type(param.default).__name__}(...)"
            text += f"={default[:60]}"
        params.append(text)
    result = f"{name}({', '.join(params)})"
    return result if len(result) <= MAX_SIGNATURE_CHARS else result[:MAX_SIGNATURE_CHARS] + " ..."


def _api(path: str) -> str:
    obj = _import(path.strip())
    if obj is None:
        return f"`{path.strip()}`"

    name = path.strip().rsplit(".", 1)[-1]
    doc = inspect.getdoc(obj) or ""
    if inspect.isclass(obj) and "Args:" not in doc and "Parameters" not in doc:
        init_doc = inspect.getdoc(obj.__init__) or ""
        lines = init_doc.splitlines()
        if lines and lines[0].startswith("__init__("):
            init_doc = inspect.cleandoc("\n".join(lines[1:]))
        if init_doc and "Initialize self" not in init_doc:
            doc = f"{doc}\n\n{init_doc}".strip()
    doc = _inline_rst(inspect.cleandoc(doc))
    if len(doc) > MAX_DOCSTRING_CHARS:
        doc = doc[:MAX_DOCSTRING_CHARS].rsplit("\n", 1)[0] + "\n..."

    kind = "class" if inspect.isclass(obj) else "function"
    return f"**`{path.strip()}`** ({kind})\n\n```python\n{_signature(name, obj)}\n```\n\n{doc}".rstrip()


# --------------------------------------------------------------------------------------------------------------------
# reStructuredText (raw cells and .rst pages) as Markdown
# --------------------------------------------------------------------------------------------------------------------


def _block(lines: list[str], start: int, indent: int) -> tuple[list[str], int]:
    """The lines that belong to the directive at `start`: blank or indented deeper than `indent`."""
    body, i = [], start + 1
    while i < len(lines):
        line = lines[i]
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        body.append(line)
        i += 1
    while body and not body[-1].strip():
        body.pop()
    return body, i


def _table(argument: str, body: list[str], srcdir: Path) -> str:
    options, rows, in_rows = {}, [], False
    for line in body:
        stripped = line.strip()
        if not in_rows and stripped.startswith(":") and ":" in stripped[1:]:
            key, _, value = stripped[1:].partition(":")
            options[key] = value.strip()
        elif stripped:
            in_rows = True
            rows.append(stripped)
        elif in_rows:
            continue

    if "file" in options:
        path = srcdir / options["file"]
        text = path.read_text(encoding="utf-8") if path.exists() else ""
    else:
        text = "\n".join(rows)

    data = list(csv.reader(io.StringIO(text), skipinitialspace=True))
    if "header" in options:
        header = next(csv.reader(io.StringIO(options["header"]), skipinitialspace=True), [])
    elif data:
        header, data = data[0], data[1:]
    else:
        return ""
    if not data:
        return ""

    def cell(value: str) -> str:
        return _inline_rst(" ".join(value.split())).replace("|", "\\|")

    out = [f"**{argument}**\n"] if argument else []
    out.append("| " + " | ".join(cell(h) for h in header) + " |")
    out.append("|" + "---|" * len(header))
    for row in data:
        row = (row + [""] * len(header))[: len(header)]
        out.append("| " + " | ".join(cell(c) for c in row) + " |")
    return "\n".join(out)


def rst_to_markdown(text: str, srcdir: Path, is_page: bool = False) -> str:
    """Markdown for the supported parts of reStructuredText. Unsupported directives are dropped."""
    lines = text.expandtabs(4).splitlines()
    out: list[str] = []
    heading_chars: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]

        if LABEL.match(line):
            i += 1
            continue

        match = DIRECTIVE.match(line)
        if match:
            indent, name, argument = len(match.group(1)), match.group(2), match.group(3).strip()
            body, i = _block(lines, i, indent)
            body_text = textwrap.dedent("\n".join(body)).strip("\n")

            if name in CODE_DIRECTIVES and name != "highlight":
                code = "\n".join(line for line in textwrap.dedent("\n".join(body)).splitlines())
                code = "\n".join(c for c in code.splitlines() if not c.strip().startswith(":")).strip("\n")
                out.append(f"```{argument or ''}\n{code}\n```")
            elif name in API_DIRECTIVES:
                out.append(_api(argument))
            elif name == "csv-table":
                table = _table(argument, textwrap.dedent("\n".join(body)).splitlines(), srcdir)
                if table:
                    out.append(table)
            elif name == "admonition" or name in ADMONITIONS:
                label = argument if name == "admonition" else name.capitalize()
                body_text = re.sub(r"\A(?:[ \t]*:[\w-]+:.*\n)+", "", body_text)
                inner = rst_to_markdown(body_text, srcdir)
                if name != "admonition" and argument:
                    inner = f"{argument}\n\n{inner}".strip()
                quoted = "\n".join(f"> {row}" if row else ">" for row in inner.splitlines())
                out.append(f"> **{label}**\n>\n{quoted}")
            elif name == "math":
                out.append("$$\n" + (body_text or argument) + "\n$$")
            continue

        if (
            is_page
            and i + 1 < len(lines)
            and line.strip()
            and UNDERLINE.match(lines[i + 1])
            and len(lines[i + 1].strip()) >= len(line.strip()) - 1
        ):
            char = lines[i + 1].strip()[0]
            if char not in heading_chars:
                heading_chars.append(char)
            out.append("#" * (heading_chars.index(char) + 1) + " " + _inline_rst(line.strip()))
            i += 2
            continue

        if line.rstrip().endswith("::") and not line.lstrip().startswith(".."):
            body, j = _block(lines, i, len(line) - len(line.lstrip()))
            if any(row.strip() for row in body):
                lead = line.rstrip()[:-2].rstrip()
                if lead:
                    out.append(_inline_rst(lead + ":"))
                out.append("```\n" + textwrap.dedent("\n".join(body)).strip("\n") + "\n```")
                i = j
                continue

        out.append(_inline_rst(line))
        i += 1

    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


# --------------------------------------------------------------------------------------------------------------------
# citations
# --------------------------------------------------------------------------------------------------------------------


def _bibliography(path: Path) -> object | None:
    key = str(path)
    if key not in _BIB_CACHE:
        try:
            from pybtex.database import parse_file

            _BIB_CACHE[key] = parse_file(str(path))
        except Exception as exc:  # noqa: BLE001 - a bad bib file must not break the HTML build
            logger.warning("llms.txt: cannot read %s (%s)", path, exc)
            _BIB_CACHE[key] = None
    return _BIB_CACHE[key]


def _reference(key: str, bib: object) -> str | None:
    entry = bib.entries.get(key) if bib is not None else None
    if entry is None:
        return None

    def clean(value: str) -> str:
        return re.sub(r"[{}]", "", value).strip()

    people = entry.persons.get("author", [])
    names = [clean(" ".join(p.last_names)) for p in people[:3]]
    authors = ", ".join(names) + (" et al." if len(people) > 3 else "")
    fields = entry.fields
    venue = fields.get("journal") or fields.get("booktitle") or fields.get("publisher") or ""
    parts = [
        authors,
        f"({clean(fields.get('year', ''))})" if fields.get("year") else "",
        clean(fields.get("title", "")),
        clean(venue),
    ]
    text = " ".join(p for p in parts if p)
    if fields.get("doi"):
        text += f" https://doi.org/{fields['doi']}"
    return f"- [{key}] {text}"


# --------------------------------------------------------------------------------------------------------------------
# notebooks
# --------------------------------------------------------------------------------------------------------------------


def _markdown_cell(source: str, cited: set[str]) -> str:
    source = META_BLOCK.sub("", source)

    def cite(match: re.Match[str]) -> str:
        keys = [k.strip() for k in match.group(1).split(",") if k.strip()]
        cited.update(keys)
        return "[" + ", ".join(keys) + "]"

    source = CITE.sub(cite, source)
    source = CITE_TEXT.sub(lambda m: m.group(1).strip(), source)
    source = IMG.sub(lambda m: f"![figure]({m.group(1)})", source)
    source = LATEX_SPACER.sub(r"\\\\", source)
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
        is_repr = bool(OBJECT_REPR.match(text))
        text = MEMORY_ADDRESS.sub("", text)
        if text.strip() and not is_repr:
            blocks.append("Output:\n\n```text\n" + _clip(text) + "\n```")
    if n_figures:
        last = [row for row in _text(cell.get("source", "")).splitlines() if row.strip()]
        hint = f", produced by `{last[-1].strip()[:80]}`" if last else ""
        blocks.append(f"[{n_figures} figure(s) omitted{hint}; see the HTML page]")
    return blocks


def notebook_to_markdown(path: Path, title: str, url: str, srcdir: Path, bib: object | None = None) -> str:
    """Markdown of an executed notebook: prose, code, API docs, tables and text outputs. Figures are noted."""
    cells = json.loads(path.read_text(encoding="utf-8")).get("cells", [])
    parts, cited = [f"<!-- {title}: {url} -->"], set()
    for cell in cells:
        source = _text(cell.get("source", ""))
        kind = cell["cell_type"]
        if kind == "markdown":
            part = _markdown_cell(source, cited)
        elif kind == "raw":
            mime = cell.get("metadata", {}).get("raw_mimetype", "")
            part = rst_to_markdown(source, srcdir) if "restructuredtext" in mime or not mime else ""
        elif kind == "code" and source.strip():
            parts.append("```python\n" + source.rstrip() + "\n```")
            parts.extend(_outputs(cell))
            continue
        else:
            continue
        if part:
            parts.append(part)

    references = [ref for key in sorted(cited) if (ref := _reference(key, bib))]
    if references:
        parts.append("## References\n\n" + "\n".join(references))
    return _fix_links("\n\n".join(parts), url) + "\n"


def page_to_markdown(source: Path, title: str, url: str, srcdir: Path) -> str:
    """Markdown of a page that only exists as reStructuredText, such as the API reference."""
    body = rst_to_markdown(source.read_text(encoding="utf-8"), srcdir, is_page=True)
    return _fix_links(f"<!-- {title}: {url} -->\n\n{body}\n", url)


# --------------------------------------------------------------------------------------------------------------------
# descriptions and ordering
# --------------------------------------------------------------------------------------------------------------------


def _shorten(text: str) -> str:
    """The first sentence if it fits, otherwise the start cut at a word boundary."""
    text = " ".join(text.split())
    sentence = re.match(r"(.+?[.!?])(?:\s|$)", text)
    if sentence and 30 <= len(sentence.group(1)) <= MAX_DESCRIPTION:
        return sentence.group(1)
    if len(text) > MAX_DESCRIPTION:
        text = text[:MAX_DESCRIPTION].rsplit(" ", 1)[0].rstrip(",.;:") + " ..."
    return text


def _meta_description(app: Sphinx, docname: str) -> str:
    try:
        doctree = app.env.get_doctree(docname)
    except (OSError, KeyError):
        return ""
    for node in doctree.findall(nodes.meta):
        if node.get("name") == "description":
            return " ".join(node.get("content", "").split())
    return ""


def _first_paragraph(markdown: str) -> str:
    for block in re.split(r"\n\s*\n", markdown):
        block = block.strip()
        if not block or block[0] in "#`<|>!-" or block.startswith(("$$", "[", "**")):
            continue
        text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", block)
        text = " ".join(re.sub(r"[*_`$]", "", text).split())
        words = text.split()
        prose = len(words) >= 6 and sum(w.strip(",.;:()'\"-").isalpha() for w in words) / len(words) >= 0.6
        if prose and "\\" not in text and not text.endswith((":", " by", " is", " are")):
            return _shorten(text)
    return ""


def _is_usable(description: str, counts: Counter) -> bool:
    return bool(description) and counts[description] == 1 and not re.search(r"\.ipynb|::| import |<[a-z/]", description)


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


# --------------------------------------------------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------------------------------------------------


def _excerpt(markdown: str, limit: int, url: str) -> str:
    """The start of a page, cut at a paragraph boundary outside a code block, with a link to the full page."""
    if len(markdown) <= limit:
        return markdown
    cut = markdown[:limit]
    cut = cut[: cut.rfind("\n\n")] if "\n\n" in cut else cut
    if cut.count("```") % 2:
        cut = cut[: cut.rfind("```")].rstrip()
    return f"{cut.rstrip()}\n\n[Excerpt. Full page with the rest of the text, code and API: {url}]\n"


def _children_list(app: Sphinx, doc: str, base: str) -> str:
    children = [c for c in app.env.toctree_includes.get(doc, []) if c in app.env.titles]
    if not children:
        return ""
    rows = [f"- [{app.env.titles[c].astext()}]({base}{c}.md)" for c in children]
    return "## Pages\n\n" + "\n".join(rows)


def _write_pages(app: Sphinx, base: str) -> dict[str, str]:
    """Write `<page>.md` for every page and return their Markdown by docname."""
    outdir, srcdir = Path(app.outdir), Path(app.srcdir)
    bib = None
    for name in app.config.bibtex_bibfiles if hasattr(app.config, "bibtex_bibfiles") else []:
        bib = _bibliography(srcdir / name)

    pages: dict[str, str] = {}
    for doc, title_node in app.env.titles.items():
        title = title_node.astext()
        if doc in SKIP or doc == app.config.root_doc or title == "<no title>":
            continue
        url = f"{base}{doc}.html"
        notebook = outdir / f"{doc}.ipynb"
        try:
            if notebook.exists():
                markdown = notebook_to_markdown(notebook, title, url, (srcdir / doc).parent, bib)
            elif Path(app.env.doc2path(doc)).suffix == ".rst":
                markdown = page_to_markdown(Path(app.env.doc2path(doc)), title, url, (srcdir / doc).parent)
            else:
                continue
            if len(re.sub(r"<!--.*?-->|^#.*$|\s+", "", markdown, flags=re.MULTILINE)) < 400:
                children = _children_list(app, doc, base)
                if children:
                    markdown = markdown.rstrip() + "\n\n" + children + "\n"
        except Exception as exc:  # noqa: BLE001 - never break the HTML build for an agent file
            logger.warning("llms.txt: could not convert %s (%s: %s)", doc, type(exc).__name__, exc)
            continue
        (outdir / f"{doc}.md").write_text(markdown, encoding="utf-8")
        pages[doc] = markdown
    return pages


def add_head_links(app: Sphinx, pagename: str, templatename: str, context: dict, doctree: object) -> None:
    """Make the agent files discoverable from every page and describe the project on the homepage."""
    if app.builder.format != "html":
        return
    base = (app.config.html_baseurl or "").rstrip("/") + "/"
    tags = [f'<link rel="alternate" type="text/plain" title="llms.txt" href="{base}llms.txt" />']
    title = app.env.titles.get(pagename)
    if pagename != app.config.root_doc and pagename not in SKIP and title and title.astext() != "<no title>":
        tags.append(
            f'<link rel="alternate" type="text/markdown" title="Markdown version" href="{base}{pagename}.md" />'
        )

    if pagename == app.config.root_doc:
        context["pageurl"] = base
        context["metatags"] = context.get("metatags", "").replace(f"{base}index.html", base)
        data = {
            "@context": "https://schema.org",
            "@type": "SoftwareSourceCode",
            "name": "pymoo",
            "description": "Multi-objective optimization in Python: algorithms, test problems, operators, "
            "performance indicators, visualization and decision making.",
            "url": base,
            "codeRepository": "https://github.com/the-dual-space/pymoo",
            "programmingLanguage": "Python",
            "license": "https://www.apache.org/licenses/LICENSE-2.0",
            "version": str(app.config.release),
        }
        tags.append('<script type="application/ld+json">' + json.dumps(data) + "</script>")
    context["metatags"] = context.get("metatags", "") + "\n    " + "\n    ".join(tags)


def build_llms_txt(app: Sphinx, exception: Exception | None) -> None:
    if exception is not None or app.builder.format != "html":
        return
    try:
        _build(app)
    except Exception as exc:  # noqa: BLE001 - the HTML is already written, report and go on
        logger.warning("llms.txt: not generated (%s: %s)", type(exc).__name__, exc)


def _build(app: Sphinx) -> None:
    base = (app.config.html_baseurl or "").rstrip("/") + "/"
    outdir = Path(app.outdir)
    titles = app.env.titles

    pages = _write_pages(app, base)

    metas = {doc: _meta_description(app, doc) for doc in titles}
    counts = Counter(metas.values())

    def describe(doc: str) -> str:
        if _is_usable(metas.get(doc, ""), counts):
            return _shorten(metas[doc])
        return _first_paragraph(pages.get(doc, ""))

    lines = [INTRO.format(version=app.config.release)]
    featured = [d for d in app.config.llms_featured if d in titles]
    if featured:
        lines.append("\n## Start here\n")
        for doc in featured:
            entry = f"- [{titles[doc].astext()}]({base}{doc}.md)"
            lines.append(f"{entry}: {describe(doc)}" if describe(doc) else entry)

    listing_at = len(lines)
    n_pages, missing, optional_entries = 0, [], []
    for top, docs in _ordered_docs(app):
        entries = []
        for doc in docs:
            if doc in SKIP or doc not in titles or titles[doc].astext() == "<no title>":
                continue
            suffix = ".md" if (outdir / f"{doc}.md").exists() else ".html"
            if not (outdir / f"{doc}{suffix}").exists():
                missing.append(doc)
                continue
            link = f"- [{titles[doc].astext()}]({base}{doc}{suffix})"
            description = describe(doc)
            entries.append(f"{link}: {description}" if description else link)
        if entries and top.split("/")[0] in app.config.llms_optional:
            optional_entries.extend(entries)
            n_pages += len(entries)
        elif entries:
            lines.append(f"\n## {titles[top].astext() if top and top in titles else 'Other'}\n")
            lines.extend(entries)
            n_pages += len(entries)

    if missing:
        logger.warning("llms.txt: pages without an output file: %s", ", ".join(missing))

    def combine(docs: list[str], title: str, note: str) -> str:
        head = f"# pymoo {app.config.release}: {title}\n\n{note} Index of all pages: {base}llms.txt\n"
        return head + "".join(f"\n\n---\n\n{pages[d]}" for d in docs if d in pages)

    def parts(stem: str, docs: list[str], title: str, note: str) -> dict[str, str]:
        """Numbered parts of about `llms_part_chars` characters, cut between pages, linking to each other."""
        chunks: list[list[str]] = [[]]
        size = 0
        for doc in docs:
            if chunks[-1] and size + len(pages[doc]) > app.config.llms_part_chars:
                chunks.append([])
                size = 0
            chunks[-1].append(doc)
            size += len(pages[doc])
        if len(chunks) > 1 and sum(len(pages[d]) for d in chunks[-1]) < app.config.llms_part_chars // 4:
            chunks[-2].extend(chunks.pop())
        result = {}
        for i, chunk in enumerate(chunks, 1):
            name = f"{stem}-{i}.txt"
            prev = f" Previous: {base}{stem}-{i - 1}.txt." if i > 1 else ""
            nxt = f" Next: {base}{stem}-{i + 1}.txt." if i < len(chunks) else " This is the last part."
            text = combine(chunk, f"{title}, part {i} of {len(chunks)}", note + prev + nxt)
            end = (
                f"Next part: {base}{stem}-{i + 1}.txt"
                if i < len(chunks)
                else "This was the last part. Index of all pages: " + base + "llms.txt"
            )
            result[name] = f"{text}\n\n---\n\nEnd of part {i} of {len(chunks)}. {end}\n"
        return result

    ordered = [(top, [d for d in docs if d in pages]) for top, docs in _ordered_docs(app)]
    all_docs = [d for _, docs in ordered for d in docs]

    # llms-core.txt: the pages to read first in full, plus excerpts of many more with a link to the full page
    for doc in app.config.llms_full_pages:
        if doc not in pages:
            logger.warning("llms.txt: llms-core page %s does not exist", doc)
    core_docs = [d for d in app.config.llms_full_pages if d in pages]
    core = combine(
        core_docs,
        "core documentation",
        "The most important pages are complete, further pages follow as excerpts with a link.",
    )
    for doc in all_docs:
        limit = next((n for prefix, n in app.config.llms_full_excerpts.items() if doc.startswith(prefix)), 0)
        if doc not in core_docs and limit and len(pages[doc]) > 300:
            core += f"\n\n---\n\n{_excerpt(pages[doc], limit, f'{base}{doc}.md')}"
    if len(core) > app.config.llms_full_max_chars:
        logger.warning(
            "llms.txt: llms-core.txt is %d characters, over the budget of %d", len(core), app.config.llms_full_max_chars
        )

    files = {"llms-core.txt": (core, "Start here: core pages in full, excerpts of the rest")}

    # llms-<section>.txt: every page of one area in full, sized to fit a context window
    for top, docs in ordered:
        slug = top.split("/")[0] if top else ""
        text = combine(docs, titles[top].astext() if top in titles else slug, "All pages of this section, complete.")
        if slug and slug not in app.config.llms_optional and len(text) >= app.config.llms_section_min_chars:
            files[f"llms-{slug.replace('_', '-')}.txt"] = (text, f"{titles[top].astext()}, all pages in full")

    # llms-full.txt: everything
    files["llms-full.txt"] = (
        combine(all_docs, "complete documentation", "Every page, complete."),
        "Everything (large)",
    )

    # numbered parts of every file that is larger than one part, so it can be read in order
    section_docs = {f"llms-{t.split('/')[0].replace('_', '-')}.txt": (t, d) for t, d in ordered if t}
    part_files: dict[str, list[str]] = {}
    # the full file is paginated when it exceeds one part, a section only when it is much larger than a context
    limits = {n: app.config.llms_part_chars * (1 if n == "llms-full.txt" else 2) for n in files}
    for name in [n for n, (text, _) in files.items() if n != "llms-core.txt" and len(text) > limits[n]]:
        stem = name[: -len(".txt")]
        if name == "llms-full.txt":
            docs, title = all_docs, "complete documentation"
        else:
            top, docs = section_docs[name]
            title = titles[top].astext() if top in titles else stem
        made = parts(stem, docs, title, "Every page of this file, complete.")
        part_files[name] = list(made)
        files.update({n: (text, "") for n, text in made.items()})

    listing = ["\n## Combined files\n"]
    for name, (text, summary) in files.items():
        if not summary:
            continue
        line = f"- [{name}]({base}{name}): {summary}, about {len(text) // 4000}k tokens"
        if name in part_files:
            links = ", ".join(f"[{i}]({base}{part})" for i, part in enumerate(part_files[name], 1))
            line += f"; also in {len(part_files[name])} parts of about {app.config.llms_part_chars // 4000}k tokens: {links}"
        listing.append(line)
    lines[listing_at:listing_at] = listing
    if optional_entries:
        lines.append("\n## Optional\n")
        lines.extend(optional_entries)
    for name, (text, _) in files.items():
        (outdir / name).write_text(text, encoding="utf-8")
    (outdir / "llms.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info(
        "llms.txt: %d pages (%d KB); %s",
        n_pages,
        (outdir / "llms.txt").stat().st_size // 1024,
        ", ".join(f"{name} {len(text) // 1024} KB" for name, (text, _) in files.items()),
    )


def setup(app: Sphinx) -> dict[str, object]:
    app.add_config_value("llms_featured", [], "html")
    app.add_config_value("llms_full_pages", [], "html")
    app.add_config_value("llms_full_excerpts", {}, "html")
    app.add_config_value("llms_optional", [], "html")
    app.add_config_value("llms_section_min_chars", 8000, "html")
    app.add_config_value("llms_part_chars", 120000, "html")
    app.add_config_value("llms_full_max_chars", 100000, "html")
    app.connect("html-page-context", add_head_links, priority=900)
    app.connect("build-finished", build_llms_txt, priority=900)
    return {"version": "2.0", "parallel_read_safe": True, "parallel_write_safe": True}
