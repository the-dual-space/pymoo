"""Tests for the notebook-to-Markdown conversion that feeds the agent-facing documentation files."""

import importlib.util
import json
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "llms_txt", Path(__file__).parents[2] / "docs" / "source" / "_ext" / "llms_txt.py"
)
llms_txt = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(llms_txt)


def notebook(tmp_path, cells):
    path = tmp_path / "page.ipynb"
    path.write_text(json.dumps({"cells": cells}))
    return path


def test_prose_code_and_text_output_are_kept(tmp_path):
    path = notebook(
        tmp_path,
        [
            {"cell_type": "raw", "source": ".. _nb_page:"},
            {"cell_type": "markdown", "source": ".. meta::\n   :description: hidden\n\n# Title"},
            {"cell_type": "markdown", "source": 'See <cite data-cite="nsga2"></cite>.'},
            {
                "cell_type": "code",
                "source": "print(1)",
                "outputs": [{"output_type": "stream", "text": ["1\n"]}],
            },
        ],
    )

    text = llms_txt.notebook_to_markdown(path, "Title", "https://pymoo.org/page.html", tmp_path)

    assert "# Title" in text
    assert "See [nsga2]." in text
    assert "```python\nprint(1)\n```" in text
    assert "Output:\n\n```text\n1\n```" in text
    assert "_nb_page" not in text
    assert "hidden" not in text


def test_figures_are_noted_and_long_output_is_clipped(tmp_path):
    long_output = "\n".join(str(i) for i in range(500))
    path = notebook(
        tmp_path,
        [
            {
                "cell_type": "code",
                "source": "plot()",
                "outputs": [
                    {"output_type": "display_data", "data": {"image/png": "...", "text/plain": ["<Figure>"]}},
                    {"output_type": "stream", "text": long_output},
                ],
            }
        ],
    )

    text = llms_txt.notebook_to_markdown(path, "T", "https://pymoo.org/u.html", tmp_path)

    assert "1 figure(s) omitted" in text
    assert "<Figure>" not in text
    assert "more lines" in text
    assert len(text) < 2000


def test_rst_code_blocks_tables_and_notes(tmp_path):
    (tmp_path / "t.csv").write_text("a,b\n1,2\n")
    text = llms_txt.rst_to_markdown(
        "\n".join(
            [
                ".. _label:",
                "",
                ".. code:: bash",
                "",
                "    pip install pymoo",
                "",
                ".. csv-table:: Title",
                '   :header: "X", "Y"',
                "   :file: t.csv",
                "",
                ".. note::",
                "   :class: style",
                "",
                "   Remember :ref:`this page <nb_x>`.",
            ]
        ),
        tmp_path,
    )

    assert "```bash\npip install pymoo\n```" in text
    assert "| X | Y |" in text and "| a | b |" in text
    assert "> **Note**" in text and "Remember this page." in text
    assert "style" not in text and "_label" not in text


def test_api_directive_shows_signature_and_docstring(tmp_path):
    text = llms_txt.rst_to_markdown(".. autoclass:: pymoo.algorithms.moo.nsga2.NSGA2\n    :noindex:\n", tmp_path)

    assert "NSGA2(" in text
    assert "pop_size" in text
    assert "object at 0x" not in text


def test_links_are_absolute_and_never_point_to_notebooks():
    url = "https://pymoo.org/algorithms/moo/nsga3.html"
    text = llms_txt._fix_links("[a](../../misc/ref.ipynb#x) [b](https://x.org/y) [c](#top)", url)

    assert "(https://pymoo.org/misc/ref.md#x)" in text
    assert "(https://x.org/y)" in text and "(#top)" in text


def test_literal_block_and_citation_roles(tmp_path):
    text = llms_txt.rst_to_markdown("Cite :cite:`pymoo`:\n\n::\n\n    @ARTICLE{pymoo}\n", tmp_path)

    assert "[pymoo]" in text
    assert "```\n@ARTICLE{pymoo}\n```" in text


def test_decision_guide_only_names_existing_classes():
    """The hand-written guide must not go stale: every class it names has to exist in pymoo."""
    import csv
    import importlib
    import re

    root = Path(__file__).parents[2] / "docs" / "source" / "algorithms"
    guide = (root / "choosing.md").read_text(encoding="utf-8")
    rows = csv.reader((root / "algorithms.csv").read_text(encoding="utf-8").splitlines(), skipinitialspace=True)
    known = {row[1].strip() for row in rows if len(row) > 1}

    indicators = {
        "HV": "pymoo.indicators.hv",
        "IGDPlus": "pymoo.indicators.igd_plus",
        "IGD": "pymoo.indicators.igd",
        "GD": "pymoo.indicators.gd",
        "GDPlus": "pymoo.indicators.gd_plus",
        "SpacingIndicator": "pymoo.indicators.spacing",
        "RMetric": "pymoo.indicators.rmetric",
    }
    for name, module in indicators.items():
        assert hasattr(importlib.import_module(module), name), f"{module}.{name} does not exist"

    named = set(re.findall(r"`([A-Z][A-Za-z0-9_]+)`", guide.split("## Cheat Sheet")[0]))
    unknown = named - known - set(indicators)
    assert not unknown, f"the guide names classes that are not in algorithms.csv or the indicators: {sorted(unknown)}"
