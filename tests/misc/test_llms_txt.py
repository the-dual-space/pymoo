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

    text = llms_txt.notebook_to_markdown(path, "Title", "https://pymoo.org/page.html")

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

    text = llms_txt.notebook_to_markdown(path, "T", "u")

    assert "1 figure(s) omitted" in text
    assert "<Figure>" not in text
    assert "more lines" in text
    assert len(text) < 2000
