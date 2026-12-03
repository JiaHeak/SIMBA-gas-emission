"""Prepare the saved v3 notebook for inclusion in the documentation."""
from pathlib import Path

import nbformat
from nbconvert import MarkdownExporter


def render_notebook():
    """Convert notebook source and saved outputs to Markdown and image assets.

    Returns: output_path (pathlib.Path): generated Markdown included by the demo page.
    """
    docs_dir = Path(__file__).resolve().parent
    source = docs_dir.parent / 'v3_interactive_demo.ipynb'
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    for index, cell in enumerate(notebook.cells):
        if any(output.output_type == 'error' for output in cell.get('outputs', [])):
            raise ValueError(f'Demo notebook cell {index} contains a saved error output.')

    exporter = MarkdownExporter()
    body, resources = exporter.from_notebook_node(notebook)
    output_dir = docs_dir / '_generated'
    output_dir.mkdir(exist_ok=True)
    for filename, content in resources.get('outputs', {}).items():
        (output_dir / filename).write_bytes(content)
    output_path = output_dir / 'v3-demo.md'
    output_path.write_text(body, encoding='utf-8')
    return output_path


if __name__ == '__main__':
    render_notebook()
