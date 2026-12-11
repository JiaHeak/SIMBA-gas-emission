from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).with_name('render_notebook.py')), run_name='__main__')

project = 'SIMBA CGM line-emission pipeline'
author = 'Tang Jia Heak'

extensions = ['myst_parser', 'sphinxcontrib.mermaid', 'sphinx_design']
root_doc = 'index'
exclude_patterns = ['_build', '_generated']
nitpicky = True
myst_heading_anchors = 3
myst_fence_as_directive = ['mermaid']

html_theme = 'furo'
html_title = 'SIMBA gas emission'
html_theme_options = {
    'source_repository': 'https://github.com/JiaHeak/SIMBA-gas-emission/',
    'source_branch': 'develop',
    'source_directory': 'docs/',
}
