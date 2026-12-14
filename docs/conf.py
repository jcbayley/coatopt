"""Sphinx configuration for the CoatOpt docs."""

project = "CoatOpt"
author = "Joseph Bayley"
copyright = "2026, Joseph Bayley"

extensions = ["myst_parser"]
myst_enable_extensions = ["dollarmath"]
myst_heading_anchors = 3

exclude_patterns = ["_build"]

html_theme = "furo"
html_title = "CoatOpt"
