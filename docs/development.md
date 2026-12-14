# Development

## Tests

```bash
uv run --with pytest python -m pytest
```

## Lint and formatting

CI runs the pre-commit hooks, which pin their own ruff version. Run the same
hooks locally so formatting matches CI:

```bash
uvx pre-commit run --all-files
```

Running a different ruff version directly can reformat code differently and
fail CI.

## Docs

The docs are built with [Sphinx](https://www.sphinx-doc.org/), the
[Furo](https://pradyunsg.me/furo/) theme and
[MyST](https://myst-parser.readthedocs.io/) Markdown from `docs/`. Build them
locally and open `docs/_build/html/index.html`:

```bash
uv run --only-group docs sphinx-build -W -b html docs docs/_build/html
```

Pushes to `main` build the site and publish it to GitHub Pages. Pull requests
build it with warnings as errors, so broken links or missing includes fail the
check.

## Layout

```
src/coatopt/
├── run.py                  # entry point: picks the algorithm from the config
├── algorithms/             # one train_*.py per method
├── environments/           # coating environment, physics, Pareto archive
├── utils/                  # config loading, plotting, metadata
├── compare_outputs.py      # compare fronts across runs
├── generate_condor_dag.py  # HTCondor job generation
└── run_multiple.py         # several seeds locally
examples/                   # example configs and material libraries
docs/                       # this site
```
