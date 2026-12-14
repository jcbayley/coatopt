# Installation

CoatOpt needs Python 3.11 or later and uses [uv](https://docs.astral.sh/uv/)
to manage its environment.

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and install
git clone https://github.com/jcbayley/coatopt.git
cd coatopt
uv sync
```

Check it works:

```bash
uv run python -m coatopt.run --help
```

## Optional extras

The MORL baselines' GPI-PD method needs `pycddlib`. On macOS with Homebrew
libraries:

```bash
CPPFLAGS="-I/opt/homebrew/include" LDFLAGS="-L/opt/homebrew/lib" \
  uv add "pycddlib==2.1.6"
```
