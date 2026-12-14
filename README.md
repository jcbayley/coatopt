# CoatOpt

[![CI](https://github.com/jcbayley/coatopt/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jcbayley/coatopt/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/jcbayley/coatopt/branch/main/graph/badge.svg)](https://codecov.io/gh/jcbayley/coatopt)
[![Docs](https://github.com/jcbayley/coatopt/actions/workflows/docs.yml/badge.svg?branch=main)](https://jcbayley.github.io/coatopt/)

Multi-objective optimisation of gravitational-wave mirror coatings with
**HiPPO**, a constrained multi-objective PPO agent.

HiPPO builds a coating one layer at a time, choosing each layer's material and
thickness, and returns a Pareto front of designs across the objectives set in
the config. So far it has been tested with transmission, absorption and
Brownian coating thermal noise. NSGA-II and other RL and evolutionary methods
are included as baselines on the same coating environment.

**Documentation:** https://jcbayley.github.io/coatopt/

## Installation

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

## Quick start

Run HiPPO on the example problem, a coating of up to 20 layers of
SiO₂/Ta₂O₅/aSi at 2000 nm optimising transmission, absorption and thermal
noise:

```bash
uv run python -m coatopt.run --config examples/hippo.ini
```

The algorithm is chosen by the section name in the config. Results go to
`runs/<experiment>/<date>-<algorithm>-<run_name>/`, including
`pareto_front.csv`, an interactive Pareto plot, training curves and frozen
copies of the config and materials.

The `[hppo_sequential]` defaults are the recommended settings, so the HiPPO
section of [`examples/hippo.ini`](examples/hippo.ini) only sets the run
length and seed:

```ini
[general]
save_dir = runs
materials_path = materials.json
materials = SiO2, Ta2O5, aSi
substrate_material = SiO2
run_name = hippo_example

[data]
wavelength = 2000
temperature = 293
n_layers = 20
use_optical_thickness = True
min_thickness = 0.1
max_thickness = 0.4
optimise_parameters = ["transmission", "absorption", "thermal_noise"]
optimise_targets = {"transmission": 0.0, "absorption": 0.0, "thermal_noise": 0.0}
objective_bounds = {"transmission": [1e6, 0.01], "absorption": [1000, 0.1], "thermal_noise": [1e-24, 1e-19]}
compute_efi = False
reward_normalisation_apply_clipping = False

[hppo_sequential]
total_episodes = 200000
seed = 1001
```

See the [configuration docs](https://jcbayley.github.io/coatopt/configuration.html)
for every option, and the
[HiPPO method](https://jcbayley.github.io/coatopt/hippo.html) page for how it
works.

## MLflow tracking

Runs are logged to MLflow by default, in `mlruns/` in the directory you run
from. Runs on the same problem share an MLflow experiment, so algorithms can be
compared side by side:

```bash
uv run mlflow ui
```

Set `disable_mlflow = True` in `[general]` to turn it off.

## Baselines

To compare against NSGA-II on the same problem:

```bash
uv run python -m coatopt.run --config examples/nsga2.ini
```

Other methods are selected by their config section:

| Config section | Method |
|---|---|
| `[nsga2]`, `[moead]` | NSGA-II, NSGA-III, MOEA/D (pymoo) |
| `[hppo_multiagent]` | Multi-agent hybrid-action PPO |
| `[sb3_discrete]`, `[sb3_dqn]`, `[sb3_simple]` | Stable-Baselines3 PPO / DQN |
| `[morl]`, `[morl_discrete]`, `[pcn]` | MORL baselines (MORL/D, PGMORL, GPI-PD, Envelope, PCN) |
| `[sac_hybrid]`, `[sac_multiagent]` | SAC variants |

## Development

```bash
uv run --with pytest python -m pytest   # tests
uvx pre-commit run --all-files          # lint and format (as CI does)
uv run --only-group docs sphinx-build -W -b html docs docs/_build/html   # docs
```
