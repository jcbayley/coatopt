# CoatOpt

Multi-objective optimisation of gravitational-wave mirror coatings.

CoatOpt's main method is **HiPPO**, a constrained multi-objective PPO agent that
builds a coating one layer at a time and returns a Pareto front of designs
across the chosen objectives. The objectives are set in the config; so far
HiPPO has been tested with transmission, absorption and Brownian coating
thermal noise.
NSGA-II and other RL and evolutionary methods are included as baselines on the
same coating environment.

**Documentation:** https://jcbayley.github.io/coatopt/

## Install

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/jcbayley/coatopt.git
cd coatopt
uv sync
```

## Quick start

Run HiPPO on the example problem (three materials, three objectives):

```bash
uv run python -m coatopt.run --config examples/hippo.ini
```

and NSGA-II on the same problem:

```bash
uv run python -m coatopt.run --config examples/nsga2.ini
```

The algorithm is chosen by the section name in the config. Results go to
`runs/<experiment>/<date>-<algorithm>-<run_name>/`, including
`pareto_front.csv`, an interactive Pareto plot, training curves and the frozen
config.

## Examples and settings

`examples/` has a HiPPO config, an NSGA-II config and a material library for
a 20-layer SiO₂/Ta₂O₅/aSi coating at 2000 nm, optimising transmission,
absorption and thermal noise.

The `[hppo_sequential]` defaults are the recommended settings, so a HiPPO
section only needs `total_episodes` and `seed`. See the
[configuration docs](https://jcbayley.github.io/coatopt/configuration.html) for
every option.

## Algorithms

| Config section | Method |
|---|---|
| `[hppo_sequential]` | HiPPO: constrained multi-objective PPO |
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
