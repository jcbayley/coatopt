# CoatOpt

CoatOpt designs multilayer mirror coatings for gravitational-wave detectors
using multi-objective optimisation. Its main method is **HiPPO**, a
constrained multi-objective PPO agent that builds a coating one layer at a time
and returns a Pareto front of designs across the chosen objectives.

NSGA-II and several other RL and evolutionary methods are included as
baselines, and all of them share the same coating environment, physics and
outputs.

## What it does

- Builds coatings layer by layer from a chosen material set, with each layer's
  material and thickness chosen by the optimiser.
- Evaluates each design for the objectives chosen in the config.
  Reflectivity, transmission and absorption come from a transfer-matrix model,
  Brownian thermal noise from the materials' mechanical properties, and total
  thickness is also available. HiPPO has so far been tested with transmission,
  absorption and thermal noise.
- Keeps a Pareto archive of the best trade-offs found and writes it out with
  plots and per-design stacks.

## Where to start

- **[Installation](installation.md)**: set up CoatOpt with `uv`.
- **[Quick start](quickstart.md)**: run HiPPO on the example problem and read
  the results.
- **[HiPPO method](hippo.md)**: how the agent, constraints and behaviour
  cloning fit together.
- **[Configuration](configuration.md)**: every option and its recommended
  default.
- **[Example configs](examples.md)**: ready-to-run configs to start from.

## Citing

If you use CoatOpt, please cite the accompanying paper (reference to follow)
and the release of the code used for it.

```{toctree}
:hidden:
:caption: Getting started

installation
quickstart
examples
```

```{toctree}
:hidden:
:caption: HiPPO

hippo
configuration
```

```{toctree}
:hidden:
:caption: More

baselines
cluster
development
```
