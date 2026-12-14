# Quick start

This runs HiPPO on the example problem: a coating of up to 20 layers of
SiO₂/Ta₂O₅/aSi at 2000 nm, optimising transmission, absorption and Brownian
thermal noise.

## Run

```bash
uv run python -m coatopt.run --config examples/hippo.ini
```

The algorithm is chosen by the section name in the config (`[hppo_sequential]`
here). For a quick check, lower `total_episodes` in a copy of the config.

Useful flags:

| Flag | Effect |
|---|---|
| `--seed N` | Override the config seed. |
| `--run-name NAME` | Override the run name, e.g. for parallel runs. |
| `--continue` | Resume from `checkpoint_latest.pt` in an existing run directory. |
| `--generate-comparison` | After training, compare all runs in the experiment. |

## Where results go

Runs are grouped by problem, so every algorithm run on the same problem lands
in the same experiment directory:

```
runs/
└── 3obj_20layer-0.10-0.40/                      # {n_obj}obj_{n_layers}layer-{min}-{max}
    ├── 20261208-hppo_sequential-<run_name>/
    └── 20261208-nsga2-<run_name>/
```

A HiPPO run directory contains:

| File | Contents |
|---|---|
| `pareto_front.csv` | Pareto designs: per-layer thickness and material, objective values and rewards. |
| `pareto_designs.csv`, `pareto_values.csv`, `pareto_rewards.csv` | The same front split into designs, physical objective values and normalised rewards. |
| `pareto_interactive.html` | Interactive plot of the front. |
| `training_history.csv`, `training_curves.png` | Losses, rewards, entropy and hypervolume over training. |
| `design_diversity_tsne.png`, `design_clusters_tsne.png` | t-SNE maps of the designs on the front. |
| `checkpoint_latest.pt` | Policy, optimiser and Pareto archive, for `--continue`. |
| `config.ini`, `materials.json` | Frozen copies of the inputs. |
| `run_metadata.json` | Git hash, platform, run times and Pareto front size. |

Objective values are in ppm for transmission and absorption and in
m/√Hz for thermal noise.

## MLflow

Runs are also logged to MLflow by default, in `mlruns/` in the directory you
run from. Each problem is an MLflow experiment, so runs of different algorithms
on the same problem appear together:

```bash
uv run mlflow ui
```

Set `disable_mlflow = True` in `[general]` to turn it off.

## Next steps

- Read how [HiPPO](hippo.md) works and what each [config option](configuration.md) does.
- Run the [NSGA-II baseline](baselines.md) on the same problem to compare.
- Launch [many seeds on HTCondor](cluster.md).
