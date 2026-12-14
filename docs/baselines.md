# Other algorithms

Every algorithm uses the same coating environment, `[general]` and `[data]`
sections and output layout, so results can be compared directly. Swap the
algorithm section in the config to change method.

## NSGA-II

NSGA-II is the main baseline for HiPPO. It runs through
[pymoo](https://pymoo.org), with repair operators that apply the same rules as
HiPPO's action masks.

```bash
uv run python -m coatopt.run --config examples/nsga2.ini
```

```ini
[nsga2]
algorithm = NSGA2
population_size = 1000
n_generations = 4000
crossover_probability = 0.9
crossover_eta = 15
mutation_probability = 0.9
mutation_eta = 20
eliminate_duplicates = True
min_layers_before_air = 2
mask_consecutive_materials = true
seed = 1001
plot_freq = 5000
hypervolume_freq = 50
```

The example uses a population of 1000 for 4000 generations; longer stacks
may need more generations.
`pareto_front.csv` holds the final population.

Use a `[moead]` section with `algorithm = MOEAD` for MOEA/D, or
`algorithm = NSGA3` for NSGA-III. Those two also take `n_partitions`
(reference directions); MOEA/D also takes `n_neighbors` and
`prob_neighbor_mating`.

## All algorithms

| Section | Method | Module |
|---|---|---|
| `[hppo_sequential]` | **HiPPO**: constrained multi-objective PPO | `train_hppo_sequential` |
| `[nsga2]`, `[moead]` | NSGA-II, NSGA-III, MOEA/D (pymoo) | `train_genetic_simple` |
| `[hppo_multiagent]` | Multi-agent hybrid-action PPO | `train_hppo_multiagent` |
| `[sb3_discrete]` | MaskablePPO, discrete thickness bins | `train_sb3_discrete` |
| `[sb3_dqn]` | DQN | `train_sb3_discrete_dqn` |
| `[sb3_simple]` | PPO, continuous actions | `train_sb3_continuous` |
| `[morl]` | MORL/D, PGMORL, MOPPO (morl-baselines) | `train_morl_simple` |
| `[morl_discrete]` | GPI-PD, Envelope, PCN (morl-baselines) | `train_morl_discrete` |
| `[pcn]` | Pareto Conditioned Networks | `train_pcn` |
| `[sac_hybrid]` | Multi-agent hybrid SAC | `train_sac_hybrid` |
| `[sac_multiagent]` | Multi-agent discrete SAC | `train_sac_multiagent` |

Each module's docstring lists its config options.

## Comparing runs

Runs on the same problem share an experiment directory. To plot their fronts
together:

```bash
uv run python -m coatopt.compare_outputs --alldirs runs/3obj_20layer-0.10-0.40
```
