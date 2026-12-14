# Configuration

CoatOpt is driven by one INI file per run. The algorithm is picked by which
algorithm section the file contains (`[hppo_sequential]` for HiPPO), and every
algorithm shares the `[general]` and `[data]` sections.

The `[hppo_sequential]` defaults are the recommended settings, so a HiPPO
section only needs `total_episodes` and `seed`. Change a value by adding it to
the section.

```{note}
INI values can't have inline comments: `lr = 1e-4  # comment` is read as
the whole string. Put comments on their own line.
```

## `[general]`

| Key | Default | Notes |
|---|---|---|
| `save_dir` | required | Results go in `save_dir/<experiment>/<date>-<algorithm>-<run_name>/`. |
| `materials_path` | required | Material library (JSON). Relative paths are resolved against the config file's folder. |
| `materials` | all in file | Materials to load, e.g. `SiO2, Ti:Ta2O5`. The library must contain `air`, which is always added. |
| `substrate_material` | first selected | Substrate, chosen by name from `materials`. |
| `run_name` | — | Part of the run directory name. |
| `disable_mlflow` | `False` | MLflow logging is on by default, to `mlruns/` in the working directory (`uv run mlflow ui`). Set `True` to turn it off. |
| `mlflow_log_freq` | `50` | Episodes between logged training metrics. |

## `[data]`: the coating problem

These are shared by all algorithms. Where a default isn't what we'd recommend,
the recommendation is given in the notes.

| Key | Default | Notes |
|---|---|---|
| `wavelength` | `1064e-9` | In metres, or nm if > 1e-3 (`1064` works). |
| `temperature` | `293` | Kelvin, used for thermal noise. |
| `beam_radius` | `0.062` | Beam radius for thermal noise, in m (or mm if > 1). Also `wBeam`, `w0`. |
| `frequency` | `100` | Frequency (Hz) at which thermal noise is evaluated. |
| `n_layers` | `20` | Maximum number of layers. |
| `use_optical_thickness` | `False` | **Recommended `True`**: thickness in units of wavelength, so 0.25 is quarter-wave and the same range works at any wavelength. |
| `min_thickness`, `max_thickness` | `10e-9`, `500e-9` | Layer thickness bounds. **Recommended `0.1`, `0.4`** with optical thickness, which brackets quarter-wave. |
| `optimise_parameters` | `["reflectivity", "absorption"]` | Python list, any combination of `transmission`, `reflectivity`, `absorption`, `thermal_noise`, `thickness`. HiPPO has been tested with `transmission`, `absorption` and `thermal_noise`. |
| `optimise_targets` | | Value each objective is pushed towards, e.g. `0.0` for transmission, absorption and thermal noise. |
| `objective_bounds` | | Range used to normalise each reward to about [0, 1]. Transmission and absorption are in ppm, thermal noise in m/√Hz. The examples use `{"transmission": [1e6, 0.01], "absorption": [1000, 0.1], "thermal_noise": [1e-24, 1e-19]}`. |
| `compute_efi` | `True` | **Recommended `False`**: exact R/T/A from one transfer-matrix call, which is faster. `True` integrates the electric field. |
| `reward_normalisation_apply_clipping` | `True` | **Recommended `False`**: lets rewards go past [0, 1], so designs beyond the bounds still rank. |
| `use_reward_normalisation` | `True` | |
| `pareto_epsilon` | `0.0005` | Pareto archive grid size in reward units; bounds the archive size. |

## `[hppo_sequential]`: HiPPO

See [HiPPO method](hippo.md) for what these control.

### Run length and batching

| Key | Default | Notes |
|---|---|---|
| `total_episodes` | `200000` | One episode is one coating. |
| `episodes_per_update` | `64` | Episodes per PPO update. Each has its own sub-problem, so a large batch averages over much of the front. |
| `n_epochs` | `4` | Passes over each batch. |
| `batch_size` | `32` | Minibatch size (steps). |
| `lockstep_rollouts` | `true` | Run each batch's episodes side by side with batched network calls. Faster; same algorithm. |
| `torch_threads` | `1` | Match the CPUs you request. The network is small, so extra threads don't help. |

### Sub-problems and constraints

| Key | Default | Notes |
|---|---|---|
| `constraint_source` | `reference` | `reference` takes the thresholds from one front design, so each sub-problem is answerable and points at a gap in the front. `box` draws each threshold independently from the front's range. |
| `constraint_ref_extend` | `1.0` | How far past the reference design to ask, in units of its neighbour spacing. |
| `randomise_constraints` | `true` | Draw that distance uniformly from [0, `constraint_ref_extend`] rather than always the maximum. |
| `constraint_penalty` | `5.0` | $\beta$: weight on threshold violations, which are measured as a fraction of the front's spread. |
| `episodes_per_step` | `1` | Episodes before the target objective changes. `1` cycles it every episode, so each update covers all objectives. |
| `warmup_episodes` | `1` | Unconstrained episodes per objective at the start. Thresholds fall back to the front's range while the front is small, so a long warmup isn't needed. |
| `steps_per_objective` | `1` | Number of constraint-tightening levels. Not needed with reference thresholds. |
| `constraint_level_schedule` | `ramp` | `ramp` climbs the levels once and holds; `cycle` repeats. No effect with one level. |
| `constraint_anchor` | `absolute` | Scale for thresholds before the front is big enough to measure. |
| `update_constraint_bounds` | `true` | Keep that scale rising as better designs are found. |
| `constraint_extend_low`, `constraint_extend_high` | `0.2` | `box` only: widen the threshold range past the front by this fraction of its spread. |

### Behaviour cloning

| Key | Default | Notes |
|---|---|---|
| `bc_weight` | `0.2` | $\lambda_{\mathrm{BC}}$: imitation of archived Pareto designs. `0` turns it off. |
| `bc_selection` | `target` | `target` imitates the archived designs that best answer the current sub-problem; `all` samples the whole front. |
| `bc_every` | `1` | Add the BC term on every k-th minibatch; `0` = first minibatch of each epoch. |

### PPO

| Key | Default | Notes |
|---|---|---|
| `lr` | `1e-4` | |
| `lr_final` | `= lr` | Equal to `lr` means a constant learning rate. |
| `lr_decay_episodes` | `total_episodes / 2` | Length of the cosine schedule for **both** learning rate and entropy. |
| `ent_coef` | `0.01` | Entropy bonus at the start. |
| `ent_coef_final` | `0.0005` | Entropy bonus after `lr_decay_episodes`: explore early, then settle once the front is established. |
| `ent_coef_thickness`, `ent_coef_thickness_final` | follow `ent_coef` | Separate entropy for the thickness head. |
| `clip_range` | `0.05` | Small clip keeps each update conservative. `0.15` also works well. |
| `gamma` | `1.0` | The only reward is at the end of the episode, so it isn't discounted. |
| `gae_lambda` | `0.95` | |
| `vf_coef` | `1.0` | |
| `max_grad_norm` | `0.5` | |
| `aux_value_coef` | `0.0` | Weight of optional per-objective auxiliary value heads; `0` means none. |
| `pareto_bonus` | `0.0` | Extra reward for hypervolume improvement. |
| `restart_decay_on_phase` | `false` | Restart the cosine schedule every `lr_decay_episodes`. |

```{note}
`ent_decay_episodes` appears in some older configs but is not read: the
entropy schedule uses `lr_decay_episodes`.
```

### Network and actions

| Key | Default | Notes |
|---|---|---|
| `pre_model_type` | `attention` | Layer-stack encoder: `attention`, `lstm` or `linear`. |
| `pre_model_params` | `{"hidden": 16, "layers": 2, "heads": 2, "ff_mult": 2}` | Encoder size. A small encoder is enough and keeps updates fast on one CPU. |
| `hidden` | `[64, 64, 64]` | Shared MLP after the encoder. |
| `min_layers_before_air` | `2` | Mask air (end of coating) for this many layers. |
| `mask_consecutive_materials` | `true` | Forbid the same material twice in a row. |

### Seeds and logging

| Key | Default | Notes |
|---|---|---|
| `seed` | `42` | Overridden by `--seed`. |
| `verbose` | `1` | |
| `plot_freq` | `1000` | Episodes between plots. |
| `hypervolume_freq` | `= plot_freq` | Episodes between hypervolume calculations, which get slow on large fronts. |
