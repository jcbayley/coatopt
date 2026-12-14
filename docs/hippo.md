# HiPPO method

HiPPO is a constrained multi-objective PPO agent. A single policy is trained
on a stream of sub-problems of the form *"maximise objective i while keeping
the others above these thresholds"*, and every coating it builds is checked
against a Pareto archive. The archive is the main output.

It is implemented in `src/coatopt/algorithms/train_hppo_sequential.py` and
selected by a `[hppo_sequential]` config section. Config keys are shown in
`code` throughout; see [Configuration](configuration.md) for defaults.

## Environment

A coating is built one layer at a time, starting from the substrate. At each
step the agent picks a material and a thickness, and the episode ends when it
picks **air** or reaches `n_layers`.

- Thicknesses are optical thicknesses in units of the wavelength when
  `use_optical_thickness = True` (0.25 is a quarter-wave layer), bounded by
  `min_thickness` and `max_thickness`.
- Two action masks apply:
    - the previous layer's material cannot be chosen again
      (`mask_consecutive_materials`), since two adjacent layers of one material
      are one thicker layer;
    - air is masked for the first `min_layers_before_air` layers.
- Reward is given only when the stack is finished. All intermediate steps get
  zero.

## Objectives and reward

Each finished coating is evaluated for the objectives listed in
`optimise_parameters`. Any combination can be used: `transmission` (ppm),
`absorption` (ppm), `thermal_noise` (Brownian CTN, m/√Hz), `reflectivity` and
`thickness`. HiPPO has so far been tested with transmission, absorption and
thermal noise. Each objective is pushed towards its value in
`optimise_targets` and turned into a normalised reward:

$$
r_i^{\mathrm{raw}} = -\log\bigl(|O_i - O_i^{*}| + 10^{-30}\bigr), \qquad
r_i = \frac{r_i^{\mathrm{raw}} - r_i^{\min}}{r_i^{\max} - r_i^{\min}}
$$

The log makes the reward steeper close to the target. The bounds
$r_i^{\min}, r_i^{\max}$ come from `objective_bounds`, so each objective's
reward is roughly in $[0, 1]$ whatever its physical scale.

## Constrained sub-problems

At the start of every episode one objective $i$ is made the **target** and
thresholds $C_j$ are set on the others. The agent's reward is then

$$
r = r_i - \beta \sum_{j \ne i} \frac{\max(0,\; C_j - r_j)}{\Delta_j}
$$

where $\beta$ is `constraint_penalty` and $\Delta_j$ is the spread of the
current Pareto front in objective $j$.

With `constraint_source = reference`, the thresholds come from a design already
on the front:

1. A front design $k$ is drawn with probability proportional to its
   crowding distance, so sparse parts of the front are asked about more often.
2. Each threshold is set just past that design:
   $C_j = r_j^{(k)} + u\, g_j^{(k)}$, where $g_j^{(k)}$ is the design's
   spacing to its neighbours and $u \sim \mathcal{U}(0, \eta)$ when
   `randomise_constraints = true`, with $\eta$ = `constraint_ref_extend`.

Because design $k$ already meets its own thresholds, every sub-problem is
answerable and asks for a small improvement in an under-explored region. Until
the front has 10 points, thresholds are drawn from the front's range instead.

The target objective changes every `episodes_per_step` episodes. The current
target (one-hot) and thresholds are appended to the agent's observation, so one
policy learns the whole family of sub-problems.

## Pareto archive

Every finished design is compared with the archive in normalised-reward space.
Non-dominated designs are added with their trajectories, and designs they
dominate are removed. Rewards are binned onto a grid of side `pareto_epsilon`,
so near-identical trade-offs count once and the archive stays bounded.

## Behaviour cloning

To reinforce good designs, the PPO loss is combined with a behaviour-cloning
(self-imitation) loss on archived Pareto trajectories:

$$
\mathcal{L}_{\mathrm{BC}} = -\frac{\lambda_{\mathrm{BC}}}{|\mathcal{B}|}
\sum_{(s,a) \in \mathcal{B}} \log \pi_\theta(a \mid s)
$$

where $\lambda_{\mathrm{BC}}$ is `bc_weight`. With `bc_selection = target`, the
archived designs are ranked for the current sub-problem (first by how far they
are from meeting the thresholds, then by target reward) and the best 8 are
imitated. `bc_every` controls how often the BC term is added.

## Network

The policy and value function share one network:

- **Encoder** (`pre_model_type`): the partial stack is a sequence with one row
  per layer (thickness, material one-hot, real and imaginary refractive index).
  `attention` uses causal self-attention with learned position embeddings;
  `lstm` and `linear` are also available. Its size is set by
  `pre_model_params`.
- **Shared MLP** (`hidden`): the encoder output joined with the target one-hot
  and thresholds.
- **Material head**: masked categorical distribution over materials, including
  air.
- **Thickness head**: truncated normal over `[min_thickness, max_thickness]`,
  conditioned on the material just chosen.
- **Value head**: one shared value estimate. Advantages are normalised
  separately for each target objective, so the sub-problems don't swamp one
  another. Optional per-objective auxiliary value heads can be switched on
  with `aux_value_coef`; they are off by default.

## Training loop

1. Run `episodes_per_update` episodes, each with its own target and thresholds.
   With `lockstep_rollouts = true` these run side by side with batched policy
   calls, which is faster but gives the same algorithm.
2. Compute advantages with GAE (`gamma`, `gae_lambda`).
3. Do `n_epochs` passes of minibatch (`batch_size`) PPO updates with clipping
   (`clip_range`), value loss (`vf_coef`), entropy bonus (`ent_coef`) and the BC
   loss.
4. Anneal the learning rate and entropy coefficient towards `lr_final` and
   `ent_coef_final` on a cosine schedule. Both follow the same schedule, set by
   `lr_decay_episodes`, and hold at their final values afterwards.
5. Repeat until `total_episodes`.

The first `warmup_episodes` episodes per objective run unconstrained to seed
the archive. The default is 1, because the reference thresholds already fall
back to the front's range while the archive is small.
