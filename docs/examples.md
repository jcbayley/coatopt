# Example configs

`examples/` has one example problem: a coating of up to 20 layers of
SiO₂/Ta₂O₅/aSi at 2000 nm, optimising transmission, absorption and Brownian
thermal noise. It has a HiPPO config, an NSGA-II config and the material
library.

```bash
uv run python -m coatopt.run --config examples/hippo.ini
uv run python -m coatopt.run --config examples/nsga2.ini
```

The HiPPO config sets only the run length and seed: the `[hppo_sequential]`
defaults are the recommended settings (see [Configuration](configuration.md)).
To change one, add it to the section, e.g. `clip_range = 0.15`.

## HiPPO: `examples/hippo.ini`

```{literalinclude} ../examples/hippo.ini
:language: ini
```

## NSGA-II: `examples/nsga2.ini`

```{literalinclude} ../examples/nsga2.ini
:language: ini
```

## Writing your own

1. Copy the `examples/` folder.
2. Edit `materials.json` with your materials' optical and mechanical
   properties at your wavelength and temperature. It must include `air`.
3. Set `materials`, `n_layers`, `wavelength`, `temperature` and the objectives
   in the config.
4. Keep `objective_bounds` wide enough to cover both poor designs and the
   best you hope for: they set the reward scale.
