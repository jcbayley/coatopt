# Running on a cluster

## Many seeds locally

```bash
uv run python -m coatopt.run_multiple --config examples/hippo.ini \
  --num-runs 10 --start-seed 1001
```

This runs the seeds one after another.

## HTCondor

`generate_condor_dag` writes a submit file and a DAG that run one job per
seed. Add a `[condor]` section to the config:

```ini
[condor]
num_runs = 10
# seeds are base_seed + 1 ... base_seed + num_runs
base_seed = 1000
# checkout with a uv-synced .venv, on a shared filesystem
project_path = /path/to/coatopt/
results_dir = runs
output_dir = condor_runs
generate_comparison = True
request_cpus = 1
request_memory = 4GB
request_disk = 1GB
```

Then generate and submit:

```bash
uv run python -m coatopt.generate_condor_dag --config examples/hippo.ini
cd condor_runs
condor_submit_dag coatopt.dag
```

The config and material library are copied into `output_dir`, so later edits
to the originals don't affect queued jobs. Each job runs
`coatopt.run --seed <seed> --run-name <run_name>_runNNN`.

One CPU per job is enough: HiPPO's network is small, and
`torch_threads = 1` with the thread limits in the submit file stop jobs
competing for cores.
