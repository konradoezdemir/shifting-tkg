# Adding Models

The benchmark keeps architecture code separate from experiment orchestration. A model should be added by creating a runner adapter rather than by changing `main.py`.

## Runner Contract

Add a runner in `runners/` that subclasses `SyntheticRunnerBase` and implements:

- `_build_args(config)`: map YAML into an argparse-like namespace.
- `_build_model(state)`: instantiate the architecture with `state.num_nodes` and `state.num_rels`.
- `_training_loss(model, history_glist, output)`: run one loss call.
- `_predict(...)`: adapt the architecture prediction method to the shared evaluator path.
- `_checkpoint_path(state)`: choose a checkpoint file name.

Then register it in `runners/__init__.py`:

```python
register_runner("my_model", MyModelSyntheticRunner)
```

After that, configs can select it with:

```yaml
model: my_model
```

## Architecture Code

Prefer keeping upstream architecture code in an `external/` git submodule and loading it through a thin `models/` adapter with a model-specific `runtime.repo_path` config value. The adapter should validate the expected source files and translate only the local benchmark API. Prefer adapting the runner to the architecture's existing method signatures instead of changing upstream model internals. This keeps future model imports and comparisons easier to review.

## Shared Behavior

`SyntheticRunnerBase` already handles:

- synthetic dataset generation and caching
- temporal splits and filtered negatives
- validation/test evaluation loops
- output directories and run metadata
- patience-based early stopping support

Only duplicate shared behavior when a model truly needs a different evaluation or data contract.

## Adding Sweep Tuning

Hyperparameter tuning is a sweep-time calibration step, not a runner-specific training mode. With `base.tune: true`, Slurm submits one job per selected `model x variant x size` and `run_tuning_job.py` loops over all candidate configs for one tune seed. To make a model tuneable:

1. Add model-local keys under `configs/tune.yaml`.
2. Add those keys to `supported_tune_keys()` and `apply_tune_parameters()` in `tuning.py`.
3. Ensure the runner records `best_val_mrr` in `metrics.json` and `run_record.json`; `run_tuning_job.py` uses that value to choose the winning grid point.

Tune keys should map onto normal YAML config values that the runner already consumes. Parameters omitted from `configs/tune.yaml` remain fixed at the resolved defaults or sweep overrides. The sweep matrix is still authoritative: `configs/tune.yaml` never adds models by itself, it only calibrates models already listed in `matrix.models`.

The tuning job writes `best_config.yaml`, `selected_run_record.json`, `tuning_metadata.json`, and `tuning_report.md`. The metadata includes a `sweep_override` block that can be copied into a later regular multi-seed sweep.
Candidate configs are marked with `skip_test_eval: true` by `run_tuning_job.py`, so tuneable runners should honor the shared `_skip_test_eval()` helper and avoid test split evaluation during tuning. Normal concrete runs do not set that flag and should continue reporting test metrics.
