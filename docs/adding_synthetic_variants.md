# Adding Synthetic Variants

Synthetic variants live in `synthetic/variants.py`. The current implemented variants are `fixed_null`, plus persistent and break variants for homophily, recurrence, and periodicity.

## Variant Contract

A generator receives a resolved `generation` mapping and returns:

```python
list[np.ndarray]
```

Each array is one timestamp snapshot with integer columns:

```text
(src, rel, dst, ts)
```

Relations must be zero-based before preprocessing. Inverse relations are added later by `SyntheticLinkPropPredDataset`.

## Registration

Add a generator function and register it:

```python
GENERATOR_REGISTRY["periodic"] = _generate_periodic
```

Then use it from YAML:

```yaml
synthetic_dataset:
  variant: periodic
  size: large
  generation:
    seed: 0
    period: 12
```

Every field that changes generated rows should live under `synthetic_dataset.generation`. The dataset cache id is based on that resolved generation config.

Controlled fixed-edge variants should also expose enough deterministic metadata for oracle scoring. Use the helpers in `synthetic.generation` for edge-budget validation, admissible triple indexing, uniform sampling, and controlled weighted sampling. `ensure_dataset_generated` stores the resolved mechanism metadata in the dataset `metadata.json` sidecar.

The benchmark convention is to publish paired labels for each non-null mechanism:

- `_persistent`: the relevant influence is constant across all timestamps.
- `_break`: the relevant influence or mechanism structure changes substantially at a configured break timestamp. The article sweeps use `shift_ts: 67` for the default 100-timestamp preset.

Persistent variants should expose one constant generation parameter set for the mechanism, such as `gamma`, `rho`, or the periodicity `seasonality_pattern` plus nested `H` and `L` controls. Use `shift_ts` for break variants. Reserve `*_pre` and `*_post` for mechanisms whose parameter values differ by phase; for example, homophily break keeps a constant `gamma` and changes class assignments through `class_dissolving_share`, while recurrence break keeps a constant `rho` and changes recurrence memory through `memory_loss_share`.

Use these suffixes in sweep matrices when adding paired mechanisms so `collect_sweep_results.py` reports the experimental condition directly in the `variant` column and runtime table headings.

## Size Presets

The default preset is:

- `large`: 100 timesteps, 2500 entities, 16 relation types

The default snapshot budget is derived from `observation_density`: the generator computes `round(n_fact * observation_density)` total rows, where `n_fact = (n_entities^2 - n_entities) * n_relations`, and distributes those rows as evenly as possible across timestamps. Generation values can still be overridden explicitly in YAML when a focused experiment needs a custom shape or absolute edge count.

## Oracle References

If a variant has a known generator scoring rule, update `synthetic.oracle` so the reference evaluator can score validation/test candidates with the same past-only information used by the generator. Oracle metrics are written separately to `oracle_metrics.json`; they must not replace model `MRR` or `hits@k`. The same reference is also exposed through the selectable `oracle` runner, so adding oracle support for a variant makes `matrix.models: [oracle]` and mixed sweeps report that variant in the Oracle Reference table.

## Suggested Future Variants

The architecture is ready for variants such as relation skew and entity popularity. Add them one at a time with a config example and a short sanity check so benchmark results remain interpretable.
