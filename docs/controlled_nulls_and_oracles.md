# Controlled Nulls And Oracles

The controlled variants are diagnostic synthetic processes. They are designed to isolate one source of signal at a time, not to be realistic temporal knowledge graphs.

## Fixed-Edge Null

`fixed_null` is a directed, multirelational fixed-edge negative control. At each timestamp, it samples exactly `m_t` labelled triples from `V x R x V`, without replacement. Self-loops are excluded by default with `allow_self_loops: false`.

The default edge budget is derived from the requested dataset size relative to the admissible fact horizon:

```yaml
generation:
  observation_density: 1e-4
```

The total generated row count is `round(n_fact * observation_density)`, where `n_fact = (n_entities^2 - n_entities) * n_relations` when self-loops are disabled. That total is distributed as evenly as possible across the `time_span`. An explicit `edges_per_ts` or `edge_budget` list of length `time_span` can be provided instead. Edge budgets are validated against the admissible labelled-triple count.
For `fixed_null`, homophily variants, recurrence variants, and periodicity variants, an explicit `edge_budget` takes precedence over `edges_per_ts`, which takes precedence over `observation_density`.

## Persistent And Break Pairs

Each non-null mechanism has two published labels. `_persistent` keeps the relevant influence constant across time, which tests whether a model can exploit a stable data-generating property at all. `_break` changes the relevant structure or influence at a configured break timestamp, which tests whether a model can adapt when a once-useful property changes abruptly. The article sweeps use `shift_ts: 67` for the default 100-timestamp preset. Persistent variants use single constant parameters (`gamma`, `rho`, or the periodicity `seasonality_pattern` plus nested `H` and `L` controls). Homophily break keeps a constant `gamma` and changes class structure; recurrence break keeps a constant `rho` and changes the remembered prior-fact set; periodicity break uses pre/post pattern and support controls.

## Homophily Variants

`homophily_persistent` and `homophily_break` assign each entity to a seeded latent class. Same-class triples receive log weight:

```text
gamma * I[class_t(src) == class_t(dst)]
```

In the persistent variant, `class_t` is the same class assignment for every timestamp. In the break variant, `gamma` remains constant, but at `shift_ts` the generator selects `round(n_classes * class_dissolving_share)` latent classes, dissolves all entities in those classes, and randomly reallocates those entities among the same selected class labels. Entities in non-dissolved classes keep their class assignment, and the total number of classes remains `n_classes`. `class_dissolving_share` is inclusive `[0, 1]`, so `0` leaves the class structure unchanged and `1` reallocates every class. The relation label remains part of the labelled triple, and each timestamp still has exactly `m_t` edges unless an explicit edge budget is configured.

## Recurrence Variants

`recurrence_persistent` and `recurrence_break` change the probability of triples in the remembered prior-fact set. The binary mode uses:

```text
rho * I[(src, rel, dst) is in H_t before ts]
```

In the persistent variant, `H_t` is the set of all previously observed triples. In the break variant, `rho` remains constant, but at `shift_ts` the generator removes `round(|H_t| * memory_loss_share)` remembered triples from `H_t` before sampling that timestamp. `memory_loss_share` is inclusive `[0, 1]`, so `0` leaves recurrence memory unchanged and `1` clears it. The decayed mode uses the same break-time memory loss after scores are decayed for `shift_ts`; surviving remembered triples keep their decayed scores, and forgotten triples can re-enter `H_t` if sampled later. Sampling is without replacement within each timestamp, while triples may be observed again at later timestamps.

## Periodicity Variants

`periodicity_persistent` and `periodicity_break` are fixed-edge null variants with timestamp-dependent support rather than an additional log-weight effect. Each active periodicity phase defines two seeded signal supports, `H` and `L`. Each signal has its own nested `subset_entities` and `subset_relations` controls, and the two signal subsets are sampled independently. Both fractions must lie in `(0, 1)`.

The timestamp support is controlled by `seasonality_pattern`, a non-empty list containing only `H`, `L`, and `N`. The pattern starts at timestamp `0` and repeats until `time_span` is exhausted:

```text
active_label(ts) = seasonality_pattern[ts % len(seasonality_pattern)]
```

At `H` or `L` timestamps, the generator samples uniformly without replacement from that label's `E_subset x R_subset x E_subset`, excluding self-loops when `allow_self_loops: false`. At `N` timestamps, it samples uniformly without replacement from the full admissible labelled-triple universe.

In `periodicity_persistent`, `seasonality_pattern`, `H`, and `L` stay constant for the full time span. In `periodicity_break`, the controls are split into `seasonality_pattern_pre`, `seasonality_pattern_post`, `H_pre`, `H_post`, `L_pre`, and `L_post`. The active phase changes at `shift_ts`. For each signal label, the smaller pre/post entity or relation subset is nested inside the larger counterpart; equal shares produce identical pre/post subsets.

Sweep reporting groups periodicity validation/test MRR by active label (`H`, `L`, and `N`). This only adds breakdowns to run artifacts and Markdown summaries; it does not change generation, filtered negatives, ranking, tie handling, tuning, early stopping, or checkpoint selection, which continue to use total validation MRR.

## Oracle And Random References

The oracle is not a trained model and does not alter trained-model evaluation. Model validation/test `MRR` and `hits@k` are still computed by the existing TGB-style filtered ranking code. The same generator reference can also be selected explicitly with `model: oracle` or `matrix.models: [oracle]`.

Each run writes a separate `oracle_metrics.json` artifact next to `metrics.json`. Reference metrics reuse the same validation/test split and filtered negative candidate sets as model evaluation. For tail queries, the oracle scores each candidate with the full known per-triple log weight from the timestamp's controlled generator, using only history before the query timestamp when the generator is history-dependent. For recurrence break, that history replay applies the same decay and deterministic memory loss at `shift_ts` as generation. Inverse-relation queries are mapped back to the corresponding original relation before scoring. Sweep summaries show the Oracle Reference and Relative To Oracle sections only when `oracle` is included in `matrix.models`; `models: [oracle]` produces the oracle reference without a main model-results table.

For `fixed_null`, all admissible candidates within a timestamp have equal generator score, so oracle and random references are expected to coincide up to finite candidate effects.
For `periodicity_persistent` and `periodicity_break`, candidates inside the timestamp's active `H`, `L`, or `N` support receive the same uniform generator score, while candidates outside that support receive `-inf`.

Tie handling is intentionally fair to tied-score methods. When the positive candidate is tied with negatives, the evaluator treats the positive as uniformly distributed over the tied ranks and reports expected `MRR` and expected `hits@k`. This treats all models consistently and is important for discrete or sampling-based scorers, such as the oracle and recurrency baseline, which often score large candidate subsets equally.
