# shifting-tkg

Code for the article "Temporal Knowledge Graph Forecasting under Distribution Shifts: A Synthetic Evaluation".

This repository contains the synthetic temporal knowledge graph (TKG) data generators and benchmark pipeline used in the paper. It is intended for readers who want to generate the synthetic datasets directly, rerun the published sweep setup, or adapt the controlled data-generating processes.

Generated datasets, checkpoints, metrics, Slurm logs, and sweep outputs are intentionally not versioned. They are regenerated under ignored directories such as `synthetic_data/`, `results/`, and `slurm_outs/`.

## Appendix

The appendix can be found here: [View PDF](Appendix_for_Temporal_Knowledge_Graph_Forecasting_under_Distribution_Shifts__A_Synthetic_Evaluation.pdf)

## Repository Map

- `generate_synthetic.py`: generate a synthetic dataset CSV and metadata without running a model.
- `main.py`: run one YAML-defined model or oracle experiment.
- `sweep.py`: expand model x variant x size x seed sweep matrices.
- `collect_sweep_results.py`: aggregate sweep outputs into CSV and Markdown summaries.
- `synthetic/`: controlled synthetic generators, dataset cache logic, oracle metadata, and negative sampling.
- `tgb_like/`: local TGB-style split, evaluation, and serialization helpers.
- `models/` and `runners/`: thin adapters around upstream model code and shared benchmark runners.
- `configs/`: single-run examples, generation-only config, tuning grid, and sweep YAMLs.
- `external/`: upstream model repositories tracked as git submodules.
- `jobs/`: optional Slurm helpers for sweep submission and collection.
- `docs/`: notes for extending models and synthetic variants.

## Setup

Clone with submodules:

```bash
git clone --recurse-submodules https://github.com/konradoezdemir/shifting-tkg.git
cd shifting-tkg
```

If the repository was cloned without submodules:

```bash
git submodule update --init --recursive
```

Install the common Python dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`torch`, `dgl`, and `torch-geometric` often need CUDA- and platform-specific wheels. If installation fails, install those packages following their upstream instructions, then rerun `pip install -r requirements.txt` for the remaining dependencies.

## Generate Synthetic Data

Generate the default example dataset:

```bash
python generate_synthetic.py --config configs/generation.yaml
```

The command writes a content-addressed dataset directory under `synthetic_data/`, including an edge-list CSV and `metadata.json`. The config may either contain a top-level `synthetic_dataset` block or be the dataset block itself.

The built-in controlled variants are:

- `fixed_null`
- `homophily_persistent` and `homophily_break`
- `recurrence_persistent` and `recurrence_break`
- `periodicity_persistent` and `periodicity_break`

## Run Experiments

Run a single config:

```bash
python main.py --config configs/edgebank.yaml
```

Run only the generator oracle:

```bash
python main.py --config configs/oracle.yaml
```

For custom oracle runs, use any normal run config and set `model: oracle`.

Preview the controlled sweep:

```bash
python sweep.py --sweep configs/sweeps/controlled_variants_sweep.yaml --dry-run
```

Run the sweep locally:

```bash
python sweep.py --sweep configs/sweeps/controlled_variants_sweep.yaml
```

Submit the configured sweep on a Slurm cluster:

```bash
bash jobs/submit_synthetic_sweep.sh
```

The sweep collector writes `summary.csv` and `summary.md` for mean and standard deviation across seeds. Periodicity summaries also report performance by active signal label.

## Modelling Setup

All article-scale synthetic datasets use `n_entities=2500`, `n_relations=16`, and `time_span=100`. With self-referential facts excluded, the admissible fact universe has `(2500^2 - 2500) * 16 = 9996 * 10^4` labelled facts. The observation ratio is `1e-4`, which yields `9996` facts in total, simplified as about `100` facts per timestamp. Break events are fixed at `shift_ts=67` so models see three post-break timestamps during training.

The recurrence variants use decay `0.95` and recurrence strength `rho=7.5`. In `recurrence_break`, 50% of the accumulated recurrence memory is reset at the break.

The homophily variants use `250` latent entity classes, corresponding to an average class size of `10`, and homophily strength `gamma=7.5`. In `homophily_break`, 50% of the class structure is reorganized at the break.

The periodicity variants use labels `H`, `L`, and `N`, where `H` and `L` denote restricted signal supports and `N` denotes the full admissible universe. The persistent pattern is `[H, L, N, L]`; `H` uses `30` entities and `2` relations, while `L` uses `45` entities and `4` relations. The break setting starts with the same pattern and support sizes. At `shift_ts=67`, the pattern changes to `[N, H, L, L]`, `H` expands to `90` entities and `8` relations, and `L` expands to `60` entities and `4` relations.

Datasets are split by timestamp into train, validation, and test sets with a `70:15:15` ratio. Preprocessing adds inverse edges so head and tail prediction can both be evaluated in a tail-prediction format.

Evaluation reports time-aware MRR and Hits@k. Tie handling uses expected rank under uniform ordering within tied score groups, which is important for the oracle and other discrete scorers that may assign identical scores to many candidates.

## Models And References

The benchmark includes RE-GCN, TLogic, TimeTraveler, DiMNet, CognTKE, EdgeBank-RX, the Recurrency Baseline, random guessing, and the generator oracle. Upstream implementations are tracked as submodules:

- `external/RE-GCN`
- `external/TLogic`
- `external/TITer`
- `external/DiMNet`
- `external/CognTKE`
- `external/DGB`
- `external/recurrency_baseline_tkg`

The local `models/` adapters load upstream code from these submodules and translate it into the shared runner API. `runtime.repo_path` can still be overridden in YAML when a checkout lives elsewhere.

## Extending

See `docs/adding_synthetic_variants.md` for the generator contract and `docs/adding_models.md` for runner integration notes.
