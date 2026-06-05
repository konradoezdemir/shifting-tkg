#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import itertools
import json
import re
from pathlib import Path
from typing import Any

import yaml

import runners  # noqa: F401 - imports register available model runners
from runners.registry import get_runner
from tuning import (
    annotate_loop_tuning_config,
    annotate_tuning,
    candidate_configs_for_base,
    load_tune_config,
    sync_tlogic_score_args,
    tune_config_path,
    tune_seed,
    tuning_enabled,
)


def load_yaml(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("Top-level sweep config must be a mapping/object.")
    return data


def deep_update(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def model_defaults(model_name: str) -> dict[str, Any]:
    if model_name == "oracle":
        return {}

    if model_name == "timetraveler":
        return {
            "model": {
                "ent_dim": 80,
                "rel_dim": 100,
                "state_dim": 100,
                "hidden_dim": 100,
                "time_dim": 20,
                "entities_embeds_method": "dynamic",
                "path_length": 3,
                "max_action_num": 30,
                "beam_size": 100,
                "Lambda": 0.0,
                "Gamma": 0.95,
                "Ita": 0.01,
                "Zita": 0.9,
            },
            "training": {
                "n_epochs": 50,
                "patience": 20,
                "evaluate_every": 1,
                "batch_size": 512,
                "lr": 0.001,
                "clip_gradient": 10.0,
                "num_workers": 0,
            },
            "runtime": {
                "repo_path": "external/TITer",
            },
        }

    if model_name == "edgebank":
        return {
            "memory": {
                "memory_mode": "unlim_mem",
                "window_mode": "fixed",
                "memory_span": 0.15,
                "learn_through_time": True,
            },
            "runtime": {
                "repo_path": "external/DGB",
            },
        }

    if model_name == "dimnet":
        return {
            "model": {
                "history_len": 5,
                "topk": 50,
                "input_dim": 128,
                "num_head": 1,
                "message_func": "transe",
                "aggregate_func": "pna",
                "num_ly": 3,
                "short_cut": True,
                "layer_norm": True,
                "activation": "rrelu",
                "input_dropout": 0.2,
                "hidden_dropout": 0.2,
                "feat_dropout": 0.2,
            },
            "training": {
                "n_epochs": 50,
                "patience": 20,
                "evaluate_every": 1,
                "lr": 0.001,
                "decay": 0.0001,
                "grad_norm": 1.0,
            },
            "runtime": {
                "repo_path": "external/DiMNet",
            },
        }

    if model_name == "cogntke":
        return {
            "model": {
                "model_class_name": "TRED_GNN20",
                "n_layer": 3,
                "window_size": 10,
                "hidden_dim": 64,
                "max_global_window_size": 5000,
                "attention_dim": 5,
                "act": "idd",
                "dropout": 0.25,
                "time_dim": 16,
                "lamb": 0.00012,
            },
            "training": {
                "n_epochs": 50,
                "patience": 20,
                "evaluate_every": 1,
                "batch_size": 128,
                "lr": 0.005,
                "grad_norm": 1.0,
            },
            "runtime": {
                "repo_path": "external/CognTKE",
            },
        }

    if model_name == "recurrency_baseline":
        return {
            "scoring": {
                "window": 0,
                "include_psi": True,
                "include_xi": True,
                "lmbda_psi": 0.1,
                "alpha": 0.99999,
            },
            "tuning": {
                "learn_lmbda_psi": True,
                "learn_alpha": True,
            },
            "runtime": {
                "repo_path": "external/recurrency_baseline_tkg",
            },
        }

    if model_name == "tlogic":
        return {
            "learning": {
                "rule_lengths": [1, 2, 3],
                "num_walks": 200,
                "transition_distr": "exp",
            },
            "application": {
                "window": 50,
                "top_k": 20,
                "min_conf": 0.01,
                "min_body_supp": 2,
                "lmbda": 0.1,
                "alpha": 1.0,
                # "score_args": [0.1, 0.0],
            },
            "runtime": {
                "repo_path": "external/TLogic",
            },
        }

    common_model = {
        "model": {
            "decoder": "convtranse",
            "encoder": "uvrgcn",
            "n_hidden": 200,
            "n_layers": 2,
            "n_bases": 100,
            "n_basis": 100,
            "dropout": 0.2,
        },
        "training": {
            "n_epochs": 50,
            "patience": 20,
            "train_history_len": 4,
            "test_history_len": 4,
            "evaluate_every": 1,
            "grad_norm": 1.0,
            "lr": 0.001,
            "task_weight": 0.7 if model_name == "regcn" else 1.0,
        },
        "dropout": {"input_dropout": 0.2, "hidden_dropout": 0.2, "feat_dropout": 0.2},
        "architecture": {"self_loop": True, "skip_connect": False, "layer_norm": True},
        "logging": {"log_per_rel": False},
    }
    if model_name == "regcn":
        common_model["architecture"]["aggregation"] = "none"
        common_model["regularization"] = {"weight": 0.5, "discount": 1.0, "angle": 10}
        common_model["runtime"] = {
            "batch_size": 1,
            "repo_path": "external/RE-GCN",
            "test": False,
            "run_analysis": False,
            "run_statistic": False,
            "multi_step": False,
            "topk": 10,
            "add_static_graph": False,
            "add_rel_word": False,
            "relation_evaluation": False,
            "relation_prediction": False,
            "entity_prediction": True,
            "split_by_relation": False,
            "dilate_len": 1,
            "grid_search": False,
            "tune": "n_hidden,n_layers,dropout,n_bases",
            "num_k": 500,
            "run_nr": 1,
        }
    else:
        raise ValueError(f"Unsupported model in sweep defaults: {model_name}")
    return common_model


def build_run_config(sweep_cfg: dict[str, Any], model: str, variant: str, size: str, seed: int) -> dict[str, Any]:
    base = copy.deepcopy(sweep_cfg.get("base", {}))
    config = {
        "model": model,
        "seed": seed,
        "device": base.get("device", "cuda"),
        "output_dir": base.get(
            "output_dir",
            "results/sweeps/{model}/{variant}_{size}/{dataset_id}/seed_{seed}",
        ),
        "tie_handling": base.get("tie_handling", "expected_rank"),
        "test_only": False,
        "checkpoint_path": None,
        "synthetic_dataset": {
            "name": f"{variant}_{size}",
            "variant": variant,
            "size": size,
            "root_dir": "synthetic_data",
            "split": {"val_ratio": 0.15, "test_ratio": 0.15},
            "generation": {"seed": 0},
        },
    }
    defaults = model_defaults(model)
    if defaults:
        config[model] = defaults
    deep_update(config, base)
    deep_update(config, sweep_cfg.get("overrides", {}).get(model, {}))
    deep_update(config, sweep_cfg.get("variant_overrides", {}).get(variant, {}))
    config["model"] = model
    config["seed"] = seed
    config["synthetic_dataset"]["variant"] = variant
    config["synthetic_dataset"]["size"] = size
    config["synthetic_dataset"]["name"] = f"{variant}_{size}"
    if model == "tlogic":
        sync_tlogic_score_args(config)
    return config


def iter_run_configs(sweep_cfg: dict[str, Any]):
    matrix = sweep_cfg.get("matrix", {})
    models = matrix.get("models", ["regcn"])
    variants = matrix.get("variants", ["fixed_null"])
    sizes = matrix.get("sizes", ["small"])
    seeds = matrix.get("seeds", [1])
    if tuning_enabled(sweep_cfg):
        tune_path = tune_config_path(sweep_cfg)
        tune_cfg = load_tune_config(tune_path)
        seed = tune_seed(sweep_cfg)
        for model, variant, size in itertools.product(models, variants, sizes):
            run_config = build_run_config(sweep_cfg, str(model), str(variant), str(size), int(seed))
            candidates = candidate_configs_for_base(run_config, tune_cfg)
            if len(candidates) > 1 or (candidates and candidates[0].get("tuning", {}).get("enabled", False)):
                yield annotate_loop_tuning_config(run_config, tune_path, len(candidates))
            else:
                yield annotate_tuning(run_config, enabled=False, parameters={}, label="default")
        return

    for model, variant, size, seed in itertools.product(models, variants, sizes, seeds):
        run_config = build_run_config(sweep_cfg, str(model), str(variant), str(size), int(seed))
        yield annotate_tuning(run_config, enabled=False, parameters={}, label="default")


def run_label(config: dict[str, Any], index: int) -> str:
    model = str(config["model"])
    dataset = config["synthetic_dataset"]
    variant = str(dataset["variant"])
    size = str(dataset["size"])
    seed = str(config["seed"])
    tuning = config.get("tuning", {})
    tune_label = str(tuning.get("label", "default")) if isinstance(tuning, dict) else "default"
    tune_suffix = "" if tune_label == "default" else f"_tune_{tune_label}"
    raw = f"{index:04d}_{model}_{variant}_{size}_seed_{seed}{tune_suffix}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)


def write_run_configs(
    sweep_cfg: dict[str, Any],
    output_dir: str | Path,
    manifest_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for idx, config in enumerate(iter_run_configs(sweep_cfg), start=1):
        label = run_label(config, idx)
        config_path = output_dir / f"{label}.yaml"
        with config_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, sort_keys=False)
        dataset = config["synthetic_dataset"]
        tuning = config.get("tuning", {})
        records.append(
            {
                "index": idx,
                "label": label,
                "config_path": str(config_path),
                "model": config["model"],
                "variant": dataset["variant"],
                "size": dataset["size"],
                "seed": config["seed"],
                "output_dir_template": config["output_dir"],
                "tuning": tuning if isinstance(tuning, dict) else {},
            }
        )
    if manifest_path is not None:
        manifest_path = Path(manifest_path)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(records, indent=2, sort_keys=True), encoding="utf-8")
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a synthetic TKG benchmark sweep.")
    parser.add_argument("--sweep", required=True, help="Path to sweep YAML")
    parser.add_argument("--dry-run", action="store_true", help="Print expanded configs without running")
    parser.add_argument("--write-configs", help="Directory where expanded per-run YAML configs are written")
    parser.add_argument("--manifest", help="Optional path for the JSON manifest created with --write-configs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sweep_cfg = load_yaml(args.sweep)
    if args.write_configs:
        records = write_run_configs(sweep_cfg, args.write_configs, args.manifest)
        for record in records:
            print(record["config_path"])
        return

    records = []
    for run_idx, run_config in enumerate(iter_run_configs(sweep_cfg), start=1):
        print(
            f"[sweep] run {run_idx}: model={run_config['model']} "
            f"variant={run_config['synthetic_dataset']['variant']} "
            f"size={run_config['synthetic_dataset']['size']} seed={run_config['seed']} "
            f"tune={run_config.get('tuning', {}).get('label', 'default')}"
        )
        if args.dry_run:
            print(json.dumps(run_config, indent=2, sort_keys=True))
            continue
        runner_cls = get_runner(run_config["model"])
        records.append(runner_cls(run_config).run())
    if not args.dry_run:
        print(json.dumps([record["metrics"] for record in records], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
