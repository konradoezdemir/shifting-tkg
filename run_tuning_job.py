#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path
from typing import Any

import yaml

import runners  # noqa: F401 - imports register available model runners
from runners.registry import get_runner
from tuning import (
    candidate_configs_for_base,
    format_tune_parameters,
    load_tune_config,
    loop_tuning_enabled,
    sweep_override_from_parameters,
)


def load_yaml(path: str | Path) -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Top-level config must be a mapping/object: {cfg_path}")
    return data


def save_yaml(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def candidate_output_template(config: dict[str, Any], tune_label: str) -> str:
    tuning = config.get("tuning", {})
    base_template = (
        tuning.get("output_dir")
        if isinstance(tuning, dict) and tuning.get("output_dir")
        else "results/tuning/{model}/{variant}_{size}/{dataset_id}/tune_seed_{seed}"
    )
    return f"{base_template}/candidates/{tune_label}"


def candidate_output_dir_from_runner(runner: Any, record: dict[str, Any]) -> Path:
    if getattr(runner, "output_dir", None) is not None:
        return Path(runner.output_dir)
    checkpoint_path = str(record.get("checkpoint_path", ""))
    if checkpoint_path:
        return Path(checkpoint_path).parent.parent
    raise ValueError("Could not resolve candidate output directory.")


def metric(record: dict[str, Any], name: str, default: float = float("nan")) -> float:
    metrics = record.get("metrics", record)
    try:
        return float(metrics.get(name, default))
    except (TypeError, ValueError):
        return default


def validation_score(record: dict[str, Any]) -> float:
    value = metric(record, "best_val_mrr", float("-inf"))
    if value != value:
        return float("-inf")
    return value


def run_candidate(config: dict[str, Any]) -> tuple[dict[str, Any], Path]:
    runner_cls = get_runner(str(config["model"]))
    runner = runner_cls(config)
    record = runner.run()
    output_dir = candidate_output_dir_from_runner(runner, record)
    save_yaml(config, output_dir / "config.yaml")
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    del runner
    gc.collect()
    return record, output_dir


def concrete_config(config: dict[str, Any]) -> dict[str, Any]:
    concrete = copy.deepcopy(config)
    concrete.pop("skip_test_eval", None)
    return concrete


def tune_root_from_candidate_dir(candidate_dir: Path) -> Path:
    if candidate_dir.parent.name != "candidates":
        raise ValueError(f"Unexpected candidate output layout: {candidate_dir}")
    return candidate_dir.parent.parent


def candidate_row(record: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    config = record.get("config", {})
    tuning = config.get("tuning", {}) if isinstance(config, dict) else {}
    parameters = tuning.get("parameters", {}) if isinstance(tuning, dict) else {}
    return {
        "tune_label": str(tuning.get("label", "default")) if isinstance(tuning, dict) else "default",
        "parameters": dict(parameters) if isinstance(parameters, dict) else {},
        "best_val_mrr": metric(record, "best_val_mrr"),
        "test_mrr": metric(record, "test_mrr"),
        "test_hits1": metric(record, "test_hits1"),
        "test_hits3": metric(record, "test_hits3"),
        "test_hits10": metric(record, "test_hits10"),
        "test_evaluation_skipped": bool(record.get("metrics", {}).get("test_evaluation_skipped", False)),
        "output_dir": str(output_dir),
    }


def write_report(rows: list[dict[str, Any]], selected_label: str, out_path: Path) -> None:
    lines = [
        "# Tuning Report",
        "",
        f"Selected config: `{selected_label}`",
        "",
        "Test metrics are `nan` during tuning because candidate test evaluation is intentionally skipped.",
        "",
        "| tune_label | best_val_mrr | test_mrr | test_hits1 | test_hits3 | test_hits10 | test_skipped | parameters | output_dir |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["tune_label"]),
                    f"{row['best_val_mrr']:.12g}",
                    f"{row['test_mrr']:.12g}",
                    f"{row['test_hits1']:.12g}",
                    f"{row['test_hits3']:.12g}",
                    f"{row['test_hits10']:.12g}",
                    str(row["test_evaluation_skipped"]),
                    format_tune_parameters(row["parameters"]),
                    str(row["output_dir"]),
                ]
            )
            + " |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_tuning_job(config_path: str | Path) -> dict[str, Any]:
    base_config = load_yaml(config_path)
    if not loop_tuning_enabled(base_config):
        raise ValueError("Config is not a looped tuning config. Expected tuning.mode: loop.")

    tuning = base_config["tuning"]
    tune_cfg = load_tune_config(tuning["tune_config"])
    candidate_configs = candidate_configs_for_base(base_config, tune_cfg)
    if not candidate_configs:
        raise ValueError("No tuning candidates were produced.")

    candidate_results: list[tuple[dict[str, Any], Path]] = []
    for idx, candidate in enumerate(candidate_configs, start=1):
        tune_label = str(candidate.get("tuning", {}).get("label", f"candidate_{idx}"))
        candidate = copy.deepcopy(candidate)
        candidate["output_dir"] = candidate_output_template(base_config, tune_label)
        candidate["skip_test_eval"] = True
        print(f"[tuning] candidate {idx}/{len(candidate_configs)}: {tune_label}")
        record, output_dir = run_candidate(candidate)
        candidate_results.append((record, output_dir))

    candidate_results.sort(key=lambda item: validation_score(item[0]), reverse=True)
    best_record, best_output_dir = candidate_results[0]
    tune_root = tune_root_from_candidate_dir(best_output_dir)
    best_config = concrete_config(best_record["config"])
    best_tuning = best_config.get("tuning", {})
    best_parameters = best_tuning.get("parameters", {}) if isinstance(best_tuning, dict) else {}
    model = str(best_config.get("model", ""))

    rows = [candidate_row(record, output_dir) for record, output_dir in candidate_results]
    metadata = {
        "model": model,
        "variant": best_config.get("synthetic_dataset", {}).get("variant"),
        "size": best_config.get("synthetic_dataset", {}).get("size"),
        "tune_seed": best_config.get("seed"),
        "selected_tune_label": str(best_tuning.get("label", "default")) if isinstance(best_tuning, dict) else "default",
        "selected_parameters": best_parameters,
        "best_val_mrr": metric(best_record, "best_val_mrr"),
        "test_evaluation_skipped": True,
        "best_test_metrics": {
            key: metric(best_record, key)
            for key in ("test_mrr", "test_hits1", "test_hits3", "test_hits10")
        },
        "selected_output_dir": str(best_output_dir),
        "selected_run_record": str(tune_root / "selected_run_record.json"),
        "best_config": str(tune_root / "best_config.yaml"),
        "sweep_override": sweep_override_from_parameters(model, best_parameters),
        "candidates": rows,
    }

    save_yaml(best_config, tune_root / "best_config.yaml")
    selected_record = dict(best_record)
    selected_record["tuning_job"] = metadata
    save_json(selected_record, tune_root / "selected_run_record.json")
    save_json(metadata, tune_root / "tuning_metadata.json")
    write_report(rows, metadata["selected_tune_label"], tune_root / "tuning_report.md")
    print("Final run record:")
    print(json.dumps(best_record["metrics"], indent=2, sort_keys=True))
    print(f"[tuning] selected {metadata['selected_tune_label']} with best_val_mrr={metadata['best_val_mrr']:.6f}")
    print(f"[tuning] wrote {tune_root / 'best_config.yaml'}")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one looped synthetic TKG tuning job.")
    parser.add_argument("--config", required=True, help="Path to looped tuning YAML config")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_tuning_job(args.config)


if __name__ == "__main__":
    main()
