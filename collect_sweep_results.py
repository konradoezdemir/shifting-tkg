#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import yaml

from tuning import format_tune_parameters


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def metric_value(record: dict[str, Any], metric: str) -> float:
    metrics = record.get("metrics", record)
    if metric not in metrics:
        raise KeyError(f"Metric '{metric}' missing from {record.get('checkpoint_path', '<record>')}")
    return float(metrics[metric])


def format_mean_std(values: list[float], digits: int = 2, scale: float = 100.0) -> str:
    if not values:
        return ""
    avg = scale * mean(values)
    sd = scale * (stdev(values) if len(values) > 1 else 0.0)
    return f"{avg:.{digits}f} ({sd:.{digits}f})"


def format_relative_pct(model_values: list[float], oracle_values: list[float], digits: int = 2) -> str:
    if not model_values or not oracle_values:
        return ""
    oracle_mean = mean(oracle_values)
    if oracle_mean == 0.0:
        return ""
    return f"{100.0 * mean(model_values) / oracle_mean:.{digits}f}"


def oracle_metric_name(metric: str) -> str:
    if metric.startswith("test_"):
        return f"test_oracle_{metric[len('test_'):]}"
    if metric.startswith("val_"):
        return f"val_oracle_{metric[len('val_'):]}"
    return f"oracle_{metric}"


def random_metric_name(metric: str) -> str:
    if metric.startswith("test_"):
        return f"test_random_{metric[len('test_'):]}"
    if metric.startswith("val_"):
        return f"val_random_{metric[len('val_'):]}"
    return f"random_{metric}"


def runtime_minutes(record: dict[str, Any]) -> float | None:
    metrics = record.get("metrics", record)
    if "runtime_minutes" in metrics:
        return float(metrics["runtime_minutes"])
    if "runtime_seconds" in metrics:
        return float(metrics["runtime_seconds"]) / 60.0
    return None


def format_parameter_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.12g}"
    if isinstance(value, list):
        if len(value) <= 8:
            return json.dumps(value, sort_keys=True)
        if value and all(item == value[0] for item in value):
            return f"{json.dumps(value[0], sort_keys=True)} repeated {len(value)} times"
        preview = [*value[:3], "...", *value[-3:]]
        return f"{json.dumps(preview, sort_keys=True)} (len={len(value)})"
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    if value is None:
        return ""
    return str(value)


def load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def resolve_config_path(config_path: str, manifest: Path | None = None) -> Path:
    path = Path(config_path)
    if path.is_absolute():
        return path
    candidates = [Path.cwd() / path]
    if manifest is not None:
        candidates.append(manifest.parent / path)
        candidates.append(manifest.parent.parent / path)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def load_manifest(manifest: Path) -> list[dict[str, Any]]:
    entries = load_json(manifest)
    if not isinstance(entries, list):
        raise ValueError(f"Manifest must be a list: {manifest}")
    return entries


def manifest_generation_overrides(entry: dict[str, Any], manifest: Path | None = None) -> dict[str, Any]:
    config_path = resolve_config_path(str(entry["config_path"]), manifest)
    run_config = load_yaml(config_path)
    generation = run_config.get("synthetic_dataset", {}).get("generation", {})
    return dict(generation) if isinstance(generation, dict) else {}


def resolved_manifest_generation(entry: dict[str, Any], manifest: Path | None = None) -> dict[str, Any]:
    from synthetic.variants import resolve_synthetic_dataset_config

    config_path = resolve_config_path(str(entry["config_path"]), manifest)
    run_config = load_yaml(config_path)
    dataset_cfg = resolve_synthetic_dataset_config(run_config["synthetic_dataset"])
    return dict(dataset_cfg["generation"])


def generation_overrides_match(record: dict[str, Any], manifest_generation: dict[str, Any]) -> bool:
    cfg = record.get("config", {})
    dataset = cfg.get("synthetic_dataset", {}) if isinstance(cfg, dict) else {}
    record_generation = dataset.get("generation", {}) if isinstance(dataset, dict) else {}
    if not isinstance(record_generation, dict):
        return False
    return all(record_generation.get(key) == value for key, value in manifest_generation.items())


def tuning_metadata(entry_or_record: dict[str, Any]) -> dict[str, Any]:
    if "config" in entry_or_record and isinstance(entry_or_record.get("config"), dict):
        tuning = entry_or_record["config"].get("tuning", {})
    else:
        tuning = entry_or_record.get("tuning", {})
    return dict(tuning) if isinstance(tuning, dict) else {}


def tuning_parameters(entry_or_record: dict[str, Any]) -> dict[str, Any]:
    tuning = tuning_metadata(entry_or_record)
    parameters = tuning.get("parameters", {})
    return dict(parameters) if isinstance(parameters, dict) else {}


def tuning_label(entry_or_record: dict[str, Any]) -> str:
    tuning = tuning_metadata(entry_or_record)
    return str(tuning.get("label", "default"))


def tuning_matches(record: dict[str, Any], manifest_entry: dict[str, Any]) -> bool:
    entry_tuning = tuning_metadata(manifest_entry)
    if not entry_tuning:
        return True
    record_tuning = tuning_metadata(record)
    return (
        bool(record_tuning.get("enabled", False)) == bool(entry_tuning.get("enabled", False))
        and tuning_label(record) == tuning_label(manifest_entry)
        and tuning_parameters(record) == tuning_parameters(manifest_entry)
    )


def is_loop_tuning_entry(entry: dict[str, Any]) -> bool:
    tuning = tuning_metadata(entry)
    return bool(tuning.get("enabled", False)) and str(tuning.get("mode", "")).strip().lower() == "loop"


def collect_manifest_variant_parameters(
    manifest: Path,
) -> list[tuple[str, str, dict[str, Any]]]:
    rows: list[tuple[str, str, dict[str, Any]]] = []
    seen: set[tuple[str, str]] = set()
    for entry in load_manifest(manifest):
        variant = str(entry["variant"])
        size = str(entry["size"])
        key = (variant, size)
        if key in seen:
            continue
        seen.add(key)
        rows.append((variant, size, resolved_manifest_generation(entry, manifest)))
    return rows


def collect_data_variant_parameters(
    records: list[dict[str, Any]],
    manifest: Path | None = None,
) -> list[tuple[str, str, dict[str, Any]]]:
    if manifest is not None:
        return collect_manifest_variant_parameters(manifest)

    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records:
        variant = str(record.get("_variant", ""))
        size = str(record.get("_size", ""))
        metadata = record.get("dataset_metadata", {})
        if isinstance(metadata, dict) and isinstance(metadata.get("generation"), dict):
            params = dict(metadata["generation"])
        else:
            cfg = record.get("config", {})
            dataset = cfg.get("synthetic_dataset", {}) if isinstance(cfg, dict) else {}
            generation = dataset.get("generation", {}) if isinstance(dataset, dict) else {}
            params = dict(generation) if isinstance(generation, dict) else {}
        grouped[(variant, size)] = params
    return [(variant, size, grouped[(variant, size)]) for variant, size in sorted(grouped)]


def data_variant_parameters_csv_rows(
    records: list[dict[str, Any]],
    manifest: Path | None = None,
) -> list[list[str]]:
    parameter_sets = collect_data_variant_parameters(records, manifest)
    if not parameter_sets:
        return []

    rows = [
        ["data_variant_parameters"],
        ["variant", "size", "data_variant", "parameter", "value"],
    ]
    for variant, size, params in parameter_sets:
        data_variant = f"{variant}_{size}"
        for parameter in sorted(params):
            rows.append(
                [
                    variant,
                    size,
                    data_variant,
                    parameter,
                    format_parameter_value(params[parameter]),
                ]
            )
    rows.append([])
    return rows


def mechanism_name(variant: str) -> str:
    for suffix in ("_persistent", "_break"):
        if variant.endswith(suffix):
            return variant[: -len(suffix)]
    return variant


def format_parameter_dict(params: dict[str, Any]) -> str:
    formatted = [f"{parameter}: {format_parameter_value(params[parameter])}" for parameter in sorted(params)]
    return "{" + ", ".join(formatted) + "}"


def data_variant_parameters_markdown_overview(
    records: list[dict[str, Any]],
    manifest: Path | None = None,
) -> list[str]:
    parameter_sets = collect_data_variant_parameters(records, manifest)
    if not parameter_sets:
        return []

    by_mechanism: dict[str, list[tuple[str, str, dict[str, Any]]]] = defaultdict(list)
    for variant, size, params in parameter_sets:
        by_mechanism[mechanism_name(variant)].append((variant, size, params))

    lines = []
    for mechanism in sorted(by_mechanism):
        lines.append(f"<h3><u>{mechanism}</u></h3>")
        for variant, size, params in sorted(by_mechanism[mechanism]):
            data_variant = f"{variant}_{size}"
            lines.append(f"<h4>{data_variant}</h4>")
            lines.append(f"<small>{format_parameter_dict(params)}</small>")
    return lines


def index_run_records(root: Path) -> dict[tuple[str, str, str, int], list[dict[str, Any]]]:
    indexed: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for path in root.rglob("run_record.json"):
        record = load_json(path)
        model, variant, size, seed = record_key(record)
        record["_path"] = str(path)
        record["_model"] = model
        record["_variant"] = variant
        record["_size"] = size
        record["_seed"] = seed
        metadata = record.get("dataset_metadata", {})
        record["_dataset_id"] = str(metadata.get("dataset_id", "")) if isinstance(metadata, dict) else ""
        indexed[(model, variant, size, seed)].append(record)
    return indexed


def index_selected_tuning_records(root: Path) -> dict[tuple[str, str, str, int], list[dict[str, Any]]]:
    indexed: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for path in root.rglob("selected_run_record.json"):
        record = load_json(path)
        model, variant, size, seed = record_key(record)
        record["_path"] = str(path)
        record["_model"] = model
        record["_variant"] = variant
        record["_size"] = size
        record["_seed"] = seed
        metadata = record.get("dataset_metadata", {})
        record["_dataset_id"] = str(metadata.get("dataset_id", "")) if isinstance(metadata, dict) else ""
        indexed[(model, variant, size, seed)].append(record)
    return indexed


def audit_dataset_conflicts(
    root: Path,
    manifest: Path | None,
) -> dict[str, Any]:
    indexed = index_run_records(root)
    if manifest is not None:
        keys = {
            (str(entry["model"]), str(entry["variant"]), str(entry["size"]), int(entry["seed"]))
            for entry in load_manifest(manifest)
        }
    else:
        keys = set(indexed)

    conflicts: list[dict[str, Any]] = []
    for key in sorted(keys):
        records = indexed.get(key, [])
        if len(records) <= 1:
            continue
        datasets: dict[str, list[str]] = defaultdict(list)
        for record in records:
            dataset_id = record.get("_dataset_id") or Path(record["_path"]).parts[-3]
            datasets[dataset_id].append(record["_path"])
        if len(datasets) <= 1:
            continue
        model, variant, size, seed = key
        manifest_generation = {}
        if manifest is not None:
            for entry in load_manifest(manifest):
                entry_key = (str(entry["model"]), str(entry["variant"]), str(entry["size"]), int(entry["seed"]))
                if entry_key == key:
                    manifest_generation = manifest_generation_overrides(entry, manifest)
                    break
        matched_paths = [
            record["_path"]
            for record in records
            if generation_overrides_match(record, manifest_generation)
        ] if manifest_generation else []
        conflicts.append(
            {
                "model": model,
                "variant": variant,
                "size": size,
                "seed": seed,
                "dataset_ids": {dataset_id: paths for dataset_id, paths in sorted(datasets.items())},
                "manifest_generation": manifest_generation,
                "matched_run_records": matched_paths,
            }
        )

    return {
        "conflict_count": len(conflicts),
        "conflicts": conflicts,
    }


def write_audit_report(audit: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def print_audit_summary(audit: dict[str, Any]) -> None:
    conflict_count = int(audit.get("conflict_count", 0))
    if conflict_count == 0:
        print("Dataset audit: no duplicate dataset configs found for collected manifest keys.")
        return
    print(f"Dataset audit: found {conflict_count} manifest key(s) with multiple dataset configs.")
    for conflict in audit.get("conflicts", []):
        dataset_ids = conflict.get("dataset_ids", {})
        print(
            f"  - {conflict['model']} / {conflict['variant']} / {conflict['size']} / seed {conflict['seed']}: "
            f"{len(dataset_ids)} dataset_id(s)"
        )
        for dataset_id, paths in dataset_ids.items():
            print(f"      {dataset_id}: {len(paths)} run_record.json")
        matched = conflict.get("matched_run_records", [])
        if matched:
            print(f"      selected for summary: {matched[0]}")
        elif conflict.get("manifest_generation"):
            print("      selected for summary: none matched manifest generation overrides")


def collect_records(root: Path, manifest: Path | None) -> list[dict[str, Any]]:
    if manifest is None:
        records = []
        for path in root.rglob("run_record.json"):
            record = load_json(path)
            model, variant, size, seed = record_key(record)
            record["_path"] = str(path)
            record["_model"] = model
            record["_variant"] = variant
            record["_size"] = size
            record["_seed"] = seed
            records.append(record)
        return records

    indexed = index_run_records(root)
    selected_tuning_index = index_selected_tuning_records(root)
    records: list[dict[str, Any]] = []
    missing: list[str] = []
    ambiguous: list[str] = []

    for entry in load_manifest(manifest):
        key = (str(entry["model"]), str(entry["variant"]), str(entry["size"]), int(entry["seed"]))
        manifest_generation = manifest_generation_overrides(entry, manifest)
        if is_loop_tuning_entry(entry):
            candidates = selected_tuning_index.get(key, [])
            matched = [record for record in candidates if generation_overrides_match(record, manifest_generation)]
        else:
            candidates = indexed.get(key, [])
            matched = [
                record
                for record in candidates
                if generation_overrides_match(record, manifest_generation) and tuning_matches(record, entry)
            ]

        if not matched:
            missing.append(
                f"No run_record.json matched manifest entry {entry.get('label', key)} "
                f"with generation overrides {manifest_generation}."
            )
            continue

        if len(matched) > 1:
            matched.sort(key=lambda record: Path(record["_path"]).stat().st_mtime, reverse=True)
            ambiguous.append(
                f"Multiple run_record.json files matched manifest entry {entry.get('label', key)}; "
                f"using newest: {matched[0]['_path']}"
            )

        record = dict(matched[0])
        record["_manifest_config_path"] = str(entry.get("config_path", ""))
        record["_manifest_label"] = str(entry.get("label", ""))
        record["_manifest_tuning"] = tuning_metadata(entry)
        records.append(record)

    for message in missing:
        print(f"WARNING: {message}", file=sys.stderr)
    for message in ambiguous:
        print(f"WARNING: {message}", file=sys.stderr)

    return records


def manifest_counts(manifest: Path | None) -> dict[tuple[str, str, str, int], int]:
    if manifest is None:
        return {}
    expected = load_json(manifest)
    counts: dict[tuple[str, str, str, int], int] = defaultdict(int)
    for item in expected:
        counts[(str(item["model"]), str(item["variant"]), str(item["size"]), int(item["seed"]))] += 1
    return counts


def manifest_tuned(manifest: Path | None) -> bool:
    if manifest is None:
        return False
    return any(bool(tuning_metadata(item).get("enabled", False)) for item in load_manifest(manifest))


def record_selection_key(record: dict[str, Any]) -> tuple[str, str, str, int]:
    return record["_model"], record["_variant"], record["_size"], record["_seed"]


def validation_score(record: dict[str, Any]) -> float:
    metrics = record.get("metrics", record)
    value = metrics.get("best_val_mrr", float("-inf"))
    try:
        score = float(value)
    except (TypeError, ValueError):
        return float("-inf")
    if score != score:
        return float("-inf")
    return score


def select_best_tuned_records(records: list[dict[str, Any]], manifest: Path | None) -> list[dict[str, Any]]:
    if not manifest_tuned(manifest):
        return records

    grouped: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    passthrough: list[dict[str, Any]] = []
    for record in records:
        if is_oracle_model(str(record.get("_model", ""))):
            passthrough.append(record)
            continue
        grouped[record_selection_key(record)].append(record)

    selected = list(passthrough)
    for key in sorted(grouped):
        candidates = grouped[key]
        candidates.sort(key=lambda item: (validation_score(item), str(item.get("_manifest_label", ""))), reverse=True)
        chosen = dict(candidates[0])
        chosen["_tuning_selected_from"] = len(candidates)
        selected.append(chosen)
    return sorted(selected, key=lambda record: (record["_model"], record["_variant"], record["_size"], record["_seed"]))


def selected_config_csv_rows(records: list[dict[str, Any]]) -> list[list[str]]:
    rows = [
        ["selected_tuning_configs"],
        ["model", "variant", "size", "seed", "best_val_mrr", "tune_label", "tune_parameters", "selected_from"],
    ]
    selected_rows = []
    for record in non_oracle_records(records):
        tuning = tuning_metadata(record)
        if not tuning.get("enabled", False):
            continue
        selected_rows.append(
            [
                record["_model"],
                record["_variant"],
                record["_size"],
                str(record["_seed"]),
                format_parameter_value(validation_score(record)),
                tuning_label(record),
                format_tune_parameters(tuning_parameters(record)),
                str(record.get("_tuning_selected_from", 1)),
            ]
        )
    if not selected_rows:
        return []
    return rows + selected_rows + [[]]


def selected_config_markdown_table(records: list[dict[str, Any]]) -> list[str]:
    selected_rows = []
    for record in non_oracle_records(records):
        tuning = tuning_metadata(record)
        if not tuning.get("enabled", False):
            continue
        selected_rows.append(
            [
                record["_model"],
                record["_variant"],
                record["_size"],
                str(record["_seed"]),
                format_parameter_value(validation_score(record)),
                tuning_label(record),
                format_tune_parameters(tuning_parameters(record)),
                str(record.get("_tuning_selected_from", 1)),
            ]
        )
    if not selected_rows:
        return []
    header = ["model", "variant", "size", "seed", "best_val_mrr", "tune_label", "tune_parameters", "selected_from"]
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for row in sorted(selected_rows):
        lines.append("| " + " | ".join(row) + " |")
    return lines


def manifest_config_paths(manifest: Path | None) -> set[str]:
    if manifest is None:
        return set()
    expected = load_json(manifest)
    return {str(item["config_path"]) for item in expected if "config_path" in item}


def selected_config_paths(records: list[dict[str, Any]]) -> set[str]:
    return {str(record["_manifest_config_path"]) for record in records if record.get("_manifest_config_path")}


def record_key(record: dict[str, Any]) -> tuple[str, str, str, int]:
    cfg = record.get("config", {})
    dataset = cfg.get("synthetic_dataset", {})
    metrics = record.get("metrics", record)
    model = str(metrics.get("model", cfg.get("model", "")))
    variant = str(metrics.get("variant", dataset.get("variant", "")))
    size = str(metrics.get("size", dataset.get("size", "")))
    seed = int(float(metrics.get("seed", cfg.get("seed", -1))))
    return model, variant, size, seed


def is_oracle_model(model: str) -> bool:
    return model.strip().lower() == "oracle"


def non_oracle_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [record for record in records if not is_oracle_model(str(record.get("_model", "")))]


def oracle_selected(records: list[dict[str, Any]], manifest: Path | None) -> bool:
    if manifest is not None:
        return any(is_oracle_model(str(entry.get("model", ""))) for entry in load_manifest(manifest))
    return any(is_oracle_model(str(record.get("_model", ""))) for record in records)


def oracle_source_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [record for record in records if is_oracle_model(str(record.get("_model", "")))]


def load_oracle_metrics(record: dict[str, Any]) -> dict[str, Any] | None:
    oracle_artifact = record.get("oracle_artifact", {})
    if isinstance(oracle_artifact, dict) and isinstance(oracle_artifact.get("metrics"), dict):
        return oracle_artifact["metrics"]

    candidates = []
    if isinstance(oracle_artifact, dict) and oracle_artifact.get("path"):
        candidates.append(Path(str(oracle_artifact["path"])))
    if record.get("_path"):
        candidates.append(Path(str(record["_path"])).parent / "oracle_metrics.json")

    for path in candidates:
        if path.exists():
            data = load_json(path)
            if isinstance(data, dict):
                return data
    return None


def collect_oracle_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    oracle_records: list[dict[str, Any]] = []
    for record in records:
        metrics = load_oracle_metrics(record)
        if metrics is None:
            continue
        oracle_record = {
            "_model": record["_model"],
            "_variant": record["_variant"],
            "_size": record["_size"],
            "_seed": record["_seed"],
            "metrics": metrics,
        }
        if record.get("_path"):
            oracle_record["_path"] = record["_path"]
        oracle_artifact = record.get("oracle_artifact", {})
        if isinstance(oracle_artifact, dict) and oracle_artifact.get("periodicity_time_metrics_path"):
            oracle_record["periodicity_time_metrics_path"] = str(oracle_artifact["periodicity_time_metrics_path"])
        oracle_records.append(oracle_record)
    return oracle_records


def parse_slurm_run_record(path: Path) -> dict[str, Any] | None:
    marker = "Final run record:"
    text = path.read_text(encoding="utf-8", errors="replace")
    marker_idx = text.rfind(marker)
    if marker_idx < 0:
        return None
    json_text = text[marker_idx + len(marker) :].lstrip()
    if not json_text.startswith("{"):
        return None
    decoder = json.JSONDecoder()
    try:
        metrics, _ = decoder.raw_decode(json_text)
    except json.JSONDecodeError:
        return None
    if not isinstance(metrics, dict):
        return None
    record = {"metrics": metrics, "_slurm_path": str(path)}
    for line in text.splitlines():
        if line.startswith("Using config:"):
            record["_config_path"] = line.split(":", 1)[1].strip()
            break
    return record


def collect_runtime_records(
    records: list[dict[str, Any]],
    slurm_out_dir: Path | None,
    manifest: Path | None,
) -> list[dict[str, Any]]:
    expected_counts = manifest_counts(manifest)
    expected_config_paths = manifest_config_paths(manifest)
    selected_paths = selected_config_paths(records)
    runtime_records: list[dict[str, Any]] = []
    seen_counts: dict[tuple[str, str, str, int], int] = defaultdict(int)

    source_records = []
    if slurm_out_dir is not None and slurm_out_dir.exists():
        for path in sorted(slurm_out_dir.rglob("*.out")):
            record = parse_slurm_run_record(path)
            if record is not None:
                source_records.append(record)
    if not source_records:
        source_records = records

    for record in source_records:
        if runtime_minutes(record) is None:
            continue
        if selected_paths and record.get("_config_path") not in selected_paths and record.get("_manifest_config_path") not in selected_paths:
            continue
        if expected_config_paths and record.get("_config_path") not in expected_config_paths:
            continue
        key = record_key(record)
        if manifest is not None and key not in expected_counts:
            continue
        if manifest is not None and seen_counts[key] >= expected_counts[key]:
            continue
        seen_counts[key] += 1
        metrics = record.get("metrics", record)
        record["_model"], record["_variant"], record["_size"], record["_seed"] = key
        metrics["runtime_minutes"] = runtime_minutes(record)
        runtime_records.append(record)
    return runtime_records


def grouped_model_metrics(
    records: list[dict[str, Any]],
    metrics: list[str],
) -> tuple[dict[tuple[str, str, str], dict[str, list[float]]], dict[tuple[str, str, str], set[int]]]:
    grouped: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    seeds: dict[tuple[str, str, str], set[int]] = defaultdict(set)
    for record in records:
        key = (record["_model"], record["_variant"], record["_size"])
        seeds[key].add(record["_seed"])
        record_metrics = record.get("metrics", record)
        for metric in metrics:
            if metric in record_metrics:
                grouped[key][metric].append(metric_value(record, metric))
    return grouped, seeds


def grouped_oracle_metrics(
    oracle_records: list[dict[str, Any]],
    metrics: list[str],
) -> dict[tuple[str, str], dict[str, list[float]]]:
    grouped: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record in oracle_records:
        key = (record["_variant"], record["_size"])
        record_metrics = record["metrics"]
        for metric in metrics:
            oracle_metric = oracle_metric_name(metric)
            if oracle_metric in record_metrics:
                grouped[key][oracle_metric].append(float(record_metrics[oracle_metric]))
    return grouped


def grouped_random_metrics(
    oracle_records: list[dict[str, Any]],
    metrics: list[str],
) -> dict[tuple[str, str], dict[str, list[float]]]:
    grouped: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record in oracle_records:
        key = (record["_variant"], record["_size"])
        record_metrics = record["metrics"]
        for metric in metrics:
            random_metric = random_metric_name(metric)
            if random_metric in record_metrics:
                grouped[key][random_metric].append(float(record_metrics[random_metric]))
    return grouped


def is_periodicity_variant(variant: str) -> bool:
    return mechanism_name(variant) == "periodicity"


PERIODICITY_LABELS = ("H", "L", "N")

PERIODICITY_TIME_METRIC_FIELDS = [
    "source",
    "model",
    "variant",
    "size",
    "seed",
    "dataset_id",
    "split",
    "timestamp",
    "signal_label",
    "n_queries",
    "mrr",
    "hits1",
    "hits3",
    "hits10",
    "artifact_path",
]


def periodicity_time_metric_candidate_paths(
    record: dict[str, Any],
    *,
    filename: str,
) -> list[Path]:
    paths: list[Path] = []
    if record.get("periodicity_time_metrics_path"):
        paths.append(Path(str(record["periodicity_time_metrics_path"])))
    if record.get("_path"):
        paths.append(Path(str(record["_path"])).parent / filename)
    return paths


def read_periodicity_time_metric_rows(
    record: dict[str, Any],
    *,
    filename: str,
    default_source: str,
    allowed_sources: set[str] | None = None,
) -> list[dict[str, Any]]:
    if not is_periodicity_variant(str(record.get("_variant", ""))):
        return []

    for path in periodicity_time_metric_candidate_paths(record, filename=filename):
        if not path.exists():
            continue
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for input_row in reader:
                source = input_row.get("source") or default_source
                if allowed_sources is not None and source not in allowed_sources:
                    continue
                rows.append(
                    {
                        "source": source,
                        "model": record["_model"],
                        "variant": record["_variant"],
                        "size": record["_size"],
                        "seed": record["_seed"],
                        "dataset_id": input_row.get("dataset_id", ""),
                        "split": input_row.get("split", "test"),
                        "timestamp": input_row.get("timestamp", ""),
                        "signal_label": input_row.get("signal_label", ""),
                        "n_queries": input_row.get("n_queries", ""),
                        "mrr": input_row.get("mrr", ""),
                        "hits1": input_row.get("hits1", ""),
                        "hits3": input_row.get("hits3", ""),
                        "hits10": input_row.get("hits10", ""),
                        "artifact_path": str(path),
                    }
                )
        return rows
    return []


def write_periodicity_time_metrics_csv(
    records: list[dict[str, Any]],
    oracle_records: list[dict[str, Any]],
    random_reference_records: list[dict[str, Any]],
    out_path: Path,
) -> int:
    rows: list[dict[str, Any]] = []
    for record in non_oracle_records(records):
        rows.extend(
            read_periodicity_time_metric_rows(
                record,
                filename="test_periodicity_time_metrics.csv",
                default_source="model",
            )
        )
    for record in oracle_records:
        rows.extend(
            read_periodicity_time_metric_rows(
                record,
                filename="oracle_test_periodicity_time_metrics.csv",
                default_source="oracle",
                allowed_sources={"oracle"},
            )
        )
    for record in random_reference_records:
        rows.extend(
            read_periodicity_time_metric_rows(
                record,
                filename="oracle_test_periodicity_time_metrics.csv",
                default_source="random",
                allowed_sources={"random"},
            )
        )

    if not rows:
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PERIODICITY_TIME_METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def format_periodicity_mrr_cell(
    key: tuple[str, str, str],
    grouped: dict[tuple[str, str, str], dict[str, list[float]]],
    subgroup_grouped: dict[tuple[str, str, str], dict[str, list[float]]],
) -> str:
    model, variant, size = key
    del model, size
    global_cell = format_mean_std(grouped[key]["test_mrr"])
    if not is_periodicity_variant(variant):
        return global_cell
    subgroup_metrics = subgroup_grouped.get(key, {})
    label_parts = [
        f"{label}: {format_mean_std(values)}"
        for label in PERIODICITY_LABELS
        if (values := subgroup_metrics.get(f"test_{label}_mrr", []))
    ]
    if not label_parts:
        return global_cell
    return f"{global_cell} ({', '.join(label_parts)})"


def periodicity_label_breakdown_markdown_table(
    records: list[dict[str, Any]],
    oracle_records: list[dict[str, Any]],
) -> list[str]:
    model_metrics = [
        *(f"best_val_{label}_mrr" for label in PERIODICITY_LABELS),
        *(f"test_{label}_mrr" for label in PERIODICITY_LABELS),
    ]
    grouped, seeds = grouped_model_metrics(non_oracle_records(records), model_metrics)
    rows: list[list[str]] = []

    for key in sorted(grouped):
        model, variant, size = key
        if not is_periodicity_variant(variant):
            continue
        metrics_for_key = grouped[key]
        if not any(metrics_for_key.get(metric) for metric in model_metrics):
            continue
        rows.append(
            [
                model,
                variant,
                size,
                str(len(seeds[key])),
                ", ".join(str(seed) for seed in sorted(seeds[key])),
                *(format_mean_std(metrics_for_key.get(f"best_val_{label}_mrr", [])) for label in PERIODICITY_LABELS),
                *(format_mean_std(metrics_for_key.get(f"test_{label}_mrr", [])) for label in PERIODICITY_LABELS),
            ]
        )

    oracle_grouped: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    oracle_seeds: dict[tuple[str, str, str], set[int]] = defaultdict(set)
    oracle_metrics = [
        *(f"val_oracle_{label}_mrr" for label in PERIODICITY_LABELS),
        *(f"test_oracle_{label}_mrr" for label in PERIODICITY_LABELS),
    ]
    for record in oracle_records:
        variant = str(record["_variant"])
        if not is_periodicity_variant(variant):
            continue
        key = (str(record["_model"]), variant, str(record["_size"]))
        oracle_seeds[key].add(int(record["_seed"]))
        record_metrics = record["metrics"]
        for metric in oracle_metrics:
            if metric in record_metrics:
                oracle_grouped[key][metric].append(float(record_metrics[metric]))

    for key in sorted(oracle_grouped):
        model, variant, size = key
        metrics_for_key = oracle_grouped[key]
        if not any(metrics_for_key.get(metric) for metric in oracle_metrics):
            continue
        rows.append(
            [
                model,
                variant,
                size,
                str(len(oracle_seeds[key])),
                ", ".join(str(seed) for seed in sorted(oracle_seeds[key])),
                *(format_mean_std(metrics_for_key.get(f"val_oracle_{label}_mrr", [])) for label in PERIODICITY_LABELS),
                *(format_mean_std(metrics_for_key.get(f"test_oracle_{label}_mrr", [])) for label in PERIODICITY_LABELS),
            ]
        )

    if not rows:
        return []
    header = [
        "model",
        "variant",
        "size",
        "n_seeds",
        "seeds",
        *(f"val_{label}_mrr" for label in PERIODICITY_LABELS),
        *(f"test_{label}_mrr" for label in PERIODICITY_LABELS),
    ]
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for row in sorted(rows):
        lines.append("| " + " | ".join(row) + " |")
    return lines


def write_csv(
    records: list[dict[str, Any]],
    oracle_records: list[dict[str, Any]],
    random_reference_records: list[dict[str, Any]],
    runtime_records: list[dict[str, Any]],
    metrics: list[str],
    out_path: Path,
    manifest: Path | None = None,
    include_relative_to_oracle: bool = False,
) -> None:
    grouped, seeds = grouped_model_metrics(non_oracle_records(records), metrics)
    oracle_grouped = grouped_oracle_metrics(oracle_records, metrics) if include_relative_to_oracle else {}
    random_grouped = grouped_random_metrics(random_reference_records, metrics)
    runtime_grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for record in non_oracle_records(runtime_records):
        key = (record["_model"], record["_variant"], record["_size"])
        runtime = runtime_minutes(record)
        if runtime is not None:
            runtime_grouped[key].append(runtime)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(data_variant_parameters_csv_rows(records, manifest))
        writer.writerows(selected_config_csv_rows(records))
        relative_metrics = [f"relat_{metric}" for metric in metrics] if include_relative_to_oracle else []
        random_metrics = [random_metric_name(metric) for metric in metrics]
        writer.writerow(
            [
                "model",
                "variant",
                "size",
                "n_seeds",
                "seeds",
                *metrics,
                *relative_metrics,
                *random_metrics,
                "runtime_minutes",
            ]
        )
        for key in sorted(grouped):
            model, variant, size = key
            row = [
                model,
                variant,
                size,
                len(seeds[key]),
                " ".join(str(seed) for seed in sorted(seeds[key])),
            ]
            row.extend(format_mean_std(grouped[key][metric]) for metric in metrics)
            if include_relative_to_oracle:
                oracle_key = (variant, size)
                oracle_metrics_for_key = oracle_grouped.get(oracle_key, {})
                for metric in metrics:
                    row.append(
                        format_relative_pct(
                            grouped[key][metric],
                            oracle_metrics_for_key.get(oracle_metric_name(metric), []),
                        )
                    )
            oracle_key = (variant, size)
            random_metrics_for_key = random_grouped.get(oracle_key, {})
            row.extend(format_mean_std(random_metrics_for_key.get(random_metric_name(metric), [])) for metric in metrics)
            row.append(format_mean_std(runtime_grouped[key], digits=2, scale=1.0))
            writer.writerow(row)


def write_markdown(
    records: list[dict[str, Any]],
    oracle_records: list[dict[str, Any]],
    random_reference_records: list[dict[str, Any]],
    runtime_records: list[dict[str, Any]],
    metrics: list[str],
    out_path: Path,
    manifest: Path | None = None,
    include_relative_to_oracle: bool = False,
) -> None:
    grouped, seeds = grouped_model_metrics(non_oracle_records(records), metrics)
    subgroup_grouped, _subgroup_seeds = grouped_model_metrics(
        non_oracle_records(records),
        [f"test_{label}_mrr" for label in PERIODICITY_LABELS],
    )
    oracle_grouped = grouped_oracle_metrics(oracle_records, metrics) if include_relative_to_oracle else {}
    random_grouped = grouped_random_metrics(random_reference_records, metrics)

    lines = []
    parameter_lines = data_variant_parameters_markdown_overview(records, manifest)
    if parameter_lines:
        lines.extend(["## Data Variant Parameters", "", *parameter_lines])
    selected_config_lines = selected_config_markdown_table(records)
    if selected_config_lines:
        if lines:
            lines.extend(["", "## Selected Tuning Configs", "", *selected_config_lines])
        else:
            lines.extend(["## Selected Tuning Configs", "", *selected_config_lines])
    if grouped:
        if lines:
            lines.extend(["", "## Results", ""])
        else:
            lines.extend(["## Results", ""])
        header = ["model", "variant", "size", "n_seeds", "seeds", *metrics]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        for key in sorted(grouped):
            model, variant, size = key
            row = [
                model,
                variant,
                size,
                str(len(seeds[key])),
                ", ".join(str(seed) for seed in sorted(seeds[key])),
            ]
            for metric in metrics:
                if metric == "test_mrr":
                    row.append(format_periodicity_mrr_cell(key, grouped, subgroup_grouped))
                else:
                    row.append(format_mean_std(grouped[key][metric]))
            lines.append("| " + " | ".join(row) + " |")
    periodicity_lines = periodicity_label_breakdown_markdown_table(records, oracle_records)
    if periodicity_lines:
        lines.extend(
            [
                "",
                "## Periodicity Pattern Breakdown",
                "",
                "Periodicity timestamps are grouped by their active H/L/N pattern label.",
                "",
                *periodicity_lines,
            ]
        )
    relative_lines = (
        relative_markdown_table(grouped, seeds, oracle_grouped, metrics)
        if include_relative_to_oracle
        else []
    )
    if relative_lines:
        lines.extend(
            [
                "",
                "## Relative To Oracle",
                "",
                "Model means divided by the corresponding data variant oracle mean, multiplied by 100.",
                "",
                *relative_lines,
            ]
        )
    oracle_lines = oracle_markdown_table(oracle_grouped, metrics)
    if oracle_lines:
        lines.extend(["", "## Oracle Reference", "", *oracle_lines])
    random_lines = random_markdown_table(random_grouped, metrics)
    if random_lines:
        lines.extend(
            [
                "",
                "## Random Reference",
                "",
                "Random reference metrics use the same filtered candidate sets with all candidate scores tied.",
                "",
                *random_lines,
            ]
        )
    runtime_lines = runtime_markdown_table(non_oracle_records(runtime_records))
    if runtime_lines:
        lines.extend(["", "## Runtime (minutes)", "", *runtime_lines])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def relative_markdown_table(
    grouped: dict[tuple[str, str, str], dict[str, list[float]]],
    seeds: dict[tuple[str, str, str], set[int]],
    oracle_grouped: dict[tuple[str, str], dict[str, list[float]]],
    metrics: list[str],
) -> list[str]:
    if not grouped or not oracle_grouped:
        return []
    relative_metrics = [f"relat_{metric}" for metric in metrics]
    header = ["model", "variant", "size", "n_seeds", "seeds", *relative_metrics]
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for key in sorted(grouped):
        model, variant, size = key
        oracle_key = (variant, size)
        row = [
            model,
            variant,
            size,
            str(len(seeds[key])),
            ", ".join(str(seed) for seed in sorted(seeds[key])),
        ]
        for metric in metrics:
            oracle_metrics_for_key = oracle_grouped.get(oracle_key, {})
            row.append(
                format_relative_pct(
                    grouped[key][metric],
                    oracle_metrics_for_key.get(oracle_metric_name(metric), []),
                )
            )
        lines.append("| " + " | ".join(row) + " |")
    return lines


def oracle_markdown_table(
    oracle_grouped: dict[tuple[str, str], dict[str, list[float]]],
    metrics: list[str],
) -> list[str]:
    if not oracle_grouped:
        return []
    oracle_metrics = [oracle_metric_name(metric) for metric in metrics]
    header = ["variant", "size", "n_reference", *oracle_metrics]
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for key in sorted(oracle_grouped):
        variant, size = key
        max_count = max((len(oracle_grouped[key][metric]) for metric in oracle_metrics), default=0)
        row = [variant, size, str(max_count)]
        row.extend(format_mean_std(oracle_grouped[key][metric]) for metric in oracle_metrics)
        lines.append("| " + " | ".join(row) + " |")
    return lines


def random_markdown_table(
    random_grouped: dict[tuple[str, str], dict[str, list[float]]],
    metrics: list[str],
) -> list[str]:
    if not random_grouped:
        return []
    random_metrics = [random_metric_name(metric) for metric in metrics]
    header = ["variant", "size", "n_reference", *random_metrics]
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for key in sorted(random_grouped):
        variant, size = key
        max_count = max((len(random_grouped[key][metric]) for metric in random_metrics), default=0)
        row = [variant, size, str(max_count)]
        row.extend(format_mean_std(random_grouped[key][metric]) for metric in random_metrics)
        lines.append("| " + " | ".join(row) + " |")
    return lines


def runtime_markdown_table(records: list[dict[str, Any]]) -> list[str]:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    models: set[str] = set()
    data_variants: set[str] = set()
    for record in records:
        runtime = runtime_minutes(record)
        if runtime is None:
            continue
        model = str(record["_model"])
        data_variant = f"{record['_variant']}_{record['_size']}"
        models.add(model)
        data_variants.add(data_variant)
        grouped[(model, data_variant)].append(runtime)

    if not grouped:
        return []

    ordered_variants = sorted(data_variants)
    header = ["model", *ordered_variants]
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for model in sorted(models):
        row = [model]
        for data_variant in ordered_variants:
            row.append(format_mean_std(grouped[(model, data_variant)], digits=2, scale=1.0))
        lines.append("| " + " | ".join(row) + " |")
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect synthetic sweep results.")
    parser.add_argument("--root", default="results/sweeps", help="Root directory to search for run_record.json")
    parser.add_argument("--manifest", help="Optional manifest from sweep.py --write-configs")
    parser.add_argument("--out", default="results/sweeps/summary.csv", help="CSV summary path")
    parser.add_argument("--markdown-out", default="results/sweeps/summary.md", help="Markdown summary path")
    parser.add_argument(
        "--periodicity-time-out",
        help="Optional CSV path for concatenated periodicity test timestamp metrics",
    )
    parser.add_argument("--slurm-out-dir", default="slurm_outs", help="Directory containing SLURM .out files")
    parser.add_argument("--audit-out", help="Optional JSON report for duplicate dataset configs under --root")
    parser.add_argument("--metrics", nargs="+", default=["test_mrr", "test_hits1", "test_hits3", "test_hits10"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest) if args.manifest else None
    root = Path(args.root)

    audit = audit_dataset_conflicts(root=root, manifest=manifest_path)
    print_audit_summary(audit)
    if args.audit_out:
        write_audit_report(audit, Path(args.audit_out))

    records = collect_records(root=root, manifest=manifest_path)
    if not records:
        raise SystemExit("No matching run_record.json files found.")
    records = select_best_tuned_records(records, manifest_path)
    runtime_records = collect_runtime_records(
        records=records,
        slurm_out_dir=Path(args.slurm_out_dir) if args.slurm_out_dir else None,
        manifest=manifest_path,
    )
    include_oracle = oracle_selected(records, manifest_path)
    selected_oracle_records = collect_oracle_records(oracle_source_records(records)) if include_oracle else []
    random_reference_records = collect_oracle_records(records)
    write_csv(
        records,
        selected_oracle_records,
        random_reference_records,
        runtime_records,
        args.metrics,
        Path(args.out),
        manifest_path,
        include_oracle,
    )
    write_markdown(
        records,
        selected_oracle_records,
        random_reference_records,
        runtime_records,
        args.metrics,
        Path(args.markdown_out),
        manifest_path,
        include_oracle,
    )
    periodicity_time_out = (
        Path(args.periodicity_time_out)
        if args.periodicity_time_out
        else Path(args.out).with_name("periodicity_test_time_metrics.csv")
    )
    periodicity_time_row_count = write_periodicity_time_metrics_csv(
        records,
        selected_oracle_records,
        random_reference_records,
        periodicity_time_out,
    )
    print(f"Collected {len(records)} runs.")
    print(f"Collected {len(selected_oracle_records)} selected oracle records.")
    print(f"Collected {len(random_reference_records)} random reference records.")
    print(f"Collected {len(runtime_records)} runtime records.")
    print(f"Wrote {args.out}")
    print(f"Wrote {args.markdown_out}")
    if periodicity_time_row_count:
        print(f"Wrote {periodicity_time_out} ({periodicity_time_row_count} rows)")


if __name__ == "__main__":
    main()
