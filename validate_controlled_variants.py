#!/usr/bin/env python3
from __future__ import annotations

import csv
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from collect_sweep_results import write_markdown, write_periodicity_time_metrics_csv
from runners.synthetic_base import EvaluationMetricAccumulator
from sweep import iter_run_configs, load_yaml
from synthetic.dataset import SyntheticLinkPropPredDataset
from synthetic.generation import (
    admissible_triple_count,
    apply_recurrence_memory_loss,
    dataset_id_from_config,
    ensure_dataset_generated,
    recurrence_break_rng,
    resolve_edge_budget,
)
from synthetic.variants import generate_variant_snapshots, generation_metadata, resolve_synthetic_dataset_config
from synthetic.oracle import write_oracle_metrics
from tgb_like.evaluate import Evaluator
from tgb_like.utils import split_by_time


def _base_cfg(variant: str, generation: dict) -> dict:
    return {
        "name": f"{variant}_validation",
        "variant": variant,
        "size": "small",
        "root_dir": "synthetic_data",
        "split": {"val_ratio": 0.15, "test_ratio": 0.15},
        "generation": {
            "seed": 0,
            "time_span": 30,
            "n_entities": 50,
            "n_relations": 5,
            "allow_self_loops": False,
            **generation,
        },
    }


def _rows_per_ts(snapshots: list[np.ndarray]) -> list[int]:
    return [int(snapshot.shape[0]) for snapshot in snapshots]


def _expect_raises(expected_error: type[Exception], fn, message: str) -> None:
    try:
        fn()
    except expected_error:
        return
    raise AssertionError(message)


def _recurrent_fraction(snapshots: list[np.ndarray], shift_ts: int) -> tuple[float, float]:
    seen: set[tuple[int, int, int]] = set()
    before: list[float] = []
    after: list[float] = []
    for snapshot in snapshots:
        ts = int(snapshot[0, 3]) if len(snapshot) else 0
        recurrent = [tuple(row[:3]) in seen for row in snapshot]
        if ts < shift_ts:
            before.append(float(np.mean(recurrent)))
        else:
            after.append(float(np.mean(recurrent)))
        seen.update(tuple(row[:3]) for row in snapshot)
    return float(np.mean(before)), float(np.mean(after))


def _validate_periodicity_support(
    snapshots: list[np.ndarray],
    metadata: dict,
) -> None:
    rows_by_label = {label: 0 for label in ("H", "L", "N")}
    observed_labels: set[str] = set()

    for snapshot in snapshots:
        ts = int(snapshot[0, 3]) if len(snapshot) else 0
        label = str(metadata["active_labels"][ts])
        observed_labels.add(label)
        for src, rel, dst, _ts in snapshot:
            assert src != dst, "periodicity row used a self-loop"
            if label in {"H", "L"}:
                support = metadata[label]
                subset_entities = set(support["subset_entities"])
                subset_relations = set(support["subset_relations"])
                assert src in subset_entities and dst in subset_entities and rel in subset_relations, (
                    f"{label} periodicity row fell outside {label} support"
                )
            else:
                assert 0 <= src < metadata["n_entities"], "N row used invalid source"
                assert 0 <= dst < metadata["n_entities"], "N row used invalid destination"
                assert 0 <= rel < metadata["n_relations"], "N row used invalid relation"
            rows_by_label[label] += 1
    for label in observed_labels:
        assert rows_by_label[label] > 0, f"periodicity validation did not sample any {label} rows"


def _validate_periodicity_break_support(snapshots: list[np.ndarray], metadata: dict) -> None:
    shift_ts = int(metadata["shift_ts"])
    for snapshot in snapshots:
        ts = int(snapshot[0, 3]) if len(snapshot) else 0
        phase = metadata["pre"] if ts < shift_ts else metadata["post"]
        label = metadata["active_labels"][ts]
        phase_metadata = {
            **phase,
            "active_labels": metadata["active_labels"],
            "n_entities": metadata["n_entities"],
            "n_relations": metadata["n_relations"],
        }
        if label in {"H", "L"}:
            phase_metadata[label] = phase[label]
        _validate_periodicity_support([snapshot], phase_metadata)


def _periodicity_label_counts(metadata: dict) -> dict[str, int]:
    return {label: list(metadata["active_labels"]).count(label) for label in ("H", "L", "N")}


def _assert_subset(left: list[int], right: list[int], message: str) -> None:
    assert set(left).issubset(set(right)), message


def _periodicity_time_metric_accumulator_smoke() -> None:
    state = SimpleNamespace(
        metric="mrr",
        dataset=SimpleNamespace(
            metadata={
                "mechanism": {
                    "mechanism": "periodicity",
                    "active_labels": ["H", "L", "N"],
                }
            }
        ),
    )
    accumulator = EvaluationMetricAccumulator(state)
    accumulator.add(0, {"mrr": 0.5, "hits@1": 0.0, "hits@3": 1.0, "hits@10": 1.0})
    accumulator.extend(1, [0.2, 0.4], [0.0, 1.0], [1.0, 1.0], [1.0, 1.0])
    result = accumulator.result()
    rows = result.periodicity_time_metrics or []
    assert len(rows) == 2, "periodicity timestamp metrics should include one row per timestamp"
    assert rows[0]["timestamp"] == 0 and rows[0]["signal_label"] == "H", "first timestamp label mismatch"
    assert rows[1]["timestamp"] == 1 and rows[1]["signal_label"] == "L", "second timestamp label mismatch"
    assert rows[1]["n_queries"] == 2, "timestamp query count should aggregate per-query metrics"
    assert np.isclose(rows[1]["mrr"], 0.3), "timestamp MRR mean mismatch"


def _oracle_smoke(tmp_root: Path) -> None:
    cfg = _base_cfg(
        "homophily_break",
        {"edges_per_ts": 25, "n_classes": 5, "shift_ts": 15, "gamma": 2.0, "class_dissolving_share": 0.4},
    )
    cfg["root_dir"] = str(tmp_root)
    artifact = ensure_dataset_generated(cfg)
    dataset = SyntheticLinkPropPredDataset(
        artifact["dataset_dir"],
        val_ratio=0.15,
        test_ratio=0.15,
    )
    dataset.load_val_ns()
    dataset.load_test_ns()
    all_quads = np.stack(
        (
            dataset.full_data["sources"],
            dataset.edge_type,
            dataset.full_data["destinations"],
            dataset.full_data["timestamps"],
        ),
        axis=1,
    )
    state = SimpleNamespace(
        dataset=dataset,
        evaluator=Evaluator(name=dataset.name, k_value=[1, 3, 10]),
        metric=dataset.eval_metric,
        valid_list=split_by_time(all_quads[dataset.val_mask]),
        test_list=split_by_time(all_quads[dataset.test_mask]),
        val_timestamps_orig=sorted(int(x) for x in set(dataset.full_data["timestamps"][dataset.val_mask])),
        test_timestamps_orig=sorted(int(x) for x in set(dataset.full_data["timestamps"][dataset.test_mask])),
    )
    result = write_oracle_metrics(state, artifact["dataset_dir"])
    metrics_path = Path(result["path"])
    assert metrics_path.exists(), "oracle_metrics.json was not written"
    assert result["metrics"]["oracle_type"] == "full_generator_weight", "oracle type marker changed"
    assert "test_oracle_mrr" in result["metrics"], "oracle test metric missing"
    assert "test_random_mrr" in result["metrics"], "random test metric missing"


def _recurrence_oracle_smoke(tmp_root: Path) -> None:
    cfg = _base_cfg(
        "recurrence_break",
        {
            "edges_per_ts": 25,
            "shift_ts": 15,
            "rho": 3.0,
            "memory_loss_share": 0.5,
            "recurrence_mode": "decayed",
            "decay": 0.9,
        },
    )
    cfg["root_dir"] = str(tmp_root)
    artifact = ensure_dataset_generated(cfg)
    dataset = SyntheticLinkPropPredDataset(
        artifact["dataset_dir"],
        val_ratio=0.15,
        test_ratio=0.15,
    )
    dataset.load_val_ns()
    dataset.load_test_ns()
    all_quads = np.stack(
        (
            dataset.full_data["sources"],
            dataset.edge_type,
            dataset.full_data["destinations"],
            dataset.full_data["timestamps"],
        ),
        axis=1,
    )
    state = SimpleNamespace(
        dataset=dataset,
        evaluator=Evaluator(name=dataset.name, k_value=[1, 3, 10]),
        metric=dataset.eval_metric,
        valid_list=split_by_time(all_quads[dataset.val_mask]),
        test_list=split_by_time(all_quads[dataset.test_mask]),
        val_timestamps_orig=sorted(int(x) for x in set(dataset.full_data["timestamps"][dataset.val_mask])),
        test_timestamps_orig=sorted(int(x) for x in set(dataset.full_data["timestamps"][dataset.test_mask])),
    )
    result = write_oracle_metrics(state, artifact["dataset_dir"])
    metrics = result["metrics"]
    assert metrics["oracle_type"] == "full_generator_weight", "oracle type marker changed"
    assert "test_oracle_mrr" in metrics, "recurrence oracle test metric missing"
    assert "test_random_mrr" in metrics, "recurrence random test metric missing"


def _periodicity_oracle_smoke(tmp_root: Path) -> None:
    cfg = _base_cfg(
        "periodicity_persistent",
        {
            "edges_per_ts": 25,
            "seasonality_pattern": ["H", "L", "N"],
            "H": {"subset_entities": 0.4, "subset_relations": 0.4},
            "L": {"subset_entities": 0.3, "subset_relations": 0.2},
        },
    )
    cfg["root_dir"] = str(tmp_root)
    artifact = ensure_dataset_generated(cfg)
    dataset = SyntheticLinkPropPredDataset(
        artifact["dataset_dir"],
        val_ratio=0.15,
        test_ratio=0.15,
    )
    dataset.load_val_ns()
    dataset.load_test_ns()
    all_quads = np.stack(
        (
            dataset.full_data["sources"],
            dataset.edge_type,
            dataset.full_data["destinations"],
            dataset.full_data["timestamps"],
        ),
        axis=1,
    )
    state = SimpleNamespace(
        dataset=dataset,
        evaluator=Evaluator(name=dataset.name, k_value=[1, 3, 10]),
        metric=dataset.eval_metric,
        valid_list=split_by_time(all_quads[dataset.val_mask]),
        test_list=split_by_time(all_quads[dataset.test_mask]),
        val_timestamps_orig=sorted(int(x) for x in set(dataset.full_data["timestamps"][dataset.val_mask])),
        test_timestamps_orig=sorted(int(x) for x in set(dataset.full_data["timestamps"][dataset.test_mask])),
    )
    result = write_oracle_metrics(state, artifact["dataset_dir"])
    metrics = result["metrics"]
    time_metrics_path = Path(result["periodicity_time_metrics_path"])
    assert time_metrics_path.exists(), "oracle periodicity timestamp metrics CSV was not written"
    with time_metrics_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows, "oracle periodicity timestamp metrics CSV is empty"
    assert {"oracle", "random"}.issubset({row["source"] for row in rows}), (
        "oracle timestamp metrics should include oracle and random sources"
    )
    assert {"mrr", "hits1", "hits3", "hits10"}.issubset(rows[0]), (
        "oracle timestamp metrics missing ranking columns"
    )
    for key in (
        "val_oracle_H_mrr",
        "val_oracle_L_mrr",
        "val_oracle_N_mrr",
        "test_oracle_H_mrr",
        "test_oracle_L_mrr",
        "test_oracle_N_mrr",
        "val_random_H_mrr",
        "val_random_L_mrr",
        "val_random_N_mrr",
        "test_random_H_mrr",
        "test_random_L_mrr",
        "test_random_N_mrr",
    ):
        assert key in metrics, f"periodicity oracle subgroup metric missing: {key}"


def _periodicity_summary_smoke(tmp_root: Path) -> None:
    records = [
        {
            "_model": "regcn",
            "_variant": "periodicity_persistent",
            "_size": "small",
            "_seed": 1,
            "metrics": {
                "test_mrr": 0.5,
                "test_hits1": 0.4,
                "test_hits3": 0.6,
                "test_hits10": 0.8,
                "best_val_H_mrr": 0.7,
                "best_val_L_mrr": 0.5,
                "best_val_N_mrr": 0.3,
                "test_H_mrr": 0.8,
                "test_L_mrr": 0.6,
                "test_N_mrr": 0.4,
            },
        }
    ]
    out_path = tmp_root / "summary.md"
    write_markdown(
        records=records,
        oracle_records=[],
        random_reference_records=[],
        runtime_records=[],
        metrics=["test_mrr", "test_hits1", "test_hits3", "test_hits10"],
        out_path=out_path,
    )
    summary = out_path.read_text(encoding="utf-8")
    assert "H: 80.00 (0.00)" in summary, "periodicity MRR inline H summary missing"
    assert "L: 60.00 (0.00)" in summary, "periodicity MRR inline L summary missing"
    assert "N: 40.00 (0.00)" in summary, "periodicity MRR inline N summary missing"
    assert "## Periodicity Pattern Breakdown" in summary, "periodicity breakdown table missing"


def _periodicity_time_metric_collector_smoke(tmp_root: Path) -> None:
    run_dir = tmp_root / "regcn" / "periodicity_persistent_small" / "dataset" / "seed_1"
    run_dir.mkdir(parents=True)
    (run_dir / "run_record.json").write_text("{}", encoding="utf-8")
    (run_dir / "test_periodicity_time_metrics.csv").write_text(
        "\n".join(
            [
                "model,variant,size,seed,dataset_id,split,timestamp,signal_label,n_queries,mrr,hits1,hits3,hits10",
                "regcn,periodicity_persistent,small,1,dataset,test,24,H,10,0.5,0.4,0.6,0.8",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "oracle_test_periodicity_time_metrics.csv").write_text(
        "\n".join(
            [
                "source,variant,dataset_id,split,timestamp,signal_label,n_queries,mrr,hits1,hits3,hits10",
                "oracle,periodicity_persistent,dataset,test,24,H,10,0.7,0.6,0.8,0.9",
                "random,periodicity_persistent,dataset,test,24,H,10,0.1,0.0,0.0,0.2",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    record = {
        "_model": "regcn",
        "_variant": "periodicity_persistent",
        "_size": "small",
        "_seed": 1,
        "_path": str(run_dir / "run_record.json"),
    }
    out_path = tmp_root / "periodicity_test_time_metrics.csv"
    row_count = write_periodicity_time_metrics_csv(
        records=[record],
        oracle_records=[record],
        random_reference_records=[record],
        out_path=out_path,
    )
    assert row_count == 3, "collector should concatenate model, oracle, and random timestamp rows"
    with out_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["source"] for row in rows] == ["model", "oracle", "random"], (
        "collector timestamp metrics sources are wrong"
    )
    assert all(row["timestamp"] == "24" for row in rows), "collector changed timestamp values"


def main() -> None:
    fixed_cfg = _base_cfg("fixed_null", {"edges_per_ts": 25})
    fixed = generate_variant_snapshots(resolve_synthetic_dataset_config(fixed_cfg))
    assert _rows_per_ts(fixed) == [25] * 30, "fixed_null row counts do not match edges_per_ts"

    default_fixed_cfg = _base_cfg("fixed_null", {})
    default_fixed = generate_variant_snapshots(resolve_synthetic_dataset_config(default_fixed_cfg))
    default_budget = resolve_edge_budget(
        30,
        resolve_synthetic_dataset_config(default_fixed_cfg)["generation"],
        admissible_triple_count(50, 5, allow_self_loops=False),
    )
    assert _rows_per_ts(default_fixed) == default_budget, "fixed_null default observation budget mismatch"

    example_budget = resolve_edge_budget(
        100,
        {"observation_density": 1e-4},
        admissible_triple_count(2500, 16, allow_self_loops=False),
    )
    assert sum(example_budget) == 9996, "large observation density total mismatch"
    assert example_budget[:96] == [100] * 96 and example_budget[96:] == [99] * 4, (
        "large observation density should distribute to roughly 100 rows per timestamp"
    )

    edge_density_cfg = _base_cfg("fixed_null", {"edge_density": 0.01})
    _expect_raises(
        ValueError,
        lambda: generate_variant_snapshots(resolve_synthetic_dataset_config(edge_density_cfg)),
        "edge_density should be rejected",
    )

    homophily_cfg = _base_cfg(
        "homophily_break",
        {"edges_per_ts": 100, "n_classes": 5, "shift_ts": 15, "gamma": 3.0, "class_dissolving_share": 0.4},
    )
    resolved_homophily = resolve_synthetic_dataset_config(homophily_cfg)
    homophily = generate_variant_snapshots(resolved_homophily)
    homophily_metadata = generation_metadata(resolved_homophily)
    pre_classes = np.asarray(homophily_metadata["latent_classes_pre"], dtype=np.int64)
    post_classes = np.asarray(homophily_metadata["latent_classes_post"], dtype=np.int64)
    dissolved_classes = np.asarray(homophily_metadata["dissolved_classes"], dtype=np.int64)
    dissolved_entities = np.isin(pre_classes, dissolved_classes)
    assert _rows_per_ts(homophily) == [100] * 30, "homophily_break row counts do not match edges_per_ts"
    assert homophily_metadata["gamma"] == 3.0, "homophily_break did not keep gamma constant"
    assert "gamma_pre" not in homophily_metadata, "homophily_break exposed gamma_pre"
    assert "gamma_post" not in homophily_metadata, "homophily_break exposed gamma_post"
    assert len(dissolved_classes) == round(5 * 0.4), "homophily_break dissolved class count mismatch"
    assert np.array_equal(pre_classes[~dissolved_entities], post_classes[~dissolved_entities]), (
        "homophily_break changed entities outside dissolved classes"
    )
    assert set(post_classes[dissolved_entities]).issubset(set(dissolved_classes)), (
        "homophily_break reallocated dissolved entities outside dissolved classes"
    )
    assert set(post_classes.tolist()) == set(range(5)), "homophily_break changed total class support"

    homophily_zero_metadata = generation_metadata(
        resolve_synthetic_dataset_config(
            _base_cfg(
                "homophily_break",
                {"edges_per_ts": 10, "n_classes": 5, "shift_ts": 15, "gamma": 3.0, "class_dissolving_share": 0.0},
            )
        )
    )
    assert homophily_zero_metadata["dissolved_classes"] == [], "zero class_dissolving_share should dissolve no classes"
    assert homophily_zero_metadata["latent_classes_pre"] == homophily_zero_metadata["latent_classes_post"], (
        "zero class_dissolving_share should leave classes unchanged"
    )

    homophily_full_metadata = generation_metadata(
        resolve_synthetic_dataset_config(
            _base_cfg(
                "homophily_break",
                {"edges_per_ts": 10, "n_classes": 5, "shift_ts": 15, "gamma": 3.0, "class_dissolving_share": 1.0},
            )
        )
    )
    assert len(homophily_full_metadata["dissolved_classes"]) == 5, (
        "full class_dissolving_share should dissolve every class"
    )

    legacy_homophily_cfg = _base_cfg(
        "homophily_break",
        {"edges_per_ts": 10, "n_classes": 5, "shift_ts": 15, "gamma_pre": 0.0, "gamma_post": 3.0},
    )
    _expect_raises(
        ValueError,
        lambda: resolve_synthetic_dataset_config(legacy_homophily_cfg),
        "homophily_break should reject gamma_pre/gamma_post",
    )

    homophily_persistent_cfg = _base_cfg(
        "homophily_persistent",
        {"edges_per_ts": 100, "n_classes": 5, "gamma": 3.0},
    )
    resolved_homophily_persistent = resolve_synthetic_dataset_config(homophily_persistent_cfg)
    homophily_persistent_metadata = generation_metadata(resolved_homophily_persistent)
    assert homophily_persistent_metadata["effect_mode"] == "persistent", "homophily persistent mode missing"
    assert homophily_persistent_metadata["gamma"] == 3.0, "homophily_persistent did not keep gamma constant"
    assert "gamma_pre" not in homophily_persistent_metadata, "homophily_persistent exposed gamma_pre"
    assert "gamma_post" not in homophily_persistent_metadata, "homophily_persistent exposed gamma_post"

    recurrence_cfg = _base_cfg(
        "recurrence_break",
        {"edges_per_ts": 100, "shift_ts": 15, "rho": 3.0, "memory_loss_share": 1.0},
    )
    resolved_recurrence = resolve_synthetic_dataset_config(recurrence_cfg)
    recurrence = generate_variant_snapshots(resolved_recurrence)
    recurrence_metadata = generation_metadata(resolved_recurrence)
    assert _rows_per_ts(recurrence) == [100] * 30, "recurrence_break row counts do not match edges_per_ts"
    assert recurrence_metadata["effect_mode"] == "break", "recurrence break mode missing"
    assert recurrence_metadata["rho"] == 3.0, "recurrence_break did not keep rho constant"
    assert recurrence_metadata["memory_loss_share"] == 1.0, "recurrence_break memory loss metadata mismatch"
    assert "rho_pre" not in recurrence_metadata, "recurrence_break exposed rho_pre"
    assert "rho_post" not in recurrence_metadata, "recurrence_break exposed rho_post"

    memory_scores = {idx: 1.0 for idx in range(10)}
    removed = apply_recurrence_memory_loss(memory_scores, 1.0, recurrence_break_rng(0, "memory_loss"))
    assert len(removed) == 10 and not memory_scores, "full memory_loss_share should clear recurrence memory"
    memory_scores[int(removed[0])] = 1.0
    assert len(memory_scores) == 1, "forgotten recurrence facts should be able to re-enter memory"

    legacy_recurrence_cfg = _base_cfg(
        "recurrence_break",
        {"edges_per_ts": 10, "shift_ts": 15, "rho_pre": 0.0, "rho_post": 3.0},
    )
    _expect_raises(
        ValueError,
        lambda: resolve_synthetic_dataset_config(legacy_recurrence_cfg),
        "recurrence_break should reject rho_pre/rho_post",
    )

    recurrence_persistent_cfg = _base_cfg(
        "recurrence_persistent",
        {"edges_per_ts": 100, "rho": 3.0},
    )
    recurrence_persistent_metadata = generation_metadata(resolve_synthetic_dataset_config(recurrence_persistent_cfg))
    assert recurrence_persistent_metadata["effect_mode"] == "persistent", "recurrence persistent mode missing"
    assert recurrence_persistent_metadata["rho"] == 3.0, "recurrence_persistent did not keep rho constant"
    assert "rho_pre" not in recurrence_persistent_metadata, "recurrence_persistent exposed rho_pre"
    assert "rho_post" not in recurrence_persistent_metadata, "recurrence_persistent exposed rho_post"

    recurrence_persistent_break_key_cfg = _base_cfg(
        "recurrence_persistent",
        {"edges_per_ts": 10, "rho": 3.0, "memory_loss_share": 0.5},
    )
    _expect_raises(
        ValueError,
        lambda: resolve_synthetic_dataset_config(recurrence_persistent_break_key_cfg),
        "recurrence_persistent should reject memory_loss_share",
    )

    periodicity_persistent_cfg = _base_cfg(
        "periodicity_persistent",
        {
            "edges_per_ts": 100,
            "seasonality_pattern": ["H", "L", "N"],
            "H": {"subset_entities": 0.4, "subset_relations": 0.4},
            "L": {"subset_entities": 0.3, "subset_relations": 0.2},
        },
    )
    resolved_periodicity_persistent = resolve_synthetic_dataset_config(periodicity_persistent_cfg)
    periodicity_persistent = generate_variant_snapshots(resolved_periodicity_persistent)
    periodicity_persistent_metadata = generation_metadata(resolved_periodicity_persistent)
    assert _rows_per_ts(periodicity_persistent) == [100] * 30, "periodicity row counts do not match edges_per_ts"
    assert periodicity_persistent_metadata["mechanism"] == "periodicity", "periodicity mechanism metadata missing"
    assert periodicity_persistent_metadata["effect_mode"] == "persistent", "periodicity persistent mode missing"
    assert periodicity_persistent_metadata["seasonality_pattern"] == ["H", "L", "N"], (
        "periodicity pattern metadata mismatch"
    )
    assert "seasonality_period_pre" not in periodicity_persistent_metadata, "periodicity_persistent exposed pre period"
    label_counts = _periodicity_label_counts(periodicity_persistent_metadata)
    assert all(label_counts[label] > 0 for label in ("H", "L", "N")), (
        "periodicity_persistent missing at least one H/L/N label"
    )
    assert periodicity_persistent_metadata["active_labels"][:6] == ["H", "L", "N", "H", "L", "N"], (
        "periodicity pattern did not repeat from timestamp 0"
    )
    _validate_periodicity_support(periodicity_persistent, periodicity_persistent_metadata)

    periodicity_break_cfg = _base_cfg(
        "periodicity_break",
        {
            "edges_per_ts": 100,
            "shift_ts": 15,
            "seasonality_pattern_pre": ["H", "L", "N"],
            "seasonality_pattern_post": ["L", "H", "N", "N"],
            "H_pre": {"subset_entities": 0.4, "subset_relations": 0.4},
            "H_post": {"subset_entities": 0.5, "subset_relations": 0.4},
            "L_pre": {"subset_entities": 0.3, "subset_relations": 0.2},
            "L_post": {"subset_entities": 0.3, "subset_relations": 0.4},
        },
    )
    resolved_periodicity_break = resolve_synthetic_dataset_config(periodicity_break_cfg)
    periodicity_break = generate_variant_snapshots(resolved_periodicity_break)
    periodicity_break_metadata = generation_metadata(resolved_periodicity_break)
    assert _rows_per_ts(periodicity_break) == [100] * 30, "periodicity_break row counts do not match edges_per_ts"
    assert periodicity_break_metadata["effect_mode"] == "break", "periodicity break mode missing"
    assert periodicity_break_metadata["seasonality_pattern_pre"] == ["H", "L", "N"], (
        "periodicity_break pre pattern mismatch"
    )
    assert periodicity_break_metadata["seasonality_pattern_post"] == ["L", "H", "N", "N"], (
        "periodicity_break post pattern mismatch"
    )
    assert "seasonality_period_pre" not in periodicity_break_metadata, "periodicity_break exposed legacy pre period"
    label_counts = _periodicity_label_counts(periodicity_break_metadata)
    assert all(label_counts[label] > 0 for label in ("H", "L", "N")), (
        "periodicity_break missing at least one H/L/N label"
    )
    _assert_subset(
        periodicity_break_metadata["H_pre"]["subset_entities"],
        periodicity_break_metadata["H_post"]["subset_entities"],
        "smaller pre H entity subset should be nested in larger post H subset",
    )
    assert periodicity_break_metadata["H_pre"]["subset_relations"] == periodicity_break_metadata["H_post"]["subset_relations"], (
        "equal H relation shares should produce identical pre/post relation subsets"
    )
    assert periodicity_break_metadata["L_pre"]["subset_entities"] == periodicity_break_metadata["L_post"]["subset_entities"], (
        "equal L entity shares should produce identical pre/post entity subsets"
    )
    _assert_subset(
        periodicity_break_metadata["L_pre"]["subset_relations"],
        periodicity_break_metadata["L_post"]["subset_relations"],
        "smaller pre L relation subset should be nested in larger post L subset",
    )
    _validate_periodicity_break_support(periodicity_break, periodicity_break_metadata)

    changed_seed = dataset_id_from_config({**fixed_cfg, "generation": {**fixed_cfg["generation"], "seed": 1}})
    assert dataset_id_from_config(fixed_cfg) != changed_seed, "cache id did not change with generation seed"

    for cfg_path in Path("configs").glob("*.yaml"):
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert isinstance(data, dict), f"{cfg_path} did not load as a mapping"

    sweep_cfg = load_yaml("configs/sweeps/controlled_variants_sweep.yaml")
    expanded = list(iter_run_configs(sweep_cfg))
    expanded_variants = {cfg["synthetic_dataset"]["variant"] for cfg in expanded}
    variant_overrides = set(sweep_cfg.get("variant_overrides", {}))
    expected_variants = {
        "fixed_null",
        "homophily_persistent",
        "homophily_break",
        "recurrence_persistent",
        "recurrence_break",
        "periodicity_persistent",
        "periodicity_break",
    }
    assert expanded_variants, "controlled sweep did not expand any variants"
    assert expanded_variants <= expected_variants, "controlled sweep expanded an unsupported variant"
    assert variant_overrides <= expected_variants, "controlled sweep defines an unsupported variant override"

    with tempfile.TemporaryDirectory() as tmp:
        _periodicity_time_metric_accumulator_smoke()
        _oracle_smoke(Path(tmp))
        _recurrence_oracle_smoke(Path(tmp))
        _periodicity_oracle_smoke(Path(tmp))
        _periodicity_summary_smoke(Path(tmp))
        _periodicity_time_metric_collector_smoke(Path(tmp))

    print("controlled variant validation passed")


if __name__ == "__main__":
    main()
