from __future__ import annotations

import csv
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from runners.dgl_graph import build_sub_graph
from synthetic.dataset import SyntheticLinkPropPredDataset
from synthetic.generation import ensure_dataset_generated
from tgb_like.evaluate import Evaluator
from tgb_like.utils import save_json, set_random_seed, split_by_time


@dataclass
class RunnerState:
    dataset: SyntheticLinkPropPredDataset
    evaluator: Evaluator
    metric: str
    num_rels: int
    num_nodes: int
    train_list: list[np.ndarray]
    valid_list: list[np.ndarray]
    test_list: list[np.ndarray]
    val_timestamps_orig: list[int]
    test_timestamps_orig: list[int]


@dataclass
class EarlyStopping:
    patience: int = 20
    best_value: float = float("-inf")
    best_epoch: int = -1
    epochs_without_improvement: int = 0
    stopped: bool = False

    def update(self, value: float, epoch: int) -> bool:
        if value >= self.best_value:
            self.best_value = float(value)
            self.best_epoch = int(epoch)
            self.epochs_without_improvement = 0
            return True
        self.epochs_without_improvement += 1
        if self.patience > 0 and self.epochs_without_improvement >= self.patience:
            self.stopped = True
        return False


@dataclass
class EvaluationResult:
    mrr: float
    hits1: float
    hits3: float
    hits10: float
    periodicity_mrr_by_label: dict[str, float] | None = None
    periodicity_time_metrics: list[dict[str, Any]] | None = None

    @classmethod
    def nan(cls) -> "EvaluationResult":
        return cls(float("nan"), float("nan"), float("nan"), float("nan"))

    def __iter__(self):
        yield self.mrr
        yield self.hits1
        yield self.hits3
        yield self.hits10

    def periodicity_metrics(self, prefix: str) -> dict[str, float]:
        if not self.periodicity_mrr_by_label:
            return {}
        return {
            f"{prefix}_{label}_mrr": float(self.periodicity_mrr_by_label[label])
            for label in ("H", "L", "N")
            if label in self.periodicity_mrr_by_label
        }


def periodicity_timestamp_label(metadata: dict[str, Any], timestamp: int) -> str | None:
    mechanism = metadata.get("mechanism", {})
    if not isinstance(mechanism, dict):
        return None
    mechanism_name = str(mechanism.get("mechanism", metadata.get("variant", ""))).strip().lower()
    if mechanism_name.startswith("periodicity_"):
        mechanism_name = "periodicity"
    if mechanism_name != "periodicity":
        return None

    ts = int(timestamp)
    active_labels = mechanism.get("active_labels", [])
    if not isinstance(active_labels, list) or not (0 <= ts < len(active_labels)):
        return None
    label = str(active_labels[ts]).strip().upper()
    return label if label in {"H", "L", "N"} else None


class EvaluationMetricAccumulator:
    def __init__(self, state: RunnerState) -> None:
        self.state = state
        self.mrr: list[float] = []
        self.hits1: list[float] = []
        self.hits3: list[float] = []
        self.hits10: list[float] = []
        self.periodicity_mrr_by_label: dict[str, list[float]] = {label: [] for label in ("H", "L", "N")}
        self.periodicity_metrics_by_timestamp: dict[int, dict[str, list[float]]] = defaultdict(
            lambda: {"mrr": [], "hits1": [], "hits3": [], "hits10": []}
        )

    @staticmethod
    def _mean(values: list[float]) -> float:
        return float(np.mean(values)) if values else float("nan")

    def _extend_periodicity_time_metrics(
        self,
        timestamp: int,
        mrr: list[float],
        hits1: list[float],
        hits3: list[float],
        hits10: list[float],
    ) -> None:
        label = periodicity_timestamp_label(self.state.dataset.metadata, timestamp)
        if label is None:
            return
        timestamp_metrics = self.periodicity_metrics_by_timestamp[int(timestamp)]
        timestamp_metrics["mrr"].extend(float(value) for value in mrr)
        timestamp_metrics["hits1"].extend(float(value) for value in hits1)
        timestamp_metrics["hits3"].extend(float(value) for value in hits3)
        timestamp_metrics["hits10"].extend(float(value) for value in hits10)

    def add(self, timestamp: int, prediction_perf: dict[str, float]) -> None:
        metric_value = float(prediction_perf[self.state.metric])
        hits1 = float(prediction_perf["hits@1"])
        hits3 = float(prediction_perf["hits@3"])
        hits10 = float(prediction_perf["hits@10"])
        self.mrr.append(metric_value)
        self.hits1.append(hits1)
        self.hits3.append(hits3)
        self.hits10.append(hits10)
        label = periodicity_timestamp_label(self.state.dataset.metadata, timestamp)
        if label is not None:
            self.periodicity_mrr_by_label[label].append(metric_value)
        self._extend_periodicity_time_metrics(
            timestamp,
            [metric_value],
            [hits1],
            [hits3],
            [hits10],
        )

    def extend(
        self,
        timestamp: int,
        mrr: list[float],
        hits1: list[float],
        hits3: list[float],
        hits10: list[float],
    ) -> None:
        label = periodicity_timestamp_label(self.state.dataset.metadata, timestamp)
        for value in mrr:
            metric_value = float(value)
            self.mrr.append(metric_value)
            if label is not None:
                self.periodicity_mrr_by_label[label].append(metric_value)
        self.hits1.extend(float(value) for value in hits1)
        self.hits3.extend(float(value) for value in hits3)
        self.hits10.extend(float(value) for value in hits10)
        self._extend_periodicity_time_metrics(timestamp, mrr, hits1, hits3, hits10)

    def result(self) -> EvaluationResult:
        periodicity_mrr_by_label = {
            label: self._mean(values)
            for label, values in self.periodicity_mrr_by_label.items()
            if values
        }
        periodicity_time_metrics = [
            {
                "timestamp": timestamp,
                "signal_label": periodicity_timestamp_label(self.state.dataset.metadata, timestamp),
                "n_queries": len(values["mrr"]),
                "mrr": self._mean(values["mrr"]),
                "hits1": self._mean(values["hits1"]),
                "hits3": self._mean(values["hits3"]),
                "hits10": self._mean(values["hits10"]),
            }
            for timestamp, values in sorted(self.periodicity_metrics_by_timestamp.items())
            if values["mrr"]
        ]
        return EvaluationResult(
            self._mean(self.mrr),
            self._mean(self.hits1),
            self._mean(self.hits3),
            self._mean(self.hits10),
            periodicity_mrr_by_label=periodicity_mrr_by_label or None,
            periodicity_time_metrics=periodicity_time_metrics or None,
        )


class SyntheticRunnerBase:
    model_config_key = ""
    checkpoint_prefix = "MODEL"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.args = self._build_args(config)
        self._run_start_time = time.perf_counter()
        self.state: RunnerState | None = None
        self.model: torch.nn.Module | None = None
        self.dataset_artifact: dict[str, str] | None = None
        self.output_dir: Path | None = None
        self.saved_model_dir: Path | None = None
        self._test_periodicity_time_metrics: list[dict[str, Any]] = []
        self.use_cuda = self.args.gpu >= 0 and torch.cuda.is_available()
        if self.args.gpu < 0:
            raise ValueError(f"The synthetic {self.checkpoint_prefix} pipeline is GPU-only. Set device: cuda.")
        if not self.use_cuda:
            raise RuntimeError(
                f"CUDA is required for the synthetic {self.checkpoint_prefix} pipeline, "
                "but no GPU is available."
            )

    def _build_args(self, config: dict[str, Any]):
        raise NotImplementedError

    def _build_model(self, state: RunnerState) -> torch.nn.Module:
        raise NotImplementedError

    def _training_loss(
        self,
        model: torch.nn.Module,
        history_glist: list[Any],
        output: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    def _predict(
        self,
        model: torch.nn.Module,
        history_glist: list[Any],
        state: RunnerState,
        eval_triples_input: torch.Tensor,
        neg_samples_batch: list[np.ndarray],
        pos_samples_batch: torch.Tensor,
    ) -> tuple[Any, list[float], list[float]]:
        raise NotImplementedError

    def _resolve_output_dir(self, dataset_id: str) -> Path:
        raw_output_dir = self.config.get(
            "output_dir",
            "results/{model}/{variant}_{size}/{dataset_id}/seed_{seed}",
        )
        resolved = str(raw_output_dir).format(
            dataset_id=dataset_id,
            seed=self.args.seed,
            model=str(self.config.get("model", self.model_config_key)).lower(),
            variant=str(self.config.get("synthetic_dataset", {}).get("variant", "fixed_null")).lower(),
            size=str(self.config.get("synthetic_dataset", {}).get("size", "custom")).lower(),
            tune_label=str(self.config.get("tuning", {}).get("label", "default")).lower(),
        )
        output_dir = Path(resolved)
        output_dir.mkdir(parents=True, exist_ok=True)
        saved_model_dir = output_dir / "saved_models"
        saved_model_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir = output_dir
        self.saved_model_dir = saved_model_dir
        return output_dir

    def _prepare_state(self) -> RunnerState:
        if self.state is not None:
            return self.state

        set_random_seed(self.args.seed)
        dataset_cfg = self.config["synthetic_dataset"]
        self.dataset_artifact = ensure_dataset_generated(dataset_cfg)
        self._resolve_output_dir(self.dataset_artifact["dataset_id"])

        split_cfg = dataset_cfg.get("split", {})
        dataset = SyntheticLinkPropPredDataset(
            artifact_dir=self.dataset_artifact["dataset_dir"],
            val_ratio=float(split_cfg.get("val_ratio", 0.15)),
            test_ratio=float(split_cfg.get("test_ratio", 0.15)),
        )
        all_quads = np.stack(
            (
                dataset.full_data["sources"],
                dataset.edge_type,
                dataset.full_data["destinations"],
                dataset.full_data["timestamps"],
            ),
            axis=1,
        )
        train_data = all_quads[dataset.train_mask]
        val_data = all_quads[dataset.val_mask]
        test_data = all_quads[dataset.test_mask]
        val_ts = sorted(list(set(dataset.full_data["timestamps"][dataset.val_mask])))
        test_ts = sorted(list(set(dataset.full_data["timestamps"][dataset.test_mask])))

        dataset.load_val_ns()
        dataset.load_test_ns()
        train_list = split_by_time(train_data)

        tie_handling = str(self.config.get("tie_handling", "expected_rank"))
        state = RunnerState(
            dataset=dataset,
            evaluator=Evaluator(name=dataset.name, k_value=[1, 3, 10], tie_handling=tie_handling),
            metric=dataset.eval_metric,
            num_rels=dataset.num_rels,
            num_nodes=dataset.num_nodes,
            train_list=train_list,
            valid_list=split_by_time(val_data),
            test_list=split_by_time(test_data),
            val_timestamps_orig=[int(x) for x in val_ts],
            test_timestamps_orig=[int(x) for x in test_ts],
        )
        self.state = state
        return state

    def _history_graphs(self, state: RunnerState, input_list: list[np.ndarray]) -> list[Any]:
        return [
            build_sub_graph(state.num_nodes, state.num_rels, snap, self.use_cuda, self.args.gpu)
            for snap in input_list
        ]

    def _evaluation_accumulator(self, state: RunnerState) -> EvaluationMetricAccumulator:
        return EvaluationMetricAccumulator(state)

    def _validation_history_entry(self, epoch: float, result: EvaluationResult) -> dict[str, float]:
        entry = {
            "epoch": float(epoch),
            "val_mrr": float(result.mrr),
            "val_hits1": float(result.hits1),
            "val_hits3": float(result.hits3),
            "val_hits10": float(result.hits10),
        }
        entry.update(result.periodicity_metrics("val"))
        return entry

    def _add_periodicity_metrics(
        self,
        metrics: dict[str, Any],
        result: EvaluationResult,
        prefix: str,
    ) -> None:
        metrics.update(result.periodicity_metrics(prefix))
        if prefix == "test":
            self._test_periodicity_time_metrics = list(result.periodicity_time_metrics or [])

    def _add_periodicity_metric_mapping(
        self,
        metrics: dict[str, Any],
        periodicity_mrr_by_label: dict[str, float] | None,
        prefix: str,
    ) -> None:
        if not periodicity_mrr_by_label:
            return
        for label in ("H", "L", "N"):
            if label in periodicity_mrr_by_label:
                metrics[f"{prefix}_{label}_mrr"] = float(periodicity_mrr_by_label[label])

    def _skip_test_eval(self) -> bool:
        return bool(self.config.get("skip_test_eval", False))

    def _write_test_periodicity_time_metrics(self, state: RunnerState) -> str | None:
        if self.output_dir is None or not self._test_periodicity_time_metrics:
            return None
        path = self.output_dir / "test_periodicity_time_metrics.csv"
        fieldnames = [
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
        ]
        variant = str(self.config.get("synthetic_dataset", {}).get("variant", state.dataset.metadata.get("variant", "")))
        size = str(self.config.get("synthetic_dataset", {}).get("size", ""))
        model = str(self.config.get("model", self.model_config_key)).lower()
        dataset_id = str(state.dataset.metadata.get("dataset_id", self.dataset_artifact.get("dataset_id", "") if self.dataset_artifact else ""))

        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in self._test_periodicity_time_metrics:
                writer.writerow(
                    {
                        "model": model,
                        "variant": variant,
                        "size": size,
                        "seed": int(self.args.seed),
                        "dataset_id": dataset_id,
                        "split": "test",
                        **row,
                    }
                )
        return str(path)

    def _evaluate_split(
        self,
        model: torch.nn.Module,
        state: RunnerState,
        split_mode: str,
        history_list: list[np.ndarray],
    ) -> EvaluationResult:
        model.eval()
        if split_mode == "test":
            eval_list = state.test_list
            ts_eval = state.test_timestamps_orig
        else:
            eval_list = state.valid_list
            ts_eval = state.val_timestamps_orig

        input_list = [snap for snap in history_list[-self.args.test_history_len :]]
        accumulator = self._evaluation_accumulator(state)
        for time_idx, eval_snap in enumerate(tqdm(eval_list, desc=f"{split_mode} eval", leave=False)):
            timestamp = int(ts_eval[time_idx])
            history_glist = self._history_graphs(state, input_list)
            eval_triples_input = (
                torch.LongTensor(eval_snap).cuda()
                if self.use_cuda
                else torch.LongTensor(eval_snap)
            )
            timesteps_batch = timestamp * np.ones(len(eval_triples_input[:, 0]))
            neg_samples_batch = state.dataset.negative_sampler.query_batch(
                eval_triples_input[:, 0],
                eval_triples_input[:, 2],
                timesteps_batch,
                edge_type=eval_triples_input[:, 1],
                split_mode=split_mode,
            )
            pos_samples_batch = eval_triples_input[:, 2]
            _, perf_list, hits1_list, hits3_list, hits10_list = self._predict(
                model,
                history_glist,
                state,
                eval_triples_input,
                neg_samples_batch,
                pos_samples_batch,
            )
            accumulator.extend(timestamp, perf_list, hits1_list, hits3_list, hits10_list)
            if input_list:
                input_list.pop(0)
            input_list.append(eval_snap)
        return accumulator.result()

    def _save_run_record(
        self,
        metrics: dict[str, Any],
        validation_history: list[dict[str, float]],
        checkpoint_path: Path,
    ) -> dict[str, Any]:
        if self.output_dir is None:
            raise ValueError("output_dir is not initialized")
        state = self.state
        if state is None:
            raise ValueError("runner state is not initialized")
        elapsed_minutes = (time.perf_counter() - self._run_start_time) / 60.0
        metrics["runtime_minutes"] = float(elapsed_minutes)
        save_json(metrics, self.output_dir / "metrics.json")
        save_json(validation_history, self.output_dir / "validation_history.json")
        from synthetic.oracle import write_oracle_metrics

        oracle_artifact = write_oracle_metrics(state, self.output_dir)
        periodicity_time_metrics_path = self._write_test_periodicity_time_metrics(state)
        run_record = {
            "metrics": metrics,
            "oracle_artifact": oracle_artifact,
            "periodicity_time_metrics_path": periodicity_time_metrics_path,
            "dataset_artifact": self.dataset_artifact,
            "dataset_metadata": state.dataset.metadata,
            "config": self.config,
            "validation_history": validation_history,
            "checkpoint_path": str(checkpoint_path),
        }
        save_json(run_record, self.output_dir / "run_record.json")
        return run_record
